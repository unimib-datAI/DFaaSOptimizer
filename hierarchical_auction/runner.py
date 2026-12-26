"""Standalone runner for the hierarchical multi-structure auction.

Follows the same lifecycle as decentralized_auction.run():
init -> time loop -> iteration loop -> save.
"""

from __future__ import annotations

import argparse
import os
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from decentralized_auction import (
  check_stopping_criteria,
  define_bids,
  evaluate_bids,
  start_additional_replicas,
)
from hierarchical_auction.engine import HierarchicalAuctionEngine
from hierarchical_auction.types import FloatArray
from local_optimizers import LocalOptimizer
from local_optimizers.linear import Linear
from models.sp import LSP, LSP_detailed
from run_faasmacro import parallel_solver_run, compute_centralized_objective
from utils.common import load_configuration
from utils.faasmacro import relative_objective_gap
from utils import communication, run_frame, run_log, step_time

log = run_log.logger(__name__)


def parse_arguments() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Run Hierarchical Multi-Structure Auction",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
  )
  parser.add_argument(
    "-c", "--config",
    help="Configuration file",
    type=str,
    default="config_files/manual_config.json",
  )
  parser.add_argument(
    "-j", "--parallelism",
    help="Number of parallel processes (-1: auto, 0: sequential)",
    type=int,
    default=-1,
  )
  parser.add_argument(
    "--disable_plotting",
    help="Disable automatic plot generation",
    default=False,
    action="store_true",
  )
  return parser.parse_known_args()[0]


def build_auction_options(config: Mapping[str, Any]) -> dict[str, object]:
  solver_options = config.get("solver_options", {})
  auction = solver_options.get("auction", {})
  return {
    "epsilon": auction.get("epsilon", 0.01),
    "eta": auction.get("eta", [0.5, 0.3, 0.1]),
    "zeta": auction.get("zeta", 0.1),
    "latency_weight": auction.get("latency_weight", 0.0),
    "fairness_weight": auction.get("fairness_weight", 0.0),
    "use_internal_value": auction.get("use_internal_value", False),
  }


def compute_offloaded_demand(y: FloatArray) -> FloatArray:
  """Return total offloaded demand per buyer node/function."""
  return y.sum(axis=1)


def bids_for_stopping(
  bids: pd.DataFrame,
  hierarchical_allocations_count: int,
) -> pd.DataFrame:
  """Avoid treating a productive hierarchical round as no-progress."""
  if len(bids) > 0 or hierarchical_allocations_count <= 0:
    return bids
  return pd.DataFrame({"hierarchical_progress": [hierarchical_allocations_count]})


@parallel_solver_run
def run(
  config: dict[str, Any],
  parallelism: int = -1,
  log_on_file: bool = False,
  disable_plotting: bool = False,
  *,
  engine_class: type[HierarchicalAuctionEngine] = HierarchicalAuctionEngine,
  refine_welfare: bool = False,
  detailed_init: bool = False,
  local_optimizer: LocalOptimizer | None = None,
) -> str:
  # how each node decides (local_optimizers): by default the linear problems, with these options
  if local_optimizer is not None and detailed_init:
    raise ValueError("local_optimizer excludes detailed_init")
  method = "HierarchicalOneShotPG" if refine_welfare else "HierarchicalAuction"
  if detailed_init or local_optimizer is not None:
    if "opt_solution_folder" in config:
      raise ValueError("this local optimizer does not support opt_solution_folder")
    method = ("hierarchical-one-shot-detailed" if detailed_init else
              f"hierarchical-one-shot-{'pg-' if refine_welfare else ''}{local_optimizer.name}")
    config = {**config, "algorithm": method,
              "local_reference": "LSP_detailed" if detailed_init else local_optimizer.name}
  if refine_welfare:
    from madea_pg import refinement_options
    refinement_options(config)  # invalid refinement limits fail before the run
  auction_options = build_auction_options(config)
  auction_options["unit_bids"] = config.get("solver_options", {}).get("auction", {}).get("unit_bids", False)
  refinement: list[dict] = []  # refinement.csv rows of the whole run (PG)
  folder = run_frame.run(
    config, parallelism, log_on_file=log_on_file, disable_plotting=disable_plotting,
    method=method, outputs=OUTPUTS,
    solve_step=partial(_solve_step, engine_class=engine_class, auction_options=auction_options,
                       refinement=refinement if refine_welfare else None, detailed_init=detailed_init,
                       local_optimizer=local_optimizer),
  )
  if refinement:
    pd.DataFrame(refinement).to_csv(os.path.join(folder, "refinement.csv"), index=False)
  return folder


OUTPUTS = {"LSPc": run_frame.Output(checkpoint=True, plot_filename="sp.png", plot_max_size=None)}


def _solve_step(ctx, t: int, data: dict, *, engine_class, auction_options: dict,
                refinement, detailed_init=False,
                local_optimizer: LocalOptimizer | None = None) -> run_frame.StepResult:
  Nn, Nf, tolerance = ctx.Nn, ctx.Nf, ctx.tolerance
  bounded = detailed_init or local_optimizer is not None  # stops at a plateau and at the time limit
  time_limit = ctx.time_limit
  with step_time.untimed():
    latency = ctx.dense_latency
    if refinement is not None:
      from madea_pg import pg_reserve as reserve
      pg_reserve = reserve(ctx.config, Nn, time_limit)
    else:
      pg_reserve = 0.0
  hierarchy_time_limit = time_limit - pg_reserve

  u0 = np.ones((Nn, Nf)) * 0.9
  p = np.zeros((Nn, Nf))
  fairness = np.zeros((Nn, Nf))

  if local_optimizer is None:
    local_optimizer = Linear(LSP_detailed if detailed_init else LSP, start_additional_replicas)
  sp_x, sp_omega, sp_r, sp_rho = local_optimizer.plan(ctx, data)
  sp_data = local_optimizer.data

  it = 0
  stop_searching = False
  y = np.zeros((Nn, Nn, Nf))
  omega = deepcopy(sp_omega)
  rmp_omega = np.zeros((Nn, Nf))
  best_centralized_solution: dict | None = None
  best_centralized_cost = -np.inf
  best_centralized_it = -1
  improvements = deque(maxlen=ctx.config.get("patience", 1)) if bounded else None
  stagnant_rounds = 0
  engine = engine_class(
    neighborhood=ctx.neighborhood,
    num_functions=Nf,
    service_quantum=np.ones(Nf),
    max_depth=ctx.config.get("max_hierarchy_depth", 3),
    auction_options=auction_options,
    modelled_time_limit=hierarchy_time_limit if bounded else None,
    local_optimizer=local_optimizer,
  )

  while not stop_searching:
    communication.begin_round(it)
    communication.announce(ctx.neighborhood, Nf)
    with step_time.untimed():
      log.info("    it = %s", it)

    if pg_reserve > 0:
      previous_y, previous_r, previous_p = y.copy(), sp_r.copy(), p.copy()
      previous_fairness = fairness.copy()

    capacity, blackboard, ell = local_optimizer.capacity(sp_x, y, sp_r)

    level1_options = dict(auction_options)
    if isinstance(level1_options.get("eta"), list):
      level1_options["eta"] = level1_options["eta"][0]

    bids, memory_bids, _ = define_bids(
      omega, blackboard, p, sp_data, ctx.neighborhood, sp_rho,
      level1_options,
      latency=latency,
      fairness=fairness,
      force_memory_bids=False,
    )

    additional_replicas = np.zeros_like(sp_r)
    if len(bids) > 0:
      communication.requests("capacity_request", bids)
      offers, available = local_optimizer.accept(bids, blackboard, y, first="b")
      auction_y, p, _, _ = evaluate_bids(
        offers, available, sp_data, previous_y=y, ell=ell, p=p,
        total_capacity=capacity, u0=u0, auction_options=level1_options,
        may_replace_existing_assignments=False,
      )
      communication.capacity_replies(bids, auction_y)
      y += auction_y

      rmp_omega = compute_offloaded_demand(y)
      fairness += (rmp_omega > 0).astype(fairness.dtype)

      sp_x, sp_r, sp_rho, _ = local_optimizer.settle(sp_x, y)
      omega = sp_omega - rmp_omega
      omega[np.abs(omega) < tolerance] = 0.0
    else:
      communication.requests("memory_request", memory_bids)
      additional_replicas, sp_rho = local_optimizer.grow(memory_bids, sp_r, sp_rho)
      sp_r += additional_replicas

    capacity, blackboard, ell = local_optimizer.capacity(sp_x, y, sp_r)

    result = engine.run_higher_levels(
      y=y,
      omega=omega,
      residual_capacity=blackboard,
      node_prices=p,
      latency=latency,
      fairness=fairness,
    )
    y = result.y
    rmp_omega = compute_offloaded_demand(y)

    if result.accepted_allocations:
      sp_x, sp_r, sp_rho, _ = local_optimizer.settle(sp_x, y)
      omega = sp_omega - rmp_omega
      omega[np.abs(omega) < tolerance] = 0.0

    with step_time.untimed():
      csol = local_optimizer.solution(sp_x, y, sp_r, sp_rho)
      cobj = compute_centralized_objective(
        sp_data, csol["sp"]["x"], csol["sp"]["y"], csol["sp"]["z"],
      )

      previous_best = best_centralized_cost
      if cobj > best_centralized_cost:
        best_centralized_cost = cobj
        best_centralized_solution = csol
        best_centralized_it = it
      if improvements is not None:
        improvements.append(relative_objective_gap(previous_best, best_centralized_cost))

    stopping_bids = bids_for_stopping(
      bids, len(result.accepted_allocations),
    )
    total_runtime = step_time.current_modelled()
    stop_searching, why_stop_searching = check_stopping_criteria(
      it=it, max_iterations=ctx.max_iterations, blackboard=blackboard,
      omega=omega, rmp_omega=rmp_omega, bids=stopping_bids,
      a=additional_replicas,
      memory_bids=memory_bids, tolerance=tolerance,
      total_runtime=total_runtime, time_limit=hierarchy_time_limit,
      odev_queue=improvements, plateau_tolerance=ctx.config.get("plateau_tolerance"),
    )

    if pg_reserve > 0:
      # ponytail: two epsilon-stable rounds are a heuristic, not a convergence certificate.
      price_tolerance = auction_options["epsilon"] + tolerance
      stable = (np.array_equal(y, previous_y) and np.array_equal(sp_r, previous_r)
                and np.allclose(p, previous_p, rtol=0, atol=price_tolerance)
                and np.allclose(auction_options["fairness_weight"] * (fairness - previous_fairness),
                                0, rtol=0, atol=price_tolerance))
      stagnant_rounds = stagnant_rounds + 1 if stable else 0
      if not stop_searching and stagnant_rounds >= 2:
        stop_searching, why_stop_searching = True, "assignments, replicas and prices stalled"

    if not stop_searching:
      it += 1

  incumbent = best_centralized_solution if best_centralized_solution is not None else csol
  if refinement is not None:
    from madea_pg import refine_solution
    incumbent, refined = refine_solution(
      sp_data, incumbent, ctx.config, time_limit - step_time.current_modelled(),
      local_optimizer=local_optimizer, last=(sp_x, y, sp_r),
    )
    refinement.append({"time": t, **refined,
                       "hierarchy_rounds": it + 1,
                       "hierarchy_pg_reserve": pg_reserve,
                       "hierarchy_time_budget": hierarchy_time_limit})
  total_runtime = step_time.current_modelled()
  with step_time.untimed():
    central = incumbent["sp"]
    objective = compute_centralized_objective(sp_data, central["x"], central["y"], central["z"])
  return run_frame.StepResult(
    solutions={"LSPc": central}, objective=objective,
    termination=(
      f"{why_stop_searching} (it: {it}; "
      f"best centralized it: {best_centralized_it}; "
      f"total runtime: {total_runtime})"
    ),
    data=sp_data,
  )


if __name__ == "__main__":
  args = parse_arguments()
  config = load_configuration(args.config)
  run(
    config,
    parallelism=args.parallelism,
    log_on_file=False,
    disable_plotting=args.disable_plotting,
  )
