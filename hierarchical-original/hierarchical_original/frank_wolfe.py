"""One Frank-Wolfe round, then iterative structure auctions and optional PG refinement."""

import os
from copy import deepcopy
from functools import partial

import numpy as np
import pandas as pd

from decentralized_frankwolfe import (
  frankwolfe_assignments,
  frankwolfe_options,
  fw_parameters,
)
from local_optimizers import LocalOptimizer, named
from local_optimizers.linear import Linear
from models.sp import LSP, LSPr
from run_faasmacro import parallel_solver_run
from run_faasmadea import check_ls_pr_feasibility_from_fixed_y
from utils import run_frame, run_log, step_time
from utils.faasmacro import compute_centralized_objective

from .engine import IterativeHierarchicalAuctionEngine, run_hierarchy
from .one_shot import build_auction_options

log = run_log.logger(__name__)


def _settle(local_optimizer, x, y):
  with step_time.untimed():
    bad_nodes = check_ls_pr_feasibility_from_fixed_y(local_optimizer.data, y)
    if bad_nodes:
      raise RuntimeError(f"LSPr infeasible from fixed y assignments: {bad_nodes}")
  sp_x, sp_r, sp_rho, _ = local_optimizer.settle(x, y)
  return sp_x, sp_r, sp_rho, y.sum(axis=1)


OUTPUTS = {"LSPc": run_frame.Output(checkpoint=True)}


@parallel_solver_run
def run(
  config: dict,
  parallelism: int,
  log_on_file: bool = False,
  disable_plotting: bool = False,
  *,
  refine_welfare: bool = False,
  local_optimizer: LocalOptimizer | None = None,
) -> str:
  method, config = named(
    "hierarchical-original-MAFW-PG" if refine_welfare else "hierarchical-original-MAFW",
    config,
    local_optimizer,
  )
  if "opt_solution_folder" in config:
    raise ValueError("hierarchical FaaS-MAFW does not support fixed replicas")
  if refine_welfare:
    from madea_pg import refinement_options

    refinement_options(config)  # invalid refinement limits fail before the run
  stats, refinement = [], []  # frankwolfe_stats.csv and refinement.csv rows of the whole run
  folder = run_frame.run(
    config,
    parallelism,
    log_on_file=log_on_file,
    disable_plotting=disable_plotting,
    method=method,
    outputs=OUTPUTS,
    solve_step=partial(
      _solve_step,
      refinement=refinement if refine_welfare else None,
      options=frankwolfe_options(config["solver_options"]),
      auction_options=build_auction_options(config),
      rng=np.random.default_rng(config["seed"]),
      stats=stats,
      local_optimizer=local_optimizer,
    ),
  )
  pd.DataFrame(stats).to_csv(os.path.join(folder, "frankwolfe_stats.csv"), index=False)
  if refinement:
    pd.DataFrame(refinement).to_csv(os.path.join(folder, "refinement.csv"), index=False)
  return folder


def _solve_step(
  ctx,
  t: int,
  data: dict,
  *,
  refinement,
  options: dict,
  auction_options: dict,
  rng,
  stats: list,
  local_optimizer: LocalOptimizer | None = None,
) -> run_frame.StepResult:
  Nn, Nf, tolerance = ctx.Nn, ctx.Nf, ctx.tolerance
  with step_time.untimed():
    latency = ctx.dense_latency
    if refinement is not None:
      from madea_pg import pg_reserve as reserve

      pg_reserve = reserve(ctx.config, Nn, ctx.time_limit)
    else:
      pg_reserve = 0.0
  coordination_limit = ctx.time_limit - pg_reserve
  if local_optimizer is None:
    local_optimizer = Linear(LSP, restricted=LSPr)
  sp_x, sp_omega, sp_r, sp_rho = local_optimizer.plan(ctx, data)
  sp_data = local_optimizer.data
  with step_time.untimed():  # dense copies of the instance (simulation bookkeeping)
    fw_params = fw_parameters(sp_data)
  y = np.zeros((Nn, Nn, Nf))
  omega = deepcopy(sp_omega)
  fairness = np.zeros((Nn, Nf))
  engine = IterativeHierarchicalAuctionEngine(
    neighborhood=ctx.neighborhood,
    num_functions=Nf,
    service_quantum=np.ones(Nf),
    max_depth=ctx.config.get("max_hierarchy_depth", 3),
    auction_options=auction_options,
    local_optimizer=local_optimizer,
  )

  def snapshot():  # observer: global incumbent and feasibility check
    with step_time.untimed():
      csol = local_optimizer.solution(sp_x, y, sp_r, sp_rho)
      return csol, run_frame.score(sp_data, csol)

  # the local solution without forwarding is the first incumbent
  best = run_frame.Incumbent(*reversed(snapshot()))
  it = 0
  while True:
    y_new, fw_stats = frankwolfe_assignments(
      omega,
      y,
      sp_x,
      sp_r,
      sp_rho,
      sp_data,
      ctx.neighborhood,
      latency,
      fairness,
      options,
      rng,
      tolerance=tolerance,
      params=fw_params,
      local_optimizer=local_optimizer if local_optimizer.accept_grows else None,
    )
    price = fw_stats.pop("price")
    if y_new.sum() > tolerance:
      y = y + y_new
      y[np.abs(y) < tolerance] = 0.0
      sp_x, sp_r, sp_rho, rmp_omega = _settle(local_optimizer, sp_x, y)
      fairness += rmp_omega > tolerance
      omega = sp_omega - rmp_omega
      omega[np.abs(omega) < tolerance] = 0.0
    accepted_higher = 0.0
    if (omega > tolerance).any():
      _, blackboard, _ = local_optimizer.capacity(sp_x, y, sp_r)
      result = run_hierarchy(
        engine,
        ctx.config,
        x=sp_x,
        replicas=sp_r,
        free_memory=sp_rho,
        time_limit=coordination_limit,
        y=y,
        omega=omega,
        residual_capacity=blackboard,
        node_prices=np.maximum(price, 0.0),
        latency=latency,
        fairness=fairness,
      )
      if result.accepted_allocations:
        accepted_higher = float((result.y - y).sum())
        y = result.y
        y[np.abs(y) < tolerance] = 0.0
        sp_x, sp_r, sp_rho, rmp_omega = _settle(local_optimizer, sp_x, y)
        fairness += rmp_omega > tolerance
        omega = sp_omega - rmp_omega
        omega[np.abs(omega) < tolerance] = 0.0
    fw_stats.update({"t": t, "round": it, "accepted_higher_levels": accepted_higher})
    stats.append(fw_stats)
    csol, cobj = snapshot()
    best.consider(csol, cobj, it)
    elapsed = step_time.current_modelled()
    if it + 1 >= ctx.max_iterations:
      why = "max iterations"
    elif options["max_rounds"] and it + 1 >= options["max_rounds"]:
      why = "max rounds"
    elif not (omega > tolerance).any():
      why = "all load assigned"
    elif y_new.sum() <= tolerance and accepted_higher <= tolerance:
      why = "no more assignments"
    elif elapsed > coordination_limit:
      why = f"reached time limit: {elapsed} > {coordination_limit}"
    else:
      it += 1
      continue
    break

  incumbent = best.solution
  if refinement is not None:
    from madea_pg import refine_solution

    incumbent, refined = refine_solution(
      sp_data,
      incumbent,
      ctx.config,
      ctx.time_limit - step_time.current_modelled(),
      local_optimizer=local_optimizer,
      last=(sp_x, y, sp_r),
    )
    refinement.append(
      {"time": t, **refined, "coordination_rounds": it + 1, "pg_reserve": pg_reserve}
    )
  total = step_time.current_modelled()
  with step_time.untimed():
    central = incumbent["sp"]
    objective = compute_centralized_objective(sp_data, central["x"], central["y"], central["z"])
    log.info("t = %s: %s, rounds %s, welfare %s", t, why, it + 1, objective)
  return run_frame.StepResult(
    solutions={"LSPc": central},
    objective=objective,
    termination=f"{why} (it: {it}; best centralized it: {best.iteration}; total runtime: {total})",
    data=sp_data,
  )
