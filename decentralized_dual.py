from copy import deepcopy
from functools import partial
from typing import Tuple
import argparse
import os
from utils import run_frame, step_time

import numpy as np
import pandas as pd

from decentralized_diffusion import evaluate_assignments, named
from local_optimizers import LocalOptimizer
from local_optimizers.linear import Linear
from models.sp import LSP, LSP_fixedr, LSPr, LSPr_fixedr
from run_faasmacro import parallel_solver_run
from run_faasmadea import (
  check_ls_pr_feasibility_from_fixed_y,
  check_stopping_criteria,
  start_additional_replicas,
)
from utils.centralized import (
  ping_pong_forbidden_hosts
)
from utils.common import load_configuration
from utils.faasmacro import compute_centralized_objective


@step_time.parallel
def pair_scores(
  data: dict,
  neighborhood: np.array,
  latency: np.array,
  fairness: np.array,
  dual_options: dict,
) -> Tuple[np.array, np.array]:
  """Return Cloud-relative advantages and their eligibility mask.

  Only neighboring pairs with strictly positive advantage are eligible; all
  other entries are ``-inf``.
  """
  values = data[None]
  nn = values["Nn"][None]
  nf = values["Nf"][None]
  from utils.compute_backend import cuda_compute_enabled,record_operation
  if cuda_compute_enabled():
    device_bytes=17*nn*nn*nf+16*nn*nn+16*nn*nf
    if (nn>=100 and nf>=5 and np.count_nonzero(neighborhood)>=nn*nn/2
        and device_bytes<=64*1024*1024 and latency.dtype==np.float64 and fairness.dtype==np.float64):
      from models.bids_gpu import pair_scores_cuda
      return pair_scores_cuda(data,neighborhood,latency,fairness,dual_options)
    record_operation('pair_scores','cpu',nn,shape=[nn,nn,nf],
                     reason='outside measured dense float64 domain (>=100 nodes, >=5 functions, >=50% neighbors, <=64 MiB)')
  scores = np.full((nn, nn, nf), -np.inf)
  eligible = np.zeros((nn, nn, nf), dtype=bool)

  for i in step_time.timed(range(nn)):
    for j in np.flatnonzero(neighborhood[i]):
      j = int(j)
      for f in range(nf):
        score = (
          values["beta"][(i + 1, j + 1, f + 1)]
          - dual_options["latency_weight"] * latency[i, j]
          - dual_options["fairness_weight"] * fairness[i, f]
          + values["gamma"][(i + 1, f + 1)]
        )
        if score > 0.0:
          scores[i, j, f] = score
          eligible[i, j, f] = True

  return scores, eligible


@step_time.parallel
def buyer_price_response(
  omega: np.array,
  capacity: np.array,
  lam: np.array,
  s: np.array,
  elig: np.array,
) -> Tuple[pd.DataFrame, np.array, float]:
  """Return uncapped best-seller demand and capacity-capped waterfill bids.

  Demand and the buyer dual term use the best strictly positive price-adjusted
  advantage with lower seller indices breaking ties; bids rank positive sellers
  sparsely while exposing the Cloud-relative utility.
  """
  nn, nf = omega.shape
  from utils.compute_backend import record_operation
  record_operation('buyer_price_response','cpu',nn,shape=[nn,nf],
                   reason='performance gate: small phase gain after eligibility packing; complete-step benefit not demonstrated')
  demand = np.zeros((nn, nf))
  dual_term = 0.0
  rows = []

  for i, f in step_time.timed(zip(*np.nonzero(omega > 0)), key=lambda item: int(item[0])):
    ranked = sorted(
      (
        (j, s[i, j, f] - lam[j, f])
        for j in np.flatnonzero(elig[i, :, f])
        if s[i, j, f] - lam[j, f] > 0.0
      ),
      key=lambda item: (-item[1], item[0]),
    )
    if not ranked:
      continue

    best = ranked[0][0]
    demand[best, f] += omega[i, f]
    dual_term += omega[i, f] * ranked[0][1]

    remaining = omega[i, f]
    for j, _ in ranked:
      quantity = min(remaining, capacity[j, f])
      if quantity > 0:
        rows.append({"i": i, "j": j, "f": f, "d": quantity, "utility": s[i, j, f]})
        remaining -= quantity
      if remaining <= 0:
        break

  bids = pd.DataFrame(rows, columns=["i", "j", "f", "d", "utility"])
  return bids, demand, dual_term


def _append_memory_requests(rows,omega,placed,data,neighborhood,rho,forbidden):
  for i,f in step_time.timed(zip(*np.nonzero(omega>0)),key=lambda item:int(item[0])):
    i,f=int(i),int(f)
    if placed[i,f]+1e-12<omega[i,f]:
      memory_requirement=data[None]['memory_requirement'][f+1]
      for j in np.nonzero(neighborhood[i,:])[0]:
        if rho[int(j)]>=memory_requirement and not forbidden[int(j),f]:
          rows['i'].append(i);rows['j'].append(int(j));rows['f'].append(f)


def dual_coordination_round(
  omega: np.array,
  residual_capacity: np.array,
  data: dict,
  neighborhood: np.array,
  rho: np.array,
  dual_options: dict,
  latency: np.array,
  fairness: np.array,
  current_y: np.array = None,
  tolerance: float = 1e-6,
  ) -> Tuple[np.array, pd.DataFrame, dict, int]:
  """Projected dual subgradient loop with primal recovery and certificate."""
  max_inner_iterations = dual_options["max_inner_iterations"]
  if isinstance(max_inner_iterations, bool) or not isinstance(
    max_inner_iterations, (int, np.integer)
  ):
    raise ValueError("max_inner_iterations must be a positive integer")
  numeric_options = {
    "alpha0": dual_options["alpha0"],
    "theta": dual_options["theta"],
    "gap_tolerance": dual_options["gap_tolerance"],
    "latency_weight": dual_options["latency_weight"],
    "fairness_weight": dual_options["fairness_weight"],
  }
  for name, value in numeric_options.items():
    if not np.isfinite(value):
      raise ValueError(f"{name} must be finite")
  if dual_options["step_rule"] == "sqrt" and dual_options["alpha0"] <= 0.0:
    raise ValueError("alpha0 must be positive")
  if dual_options["step_rule"] == "polyak" and dual_options["theta"] <= 0.0:
    raise ValueError("theta must be positive")
  if dual_options["gap_tolerance"] < 0.0:
    raise ValueError("gap_tolerance must be nonnegative")
  if max_inner_iterations < 1:
    raise ValueError("max_inner_iterations must be at least 1")
  if dual_options["step_rule"] not in {"sqrt", "polyak"}:
    raise ValueError("step_rule must be 'sqrt' or 'polyak'")
  nn = data[None]["Nn"][None]
  nf = data[None]["Nf"][None]
  scores, eligible = pair_scores(
    data, neighborhood, latency, fairness, dual_options
  )
  capacity = np.array(residual_capacity, dtype=float)
  # no_ping_pong: a node already sending f (residual demand or forwarded load)
  # must not host f. Drop it from the eligible seller set and zero its sellable
  # capacity so no primal bid can place load there.
  if current_y is None:
    current_y = np.zeros((nn, nn, nf))
  forbidden = ping_pong_forbidden_hosts(omega, current_y, tolerance)
  eligible = eligible & ~forbidden[None, :, :]
  capacity[forbidden] = 0.0
  lam = np.zeros((nn, nf))
  score_values = np.where(eligible, scores, 0.0)
  best_lb, best_ub = 0.0, np.inf
  best_lam = lam.copy()
  best_y = np.zeros((nn, nn, nf))
  ell = np.zeros((nn, nf))
  r = np.zeros((nn, nf))
  lb_history = []
  n_active = int((omega > 0).any(axis=1).sum())
  gap = 0.0
  k = 0

  for k in range(1, max_inner_iterations + 1):
    bids, demand, buyer_term = buyer_price_response(
      omega, capacity, lam, scores, eligible
    )
    ub = float((lam * capacity).sum() + buyer_term)
    if ub < best_ub:
      best_ub = ub
      best_lam = lam.copy()
    if len(bids) > 0:
      candidate_y, _, _ = evaluate_assignments(
        bids, residual_capacity, data, ell, r, rho,
        tentatively_start_replicas=False, last_y=None,
        diffusion_options=dual_options, latency=latency, fairness=fairness,
      )
      candidate_lb = float((score_values * candidate_y).sum())
      if candidate_lb > best_lb:
        best_lb = candidate_lb
        best_y = candidate_y.copy()
    lb_history.append(best_lb)
    gap = (best_ub - best_lb) / max(1.0, abs(best_ub))
    if gap <= dual_options["gap_tolerance"]:
      break
    if len(bids) == 0 and k == 1:
      # at k == 1 prices are zero, so the bid-eligible seller set is maximal:
      # no bids now (every positively-advantaged seller lacks capacity, or no
      # pair is eligible at all) means no bids at any later iteration either,
      # and the LP optimum is exactly 0, so the zero incumbent is certified
      # optimal
      best_ub = 0.0
      gap = 0.0
      break
    if len(bids) == 0 and demand.sum() <= 0:
      break
    subgradient = demand - capacity
    if dual_options["step_rule"] == "polyak":
      denominator = float((subgradient * subgradient).sum())
      alpha = (
        0.0 if denominator <= 0.0
        else dual_options["theta"] * max(0.0, best_ub - best_lb) / denominator
      )
    else:
      alpha = dual_options["alpha0"] / np.sqrt(k)
    with step_time.parallel_phase() as phase:  # each seller updates its own price
      phase.uniform(nn)
      from utils.compute_backend import record_operation
      record_operation('dual_price','cpu',nn,shape=list(lam.shape),
                       reason='performance gate: vectorized CPU phase faster than complete CUDA transfer/sync at 30/100/500 nodes')
      lam = np.maximum(0.0, lam + alpha * subgradient)

  memory_bids = {"i": [], "j": [], "f": []}
  placed = best_y.sum(axis=1)
  with step_time.parallel_phase():  # each buyer asks for replicas it still needs
    from utils.compute_backend import cuda_compute_enabled,record_operation
    eligible=False
    if cuda_compute_enabled():
      bound=nn*nn*(nf+8)+17*nn*nf+8*nn+8*nf
      eligible=(nn>=100 and nf>=5 and bound<=64*1024*1024
                and all(a.dtype==np.float64 for a in (omega,placed,neighborhood,rho))
                and np.count_nonzero((omega>0)&(placed+1e-12<omega))>=250)
      if not eligible:
        record_operation('dual_memory_requests','cpu',nn,shape=[nn,nf],
                         reason='performance/buffer gate: >=100 nodes, >=5 functions, >=250 unmet pairs, float64 snapshots, <=64 MiB')
    if eligible:
      from models.bids_gpu import dual_memory_requests_cuda
      memory_bids=dual_memory_requests_cuda(omega,placed,data,neighborhood,rho,forbidden)
    else:_append_memory_requests(memory_bids,omega,placed,data,neighborhood,rho,forbidden)
  if not isinstance(memory_bids,pd.DataFrame):memory_bids=pd.DataFrame(memory_bids)

  gap_info = {
    "LB": best_lb, "UB": best_ub, "gap": gap,
    "inner_iterations": k, "lam": lam, "best_lam": best_lam,
    "lb_history": lb_history, "scores": scores,
  }
  return best_y, memory_bids, gap_info, n_active

def parse_arguments() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Run FaaS-MALD",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
  )
  parser.add_argument(
    "-c", "--config", help="Configuration file", type=str,
    default="config_files/manual_config.json",
  )
  parser.add_argument(
    "-j", "--parallelism",
    help="Number of parallel processes (-1: auto, 0: sequential)",
    type=int, default=-1,
  )
  parser.add_argument(
    "--disable_plotting",
    help="True to disable automatic plot generation for each experiment",
    default=False, action="store_true",
  )
  return parser.parse_known_args()[0]


def _capacity_state(
    local_optimizer: LocalOptimizer, sp_x: np.array, y: np.array, sp_r: np.array,
  ) -> Tuple[np.array, np.array, np.array, np.array]:
  capacity, residual_capacity, ell = local_optimizer.capacity(sp_x, y, sp_r)
  blackboard = np.maximum(0.0, capacity - sp_x)
  return capacity, residual_capacity, ell, blackboard


def _served(local_optimizer: LocalOptimizer, sold: np.array, scores: np.array, residual_capacity: np.array,
            y: np.array) -> np.array:
  """What the sellers can serve of the ``sold`` traffic of a round, all their functions together."""
  with step_time.untimed():
    i, j, f = np.nonzero(sold > 0)
    requests = pd.DataFrame({"i": i, "j": j, "f": f, "d": sold[i, j, f], "utility": scores[i, j, f]})
  requests, _ = local_optimizer.accept(requests, residual_capacity, y, first="utility")
  served = np.zeros_like(sold)
  served[requests["i"], requests["j"], requests["f"]] = requests["d"]
  return served


CERTIFICATE_COLUMNS = [
  "timestep", "outer_iteration", "LB", "UB", "gap", "inner_iterations", "stop_reason",
]


def _dual_options(solver_options: dict) -> dict:
  options = dict(solver_options.get("dual", {}))
  options.setdefault("alpha0", 1.0)
  options.setdefault("step_rule", "sqrt")
  options.setdefault("theta", 1.0)
  options.setdefault("max_inner_iterations", 50)
  options.setdefault("gap_tolerance", 0.01)
  options.setdefault("latency_weight", 0.0)
  options.setdefault("fairness_weight", 0.0)
  return options


@parallel_solver_run
def run(
    config: dict,
    parallelism: int,
    log_on_file: bool = False,
    disable_plotting: bool = False,
    *, local_optimizer: LocalOptimizer | None = None,
  ) -> str:
  method, config = named("FaaS-MALD", config, local_optimizer)
  certificate = []  # coordination_certificate.csv rows of the whole run
  folder = run_frame.run(
    config, parallelism, log_on_file=log_on_file, disable_plotting=disable_plotting,
    method=method, outputs=run_frame.LSP_OUTPUTS,
    solve_step=partial(_solve_step, options=_dual_options(config["solver_options"]),
                       certificate=certificate, local_optimizer=local_optimizer),
  )
  pd.DataFrame(certificate, columns=CERTIFICATE_COLUMNS).to_csv(
    os.path.join(folder, "coordination_certificate.csv"), index=False,
  )
  return folder


def _solve_step(ctx, t: int, data: dict, *, options: dict, certificate: list,
                local_optimizer: LocalOptimizer | None = None) -> run_frame.StepResult:
  Nn, Nf, tolerance = ctx.Nn, ctx.Nf, ctx.tolerance
  fixed = ctx.reference is not None
  if local_optimizer is None:
    local_optimizer = Linear(
      LSP_fixedr if fixed else LSP, start_additional_replicas, LSPr_fixedr if fixed else LSPr)
  sp_x, sp_omega, sp_r, sp_rho = local_optimizer.plan(ctx, ctx.step_data(data, t))
  sp_data = local_optimizer.data
  it = 0
  stop_searching = False
  best_solution_so_far = None
  best_cost_so_far = np.inf
  spr_obj = np.inf
  best_it_so_far = -1
  central = run_frame.Incumbent(-np.inf)
  y = np.zeros((Nn, Nn, Nf))
  omega = deepcopy(sp_omega)
  fairness = np.zeros((Nn, Nf))
  while not stop_searching:
    capacity, residual_capacity, ell, blackboard = _capacity_state(local_optimizer, sp_x, y, sp_r)
    coordination_rho = np.zeros_like(sp_rho) if fixed else sp_rho
    y_inc, memory_bids, gap_info, n_active = dual_coordination_round(
      omega, residual_capacity, sp_data, ctx.neighborhood, coordination_rho,
      options, ctx.latency, fairness,
      current_y=y, tolerance=tolerance,
    )
    y_inc = _served(local_optimizer, y_inc, gap_info["scores"], residual_capacity, y)
    additional_replicas = np.zeros((Nn, Nf))
    rmp_omega = y.sum(axis=1)
    allocation_changed = (np.abs(y_inc) > tolerance).any()
    if allocation_changed:
      y += y_inc
      y[np.abs(y) < tolerance] = 0.0
      rmp_omega = y.sum(axis=1)
      fairness += (rmp_omega > tolerance)
      with step_time.untimed():
        bad_nodes = check_ls_pr_feasibility_from_fixed_y(sp_data, y)
        if bad_nodes:
          raise RuntimeError(f"LSPr infeasible from fixed y assignments: {bad_nodes}")
      sp_x, sp_r, sp_rho, spr_obj = local_optimizer.settle(sp_x, y)
      omega = sp_omega - rmp_omega
      omega[np.abs(omega) < tolerance] = 0.0
    if len(memory_bids) > 0:
      additional_replicas, sp_rho = local_optimizer.grow(memory_bids, sp_r, sp_rho)
      sp_r += additional_replicas
      if (additional_replicas > tolerance).any():
        capacity, residual_capacity, ell, blackboard = _capacity_state(local_optimizer, sp_x, y, sp_r)
    with step_time.untimed():
      csol = local_optimizer.solution(sp_x, y, sp_r, sp_rho)
      cobj = run_frame.score(sp_data, csol)
      if spr_obj < best_cost_so_far or it == 0:
        best_cost_so_far = spr_obj
        best_solution_so_far = deepcopy(csol)
        best_it_so_far = it
    central.consider(csol, cobj, it)
    total_runtime = step_time.current_modelled()
    stop_searching, why_stop_searching = check_stopping_criteria(
      it, ctx.max_iterations, blackboard, omega, rmp_omega,
      a=additional_replicas, memory_bids=memory_bids,
      tolerance=tolerance, total_runtime=total_runtime, time_limit=ctx.time_limit,
    )
    if not stop_searching and not allocation_changed and not (
        additional_replicas > tolerance
      ).any():
      stop_searching = True
      why_stop_searching = "no dual progress"
    certificate.append(
      {
        "timestep": t,
        "outer_iteration": it,
        "LB": gap_info["LB"],
        "UB": gap_info["UB"],
        "gap": gap_info["gap"],
        "inner_iterations": gap_info["inner_iterations"],
        "stop_reason": why_stop_searching if stop_searching else "",
      }
    )
    if not stop_searching:
      it += 1
  with step_time.untimed():
    best = best_solution_so_far["sp"]
    objective = compute_centralized_objective(sp_data, best["x"], best["y"], best["z"])
  return run_frame.StepResult(
    solutions={"LSP": best, "LSPc": central.solution["sp"]},
    objective=objective,
    termination=(
      f"{why_stop_searching} "
      f"(it: {it}; fixed-C gap: {gap_info['gap']:.6f}; "
      f"fixed-C LB: {gap_info['LB']:.6f}; "
      f"fixed-C UB: {gap_info['UB']:.6f}; "
      f"inner: {gap_info['inner_iterations']}; "
      f"best it: {best_it_so_far}; "
      f"best centralized it: {central.iteration}; "
      f"total runtime: {total_runtime})"
    ),
    data=sp_data,
  )


if __name__ == "__main__":
  args = parse_arguments()
  config = load_configuration(args.config)
  run(config, args.parallelism, disable_plotting=args.disable_plotting)
