from __future__ import annotations

import os
from functools import partial

import numpy as np
from local_optimizers import LocalOptimizer, named
from utils import run_frame, step_time
import pandas as pd

from utils.faasmacro import compute_centralized_objective
from run_faasmacro import parallel_solver_run

from plasma.core.node import NodeParams, PlasmaNode
from plasma.core.types import PlasmaOptions
from plasma.engine import PlasmaEngine


def build_nodes(base_instance_data: dict, opts: PlasmaOptions, seed: int, *, node_class=PlasmaNode):
  d = base_instance_data[None]
  Nn = d["Nn"][None]
  Nf = d["Nf"][None]
  nodes = []
  for i in range(Nn):
    nbrs = tuple(
      j for j in range(Nn) if j != i and d["neighborhood"][(i + 1, j + 1)]
    )
    alpha = np.array([d["alpha"][(i + 1, f + 1)] for f in range(Nf)])
    gamma = np.array([d["gamma"][(i + 1, f + 1)] for f in range(Nf)])
    beta = np.array([
      [d["beta"][(i + 1, j + 1, f + 1)] for f in range(Nf)] for j in nbrs
    ]).reshape(len(nbrs), Nf)
    u_max = np.array([
      d["max_utilization"][f + 1] / d["demand"][(i + 1, f + 1)]
      for f in range(Nf)
    ])
    params = NodeParams(
      node_id=i, nbrs=nbrs, alpha=alpha, gamma=gamma, beta=beta,
      u_max=u_max, ram_cap=float(d["memory_capacity"][i + 1]),
      ram_req=np.array([d["memory_requirement"][f + 1] for f in range(Nf)]),
    )
    node = node_class(params, opts, np.random.default_rng(seed * 1000 + i))
    node.init_replicas()
    nodes.append(node)
  return nodes


OUTPUTS = {"LSPc": run_frame.Output(checkpoint=True)}


@parallel_solver_run
def run(
    config: dict, parallelism: int, log_on_file: bool = False,
    disable_plotting: bool = False, *, welfare: bool = False,
    local_optimizer: LocalOptimizer | None = None,
  ) -> str:
  # The original PLASMA stays single-process; Welfare parallelizes local DP only.
  if welfare:
    from plasma.welfare import WelfareOptions
    opts = WelfareOptions.from_config(config)
  else:
    opts = PlasmaOptions.from_config(config)
  method, config = named("Plasma-Welfare" if welfare else "Plasma", config, local_optimizer)
  if local_optimizer is not None and opts.W != 1:
    raise ValueError("local_optimizer needs windows of PLASMA with W = 1: its nodes count the requests of a step")
  # the engine, its nodes and generators persist across the steps of the run
  state = {"engine": None, "messages": [], "trades": []}
  folder = run_frame.run(
    config, parallelism, log_on_file=log_on_file, disable_plotting=disable_plotting,
    method=method, outputs=OUTPUTS,
    solve_step=partial(_solve_step, opts=opts, welfare=welfare, state=state, local_optimizer=local_optimizer),
  )
  pd.DataFrame(state["messages"]).to_csv(os.path.join(folder, "plasma_messages.csv"), index=False)
  if welfare:
    pd.DataFrame(state["trades"]).to_csv(os.path.join(folder, 'plasma_welfare.csv'), index=False)
  return folder


def _engine(ctx, opts, welfare: bool, local_optimizer):
  seed = ctx.config["seed"]
  if local_optimizer is not None:
    from plasma import answering
    node, engine = ((answering.AnsweringWelfareNode, answering.AnsweringWelfareEngine) if welfare else
                    (answering.AnsweringNode, answering.AnsweringEngine))
    return engine(build_nodes(ctx.base_data, opts, seed, node_class=node), opts,
                  np.random.default_rng(seed), local_optimizer)
  if welfare:
    from plasma.welfare import WelfareNode, WelfareEngine
    nodes = build_nodes(ctx.base_data, opts, seed, node_class=WelfareNode)
    return WelfareEngine(nodes, opts, np.random.default_rng(seed), parallelism=ctx.parallelism)
  nodes = build_nodes(ctx.base_data, opts, seed)
  return PlasmaEngine(nodes, opts, np.random.default_rng(seed))


def _solve_step(ctx, t: int, data: dict, *, opts, welfare: bool, state: dict,
                local_optimizer: LocalOptimizer | None = None) -> run_frame.StepResult:
  """At most ``rounds_per_step`` complete rounds on a W-second arrival window."""
  Nn, Nf = ctx.Nn, ctx.Nf
  with step_time.untimed():  # set-up and load conversion: not the decision
    if state["engine"] is None:
      state["engine"] = _engine(ctx, opts, welfare, local_optimizer)
    engine = state["engine"]
    d = ctx.base_data[None]
    loadt = data[None]["incoming_load"]
    load = np.array([
      [loadt[(n + 1, f + 1)] for f in range(Nf)]
      for n in range(Nn)
    ])
    # The engine admits whole requests. Reject the fractional remainder rather
    # than invent traffic when a short window rounds above the original load.
    arrivals = np.floor(load * opts.W).astype(int)
    msgs_before, hb_before = engine.msg_count, engine.hb_count
  if local_optimizer is not None:
    engine.start(ctx, data)
  res = engine.run_rounds(opts.rounds_per_step, arrivals, time_limit=ctx.time_limit)
  with step_time.untimed():  # outputs of the step
    # Shared artifacts and objective use requests/second, like the other models.
    x, y, z, xi = res.x, res.y, res.z, res.xi
    if opts.W != 1. or not np.array_equal(load, arrivals):
      x, y, xi = res.x / opts.W, res.y / opts.W, res.xi / opts.W
      z = np.maximum(0., load - x - y.sum(axis=1))
    if welfare:
      state["trades"].append({'time': t, 'rounds': res.completed_rounds,
                              'accepted_trades': engine.accepted_trades})
    ram_cap = np.array([d["memory_capacity"][n + 1] for n in range(Nn)])
    ram_req = np.array([d["memory_requirement"][f + 1] for f in range(Nf)])
    demand = np.array([
      [d["demand"][(n + 1, f + 1)] for f in range(Nf)] for n in range(Nn)
    ])
    with np.errstate(divide="ignore", invalid="ignore"):
      U = np.where(
        res.r > 0,
        demand * (x + xi.sum(axis=1)) / np.maximum(res.r, 1),
        0.0,
      )
    rho = ram_cap - (res.r * ram_req[None, :]).sum(axis=1)
    seconds = res.completed_rounds * opts.W
    state["messages"].append({
      "t": t,
      "msgs_per_node_s": (engine.msg_count - msgs_before) / (Nn * seconds),
      "hb_per_node_s": (engine.hb_count - hb_before) / (Nn * seconds),
    })
    solution = dict(x=x, y=y, z=z, r=res.r, xi=xi, rho=rho, U=U)
    if local_optimizer is None:
      objective = compute_centralized_objective(data, x, y, z)
    else:  # each node keeps more, if it can
      csol = local_optimizer.solution(engine.x, engine.y, engine.r, engine.rho)
      data = local_optimizer.data
      solution, objective = csol["sp"], run_frame.score(data, csol)
  # format matches results_postprocessing's shared parser (run.py
  # load_termination_condition): "{criterion} (it: {iteration}; obj.
  # deviation: {deviation})". Check the time reason first, including a final round
  # that exhausts the time limit and maximum round count together.
  criterion = "round budget exhausted" if welfare else "converged"
  if res.time_limit_reached:
    criterion = f"reached time limit: {step_time.current_modelled()} >= {ctx.time_limit}"
  return run_frame.StepResult(
    solutions={"LSPc": solution},
    objective=objective,
    # with a local_optimizer the index of the last round, like the methods that already have one
    termination=f"{criterion} (it: {res.completed_rounds - (local_optimizer is not None)}; obj. deviation: {None})",
    data=data,
  )
