"""Local rules of the one-shot auction, answered by each node itself.

``decentralized_auction`` asks seven functions what a node keeps, offers, accepts and
starts; its own use replicas with a linear capacity. ``NodeModelRules`` answers six of them
with ``call``, which knows one node at a time (``node_plan.node_plan``); ``define_bids``,
prices, order of the bids and stopping rules are those of the original.

There, ``r`` (replicas) is the concurrency of the only container of a function.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from run_faasmadea import define_bids, evaluate_bids
from utils import step_time
from utils.centralized import validate_centralized_solution

# (node, {function: load, alpha, elsewhere, gamma}, step, state) -> answer of `node-plan`
Call = Callable[[int, dict, dict, "dict | None"], dict]


class NodeModelRules:
  """The rules of one time step: it keeps the last answer of each node."""

  def __init__(self, names: list[str], call: Call):
    self.names = names
    self.call = call
    self.terms: list[dict] = []
    self.answers: list[dict] = []
    self.changed: set[int] = set()  # nodes whose places may be too many or too few
    self.rounds = 0

  def table(self) -> dict[str, Callable]:
    return {
      "define_bids": define_bids,
      **{name: getattr(self, name) for name in (
        "solve_subproblem", "compute_residual_capacity", "evaluate_bids",
        "compute_social_welfare", "start_additional_replicas", "combine_solutions",
      )},
    }

  # -- questions and answers

  def _ask(self, n: int, step: dict) -> dict:
    answer = self.call(n, self.terms[n], step, self.answers[n]["state"])
    self.answers[n] = {**self.answers[n], **answer}
    return answer

  def _named(self, values) -> dict:
    return {name: int(value) for name, value in zip(self.names, values)}

  def _table(self, part: str, field: str | None = None) -> np.ndarray:
    """One row per node and one column per function of a part of the last answers."""
    return np.array([
      [answer[part][name] if field is None else answer[part][name][field] for name in self.names]
      for answer in self.answers
    ], dtype=float)

  def _memory(self) -> np.ndarray:
    """Free memory in MB: ``define_bids`` asks for more places where it is not 0."""
    return np.array([answer["free_bytes"] / 1e6 for answer in self.answers])

  def _utilization(self, data: dict, served: np.ndarray, quota: np.ndarray) -> np.ndarray:
    needed = _matrix(data, "demand") * served
    return np.divide(needed, quota, out=np.zeros_like(needed), where=quota > 0)

  # -- the six rules, with the arguments and the results of the original ones

  def solve_subproblem(self, data: dict, agents: list, *_):
    """What each node keeps and with which containers, as if it could sell the rest to its
    most convenient neighbour (``LSP_detailed``)."""
    load, gamma = _matrix(data, "incoming_load"), _matrix(data, "gamma")
    alpha, elsewhere = _matrix(data, "alpha"), _best_neighbour(data)
    self.terms = [{
      name: {
        "load": _whole(load[n, f]), "alpha": alpha[n, f],
        "elsewhere": max(elsewhere[n, f], -gamma[n, f]), "gamma": gamma[n, f],
      } for f, name in enumerate(self.names)
    } for n in agents]
    self.answers = [{"state": None} for _ in agents]
    self.changed = set()
    with step_time.parallel_phase():
      for n in step_time.timed(agents):
        self._ask(n, {"plan": {}})
    x, quota = self._table("state", "kept"), self._table("state", "quota")
    omega = np.where(elsewhere > -gamma, load - x, 0.0)
    y = np.zeros((*load.shape[:1], *load.shape))
    objective = _local_objective(data, x, y)
    return (
      data, x, y, load - x - omega, omega, self._table("state", "concurrency"), self._memory(),
      self._utilization(data, x, quota), {"tot": objective}, {"tot": "node-plan"},
      {"tot": step_time.current_modelled()},
    )

  def compute_residual_capacity(self, x, y, r, data):
    ell = x + y.sum(axis=0)
    spare = self._table("spare")
    return ell + spare, spare, ell

  def evaluate_bids(self, bids: pd.DataFrame, blackboard, data, *, previous_y, **options):
    """Each seller takes what all its functions can bear together. The original rule then
    gives flows and prices for the quantities accepted."""
    sending, receiving = previous_y.sum(axis=1) > 1e-10, previous_y.sum(axis=0) > 1e-10
    accepted, sold = bids.copy(), np.zeros(previous_y.shape)
    with step_time.parallel_phase():
      for j in step_time.timed(np.unique(np.nonzero(blackboard)[0])):
        # same order and same bans as the original: a node never buys and sells a function
        rows = bids[bids["j"] == j].sort_values(by="b", ascending=False)
        rows = rows[[not (receiving[i, f] or sending[j, f]) for i, f in zip(rows["i"], rows["f"])]]
        if rows.empty:
          continue
        wanted = [[self.names[f], int(d)] for f, d in zip(rows["f"], rows["d"])]
        quantities = self._ask(j, {"accept": {"bids": wanted}})["accepted"]
        accepted.loc[rows.index, "d"] = quantities
        for i, f, quantity in zip(rows["i"], rows["f"], quantities):
          sold[i, j, f] += quantity
          sending[i, f] |= quantity > 0
          receiving[j, f] |= quantity > 0
        self.changed.update({j, *rows["i"]})
    # a seller that raised its concurrency gives more than it announced
    result = evaluate_bids(
      accepted, np.maximum(blackboard, sold.sum(axis=0)), data, previous_y=previous_y, **options
    )
    if not np.array_equal(result[0], sold):
      raise RuntimeError("the flows of the auction are not those the sellers accepted")
    return result

  def compute_social_welfare(self, spr, data, agents, solver_name, options, y, omega, parallelism, x):
    """Places and quotas chosen again for the traffic agreed so far."""
    with step_time.parallel_phase():
      for n in step_time.timed(sorted(self.changed)):
        self._ask(n, {"settle": {"sold": self._named(y[n].sum(axis=0))}})
    self.changed = set()
    if not np.array_equal(self._table("state", "bought"), y.sum(axis=0)):
      raise RuntimeError("the nodes and the auction disagree on the traffic bought")
    load = _matrix(data, "incoming_load")
    solution = [x, y, load - x - omega, omega, self._table("state", "concurrency"), self._memory()]
    # not "optimal": the auction would reuse it when flows do not change, but a node that
    # opened places in the meantime must still release those it does not need
    return solution, -_local_objective(data, x, y), "node-plan", step_time.current_modelled()

  def start_additional_replicas(self, memory_bids: pd.DataFrame, r, data, rho):
    before = self._table("state", "concurrency")
    with step_time.parallel_phase():
      for j, asked in step_time.timed(memory_bids.groupby("j"), key=lambda item: item[0]):
        counts = asked["f"].value_counts()
        requests = [counts.get(f, 0) for f in range(len(self.names))]
        self._ask(j, {"grow": {"requests": self._named(requests)}})
        self.changed.add(j)
    return self._table("state", "concurrency") - before, self._memory()

  def combine_solutions(self, Nn, Nf, data, load, x, r, rho, _x, y, *_):
    """The federation if the auction ended now: each node also keeps what it is worth
    keeping of the traffic nobody bought, and the rest goes to the cloud."""
    self.rounds += 1
    x, r = self._table("end", "kept"), self._table("end", "concurrency")
    y = y.copy()
    z = _matrix(data, "incoming_load") - x - y.sum(axis=1)
    # The checks on traffic only: with no demand the linear capacity asks for no replicas.
    traffic_only = {None: {**data[None], "demand": dict.fromkeys(data[None]["demand"], 0.0)}}
    validate_centralized_solution(x, y, z, np.zeros_like(r), traffic_only)
    served = x + y.sum(axis=0)
    return {"sp": {
      "x": x, "y": y, "z": z, "r": r, "xi": y.transpose(1, 0, 2), "rho": self._memory(),
      "U": self._utilization(data, served, self._table("end", "quota")),
      "nodes": [answer["end"] for answer in self.answers],
    }}


def _matrix(data: dict, name: str) -> np.ndarray:
  values = data[None]
  shape = values["Nn"][None], values["Nf"][None]
  return np.array([[values[name][(n + 1, f + 1)] for f in range(shape[1])] for n in range(shape[0])],
                  dtype=float)


def _best_neighbour(data: dict) -> np.ndarray:
  """The highest value of a request sold, over the neighbours; minus infinity without any."""
  values = data[None]
  Nn, Nf = values["Nn"][None], values["Nf"][None]
  best = np.full((Nn, Nf), -np.inf)
  for (n, m), linked in values["neighborhood"].items():
    if linked and n != m:
      best[n - 1] = np.maximum(best[n - 1], [values["beta"][(n, m, f + 1)] for f in range(Nf)])
  return best


def _whole(load: float) -> int:
  if load != int(load):
    raise ValueError(f"loads must be whole numbers of requests: {load}")
  return int(load)


def _local_objective(data: dict, x: np.ndarray, y: np.ndarray) -> float:
  """The objective of ``LSPr_x``, that the auction uses to compare its rounds."""
  load, sold = _matrix(data, "incoming_load"), y.sum(axis=1)
  value = (_matrix(data, "alpha") * x + _matrix(data, "delta") * sold
           - _matrix(data, "gamma") * (load - x - sold))
  return float((value / np.where(load > 0, load, 1.0)).sum())
