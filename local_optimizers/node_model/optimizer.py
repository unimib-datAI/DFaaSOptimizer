"""``NodeModel``: what the nodes decide with the nanoFaaS node model, each one by itself.

It asks ``call``, which knows one node at a time (``node_plan.node_plan``), and keeps the last
answers.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from utils import step_time
from utils.centralized import validate_centralized_solution
from utils.faasmacro import compute_centralized_objective

# (node, {function: load, alpha, elsewhere, gamma}, step, state) -> answer of `node-plan`
Call = Callable[[int, dict, dict, "dict | None"], dict]


class NodeModel:
  """A ``LocalOptimizer``. ``steps`` has, for each time step, ``terms`` (load and values of every
  node) and the ``best`` solution, with its ``value`` and the state of its nodes."""

  name = "node-model"
  accept_grows = True

  def __init__(self, names: list[str], call: Call):
    self.names, self.call = names, call
    self.steps: list[dict] = []

  # -- one node

  def _ask(self, n: int, step: dict) -> dict:
    answer = self.call(n, self.steps[-1]["terms"][n], step, self.answers[n]["state"])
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

  def _memory(self, field: str = "free_bytes") -> np.ndarray:
    """Free memory in MB."""
    return np.array([answer[field] / 1e6 for answer in self.answers])

  def _settle(self) -> None:
    """After the sales, who sold or bought and who opened places chooses places and quotas again."""
    if self.changed:
      with step_time.parallel_phase():
        for n in step_time.timed(sorted(self.changed)):
          self._ask(n, {"settle": {"sold": self._named(self.sold[n])}})
      self.changed.clear()

  @staticmethod
  def _sellers(nodes):
    """They work at the same time. An algorithm that asks one of them in a phase of its own (MADEA)
    already measures its time."""
    if step_time.in_phase():
      yield from nodes
    else:
      with step_time.parallel_phase():
        yield from step_time.timed(nodes)

  def _check_traffic(self, y: np.ndarray) -> None:
    if not np.array_equal(self._table("state", "bought"), y.sum(axis=0)):
      raise RuntimeError("the nodes and the algorithm disagree on the traffic bought")

  # -- the questions of the algorithm

  def plan(self, ctx, data):
    """What each node keeps, as if it could sell the rest to its most convenient neighbour
    (``LSP_detailed``), and what it would sell."""
    # The common checks compare the CPU with the quota. `node-plan` checks the memory: the one of a
    # container is not proportional to its concurrency.
    F = range(1, len(self.names) + 1)
    self.data = {None: {
      **data[None], "max_utilization": dict.fromkeys(F, 1.0), "memory_requirement": dict.fromkeys(F, 0),
    }}
    load, gamma = _matrix(data, "incoming_load"), _matrix(data, "gamma")
    alpha, elsewhere = _matrix(data, "alpha"), _best_neighbour(data)
    self.steps.append({"value": -np.inf, "best": None, "terms": [{
      name: {
        "load": _whole(load[n, f]), "alpha": alpha[n, f],
        "elsewhere": max(elsewhere[n, f], -gamma[n, f]), "gamma": gamma[n, f],
      } for f, name in enumerate(self.names)
    } for n in ctx.agents]})
    self.answers: list[dict] = [{"state": None} for _ in ctx.agents]
    # nodes that opened places nobody was asked to use yet, and nodes to settle
    self.opened: set[int] = set()
    self.changed: set[int] = set()
    with step_time.parallel_phase():
      for n in step_time.timed(ctx.agents):
        self._ask(n, {"plan": {}})
    x = self._table("state", "kept")
    self.sold = np.zeros(x.shape)
    return x, np.where(elsewhere > -gamma, load - x, 0.0), self._table("state", "concurrency"), self._memory()

  def capacity(self, x, y, r):
    self._settle()
    load, spare = x + y.sum(axis=0), self._table("spare")
    return load + spare, spare, load

  def accept(self, requests, spare, y, first=None):
    """Each seller takes what all its functions can bear together."""
    sending, receiving = y.sum(axis=1) > 1e-10, y.sum(axis=0) > 1e-10
    served, flows = requests.assign(d=0), np.zeros(y.shape)
    for j in self._sellers(np.unique(requests["j"].to_numpy(dtype=int))):
      rows = requests[requests["j"] == j]
      if first is not None:
        rows = rows.sort_values(by=first, ascending=False)
      # a node never buys and sells the same function
      rows = rows[[not (receiving[i, f] or sending[j, f]) for i, f in zip(rows["i"], rows["f"])]]
      if rows.empty:
        continue
      wanted = [[self.names[f], int(d)] for f, d in zip(rows["f"], rows["d"])]
      quantities = self._ask(j, {"accept": {"bids": wanted}})["accepted"]
      served.loc[rows.index, "d"] = quantities
      for i, f, quantity in zip(rows["i"], rows["f"], quantities):
        flows[i, j, f] += quantity
        sending[i, f] |= quantity > 0
        receiving[j, f] |= quantity > 0
      self.changed.update({j, *rows["i"]})
    self.changed |= self.opened
    self.opened.clear()
    self.sold = (y + flows).sum(axis=1)
    # a seller that raised its concurrency gives more than it announced
    return served, np.maximum(spare, flows.sum(axis=0))

  def settle(self, x, y):
    # outbid buyers sell less than when their sellers were asked
    sold = y.sum(axis=1)
    self.changed.update(np.nonzero((sold != self.sold).any(axis=1))[0].tolist())
    self.sold = sold
    self._settle()
    self._check_traffic(y)
    return x, self._table("state", "concurrency"), self._memory(), -_local_objective(self.data, x, y)

  def grow(self, requests, r, rho):
    self._settle()
    before = self._table("state", "concurrency")
    with step_time.parallel_phase():
      for j, asked in step_time.timed(requests.groupby("j"), key=lambda item: item[0]):
        if "v" in asked:
          offers = [[self.names[f], int(d), v] for f, d, v in zip(asked["f"], asked["d"], asked["v"])]
          self._ask(j, {"grow": {"offers": offers}})
        else:
          counts = asked["f"].value_counts()
          self._ask(j, {"grow": {"requests": self._named(counts.get(f, 0) for f in range(len(self.names)))}})
        self.opened.add(j)
    return self._table("state", "concurrency") - before, self._memory()

  def solution(self, x, y, r, rho):
    """Each node also keeps what it is worth keeping of the traffic nobody bought, and the rest
    goes to the cloud."""
    self._settle()
    self._check_traffic(y)
    x, r, y = self._table("end", "kept"), self._table("end", "concurrency"), y.copy()
    z = _matrix(self.data, "incoming_load") - x - y.sum(axis=1)
    # The checks on traffic only: with no demand the linear capacity asks for no replicas.
    traffic_only = {None: {**self.data[None], "demand": dict.fromkeys(self.data[None]["demand"], 0.0)}}
    validate_centralized_solution(x, y, z, np.zeros_like(r), traffic_only)
    needed, quota = _matrix(self.data, "demand") * (x + y.sum(axis=0)), self._table("end", "quota")
    solution = {
      "x": x, "y": y, "z": z, "r": r, "xi": y.transpose(1, 0, 2), "rho": self._memory("end_free_bytes"),
      "U": np.divide(needed, quota, out=np.zeros_like(needed), where=quota > 0),
      "nodes": [answer["end"] for answer in self.answers],
    }
    step, value = self.steps[-1], compute_centralized_objective(self.data, x, y, z)
    if value > step["value"]:
      step.update(value=value, best=solution)
    return {"sp": solution}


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
