"""How each node decides, apart from the algorithm that makes the nodes deal with each other.

An algorithm (``decentralized_auction``, ``decentralized_greedy_rr``, ``decentralized_gcaa``,
``hierarchical_auction.runner``, ``run_faasmadea``, ``madea2``,
``hierarchical_auction.madea_cycles_runner`` and ``madea_level_cycles_runner``,
``decentralized_diffusion``, ``decentralized_powerd``, ``decentralized_dual``) asks its
``local_optimizer`` six questions and does not know which one it has; a local optimizer does not
know the algorithm.
``linear.Linear``: replicas with a fixed capacity, the local problems of the project (the default).
``node_model.optimizer.NodeModel``: one container per function, with the nanoFaaS simulator.

Arrays are by node and function; ``y[i, j, f]`` is the traffic that node i sends to node j. A
replica of ``NodeModel`` is a request in parallel.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class LocalOptimizer(Protocol):
  name: str   # ends the name of the method in the results
  data: dict  # the step, for the algorithm and for the common checks on its solution
  # ``accept`` also adds replicas. If not, the algorithms that start them while they assign (MADEA,
  # diffusion) sell the free capacity and start them with their own formula, without ``accept``.
  accept_grows: bool

  def plan(self, ctx, data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Starts a time step: traffic each node keeps, traffic it offers, replicas, free memory."""

  def capacity(self, x: np.ndarray, y: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What each node can serve in all, how much more than now, and what it serves now."""

  def accept(
    self, requests: pd.DataFrame, spare: np.ndarray, y: np.ndarray, first: str | None = None,
  ) -> tuple[pd.DataFrame, np.ndarray]:
    """The requests (columns i, j, f, d) with the ``d`` that each seller can serve, and the spare
    capacity for them. A seller starts from the highest ``first``, or follows the order given. An
    algorithm may ask more than once, with the ``y`` agreed so far, before another question.
    Afterwards it may give traffic of one buyer to another, for the same seller and function."""

  def settle(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Traffic each node keeps, replicas and free memory for the traffic agreed so far, and the cost
    of the round."""

  def grow(self, requests: pd.DataFrame, r: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replicas to add for the buyers (columns i, j, f) that found no seller, and free memory left.
    In MADEA2 the buyers also say how many requests they have left (d) and the value of each (v)."""

  def solution(self, x: np.ndarray, y: np.ndarray, r: np.ndarray, rho: np.ndarray) -> dict:
    """The federation if the algorithm ended now, as ``combine_solutions`` gives it."""
