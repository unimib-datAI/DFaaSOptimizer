"""PLASMA and PLASMA-Welfare when a ``local_optimizer`` decides for each node.

A node keeps what its plan says and forwards the rest. Its room only grows: it opens places for its
neighbours, and never gives up what it has. It answers each request for its room; the neighbours
still know of it only what crosses an edge (heartbeats, and the offers of PLASMA-Welfare).
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from local_optimizers import LocalOptimizer
from plasma.core.node import PlasmaNode
from plasma.engine import PlasmaEngine
from plasma.welfare import Plan, WelfareEngine, WelfareNode
from utils import step_time


class AnsweringNode(PlasmaNode):

  def init_replicas(self):
    pass  # the plan of each step decides

  def _capacity_units(self, f):
    return 0  # what the plan keeps never competes for the room, and nothing else runs here

  def route_window(self, arrivals, round_):
    return super().route_window(arrivals - self.kept, round_)

  def receive(self, f, count, sender):
    self._xi[f] += count
    self._recv_from[self.params.nbrs.index(sender), f] += count

  def end_window(self):
    counts = super().end_window()
    self._spare_last = self.announced
    return counts

  def sb_pass(self, round_):
    return False  # AnsweringEngine opens places at the beginning of the next round


class _Answers:
  """What the two engines ask to the nodes."""

  def __init__(self, nodes, opts, rng, local_optimizer: LocalOptimizer):
    super().__init__(nodes, opts, rng)
    self.local_optimizer = local_optimizer

  def start(self, ctx, data) -> None:
    """The plans of a time step."""
    self.x, _, self.r, self.rho = self.local_optimizer.plan(ctx, data)
    self.y = np.zeros((ctx.Nn, ctx.Nn, ctx.Nf))
    self._announce()
    for node, kept in zip(self.nodes, self.x):
      node.kept = kept.astype(int)

  def _announce(self) -> None:
    _, spare, _ = self.local_optimizer.capacity(self.x, self.y, self.r)
    self.spare = np.array(spare)
    for node, own in zip(self.nodes, spare):
      node.announced = own

  def _ask(self, i, j, f, d, score) -> np.ndarray:
    """How many of the requests ``d`` the nodes j serve; who forwards a function never receives it."""
    accepted = np.zeros(len(f), dtype=int)
    asked = np.flatnonzero(~(self.y.sum(axis=1)[j, f] > 0))
    if len(asked):
      with step_time.untimed():
        requests = pd.DataFrame({"i": i, "j": j, "f": f, "d": d, "score": score}).iloc[asked]
      served, _ = self.local_optimizer.accept(requests, self.spare, self.y, first="score")
      accepted[asked] = served["d"]
      np.add.at(self.y, (i, j, f), accepted)
      # a node may give more than it announced
      np.subtract.at(self.spare, (j, f), accepted)
      np.maximum(self.spare, 0, out=self.spare)
    return accepted


class AnsweringEngine(_Answers, PlasmaEngine):

  def _route_all(self, round_, arrivals):
    if self.opts.k_sb > 0 and round_ > 0 and round_ % self.opts.k_sb == 0:
      self._open_places(round_)
    # each window exchanges all the traffic again
    self.y = np.zeros(self.y.shape)
    _, spare, _ = self.local_optimizer.capacity(self.x, self.y, self.r)
    self.spare = np.array(spare)
    self.local_optimizer.withdraw(self.y)
    super()._route_all(round_, arrivals)
    self._announce()

  def _route_node(self, i, round_, arrivals, prepared_weights=None):
    node = self.nodes[i]
    if not node.alive:
      return
    desired = node.route_window(arrivals[i], round_)
    f, k = np.nonzero(desired)
    if len(f) == 0:
      return
    wanted, j = desired[f, k], np.array(node.params.nbrs)[k]
    self.msg_count += int(wanted.sum())
    accepted = self._ask(np.full(len(f), i), j, f, wanted, node.params.beta[k, f])
    for function, neighbour, seller, count, served in zip(f, k, j, wanted, accepted):
      self.nodes[seller].receive(function, served, i)
      node.record_forward_results(function, neighbour, count, served)

  def _open_places(self, round_) -> None:
    """Instead of ``sb_pass``: for what the neighbours still forward and a node has no room for."""
    asked = []
    for i, node in enumerate(self.nodes):
      for j in node.params.nbrs:
        heartbeat = node.cache._fresh(j, round_, self.opts.staleness_rounds)
        if heartbeat is not None:
          open_ = (np.array(heartbeat.pull) > 0) & (self.spare[i] == 0) & (self.y[i].sum(axis=0) == 0)
          asked += [(j, i, f) for f in np.flatnonzero(open_)]
    if asked:
      more, self.rho = self.local_optimizer.grow(pd.DataFrame(asked, columns=["i", "j", "f"]), self.r, self.rho)
      self.r = self.r + more


class AnsweringWelfareNode(WelfareNode):
  """Only what nobody serves is for sale: the work a node keeps is never moved."""

  def reserve(self, receiver, epoch):
    reservation = super().reserve(receiver, epoch)
    if reservation is not None:
      items = tuple(offer for offer in reservation.items if not offer.local and offer.gain > self.opts.epsilon)
      self.reservation = replace(reservation, items=items) if items else None
    return self.reservation if reservation is not None else None

  def plan(self, reservations):
    offers = [(j, k, offer) for j, reservation in enumerate(reservations)
              for k, offer in enumerate(reservation.items)]
    served = self.ask([reservations[j].sender for j, _, _ in offers], [offer for _, _, offer in offers])
    accepted = [[0] * len(reservation.items) for reservation in reservations]
    for (j, k, _), count in zip(offers, served):
      accepted[j][k] = int(count)
    gain = sum(offer.gain * count for (_, _, offer), count in zip(offers, served))
    return Plan(self.r, self.x, tuple(map(tuple, accepted)), gain)

  def make_heartbeat(self):
    return replace(super().make_heartbeat(), spare=tuple(self.announced))


class AnsweringWelfareEngine(_Answers, WelfareEngine):

  def __init__(self, nodes, opts, rng, local_optimizer):
    super().__init__(nodes, opts, rng, local_optimizer)
    for j, node in enumerate(nodes):
      node.ask = lambda senders, offers, j=j: self._ask(
        np.array(senders), np.full(len(offers), j), np.array([offer.function for offer in offers]),
        np.array([offer.quantity for offer in offers]), [offer.gain for offer in offers])

  def _first_plans(self, alive):
    for i in alive:
      node = self.nodes[i]
      node.x = node.kept.copy()
      node.z = node.load - node.x

  def _negotiate_batch(self, round_, batch, pool):
    with step_time.parallel_phase():
      for i in step_time.timed(batch):
        self.accepted_trades += self.nodes[i].negotiate(round_, self._sender(i))

  def _send_heartbeats(self, round_):
    self._announce()
    super()._send_heartbeats(round_)
