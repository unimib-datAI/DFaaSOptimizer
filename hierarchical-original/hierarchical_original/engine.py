"""The Section IV.B auction. Each pass owns its reservations and demand balance."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from math import ceil
from typing import cast

import numpy as np
import pandas as pd

from local_optimizers import LocalOptimizer
from utils import communication, step_time

from .market import (
  AcceptedAllocation,
  CapacityTokenManager,
  FloatArray,
  LevelResult,
  TokenRequest,
  apply_allocations,
)
from .structures import Structure, StructureGraph, compute_structure_price, generate_structure_bid

_TOL = 1e-10


class HierarchicalAuctionEngine:
  """Run one auction round at each structure level."""

  iterative = False

  def __init__(
    self,
    neighborhood: FloatArray,
    num_functions: int,
    service_quantum: FloatArray,
    max_depth: int = 3,
    auction_options: dict | None = None,
    modelled_time_limit: float | None = None,
    local_optimizer: LocalOptimizer | None = None,
  ) -> None:
    """Without ``local_optimizer`` a seller serves all the tokens it announced."""
    self._neighborhood = neighborhood
    self._neighbors = [set(np.flatnonzero(row > 0).tolist()) for row in neighborhood]
    self._num_nodes = neighborhood.shape[0]
    self._num_functions = num_functions
    self._service_quantum = np.broadcast_to(
      np.asarray(service_quantum, dtype=float),
      (num_functions,),
    )
    self.max_depth = max_depth
    self._modelled_time_limit = modelled_time_limit
    self._local_optimizer = local_optimizer
    self._options = dict(auction_options or {})

    self._structure_graph = StructureGraph(neighborhood, max_depth=max_depth)

  def _budget_exhausted(self) -> bool:
    return (
      self._modelled_time_limit is not None
      and step_time.current_modelled() >= self._modelled_time_limit
    )

  def _served(
    self,
    allocations: list[AcceptedAllocation],
    token_manager: CapacityTokenManager,
    y: FloatArray,
  ) -> list[AcceptedAllocation]:
    """Check all functions together and close any sale the seller cannot fill."""
    if self._local_optimizer is None:
      return allocations
    requests = pd.DataFrame(
      [(a.buyer_node, a.seller_node, a.function, a.quantity, a.bid_value) for a in allocations],
      columns=["i", "j", "f", "d", "b"],
    )
    requests, _ = self._local_optimizer.accept(
      requests, token_manager.tokens.astype(float), y, first="b"
    )
    served = []
    for a, quantity in zip(allocations, requests["d"].tolist()):
      if quantity < a.quantity:
        token_manager.close(a.seller_node, a.function)
      if quantity > 0:
        tokens = int(np.ceil(quantity / self._service_quantum[a.function]))
        served.append(replace(a, tokens=tokens, quantity=float(quantity)))
    return served

  def _aggregate_cuda(self, structures, values, field):
    from utils.compute_backend import cuda_compute_enabled, record_operation

    if not cuda_compute_enabled():
      return False
    count = len(structures)
    members_count = sum(len(s.member_nodes) for s in structures.values())
    bound = values.nbytes + 8 * members_count + 8 * (count + 1) + 8 * count * values.shape[1]
    if (
      count < 500
      or members_count < 250000
      or values.shape[1] < 5
      or bound > 64 * 1024 * 1024
      or values.dtype not in (np.dtype("float64"), np.dtype("int64"))
    ):
      record_operation(
        "aggregate_groups",
        "cpu",
        count,
        shape=[count, values.shape[1], members_count],
        reason=f"{field}: outside measured large overlapping int64/float64 domain (500 groups, 250000 memberships, 5 functions, 64 MiB)",
      )
      return False
    step_time.mark_shared_device()
    from models.numeric_gpu import aggregate_groups_cuda

    groups = [sorted(s.member_nodes) for s in structures.values()]
    offsets = [0] + list(np.cumsum([len(group) for group in groups]))
    rows = aggregate_groups_cuda(values, [i for group in groups for i in group], offsets)
    for structure, row in zip(structures.values(), rows):
      setattr(structure, field, row)
    return True

  @step_time.parallel
  def _aggregate_residual_demand(
    self,
    structures: dict[int, Structure],
    omega: FloatArray,
  ) -> None:
    """Ω_{S_i^(ℓ)}^f = Σ_{k∈S_i^(ℓ)} ω_k^{f,res}  (Eq.24)."""
    if self._aggregate_cuda(structures, omega, "residual_demand"):
      return
    for s in step_time.timed(structures.values(), key=id):
      members = sorted(s.member_nodes)
      s.residual_demand = omega[members, :].sum(axis=0)

  def _get_eta(self, level: int) -> float:
    eta_raw = self._options.get("eta", 0.5)
    if isinstance(eta_raw, (int, float)):
      return float(eta_raw)
    eta_list = list(cast(Sequence[float], eta_raw))
    idx = min(level - 1, len(eta_list) - 1)
    return float(eta_list[idx])


class IterativeHierarchicalAuctionEngine(HierarchicalAuctionEngine):
  """Repeat the auction within each level until no more trades are possible."""

  iterative = True


def run_hierarchy(
  engine: HierarchicalAuctionEngine, config: dict, *, x, replicas, free_memory, time_limit, **state
) -> LevelResult:
  """Run the paper auction on residual demand, holding level-one flows fixed."""
  auction = _ManuscriptAuction(engine, time_limit, config.get("hierarchy_eta"))
  return auction.run(x, replicas, free_memory, **state)


class _ManuscriptAuction:
  """One hierarchy pass. Only grants made in this pass can be outbid."""

  def __init__(
    self, engine: HierarchicalAuctionEngine, time_limit: float | None, eta: float | None
  ):
    self.engine = engine
    self.time_limit = time_limit
    self.eta = eta
    if eta is not None and (not np.isfinite(eta) or eta < 0):
      raise ValueError("hierarchy_eta must be finite and non-negative")
    self.quantum = engine._service_quantum
    self.epsilon = float(engine._options.get("epsilon", 1e-4))
    self.grants: dict[tuple[int, int], list[AcceptedAllocation]] = defaultdict(list)

  def _expired(self) -> bool:
    return self.engine._budget_exhausted() or (
      self.time_limit is not None and step_time.current_modelled() >= self.time_limit
    )

  def run(
    self, x, replicas, free_memory, *, y, omega, residual_capacity, node_prices, latency, fairness
  ) -> LevelResult:
    # IV.B uses the unpenalized margin. Latency and fairness remain level-one inputs.
    engine = self.engine
    result = LevelResult(y.copy(), omega.copy())
    if engine.max_depth < 2 or not (omega > _TOL).any() or self._expired():
      return result
    graph = engine._structure_graph
    structures = graph.build_level1(engine._num_functions)
    tokens = CapacityTokenManager(residual_capacity, self.quantum)
    memory = free_memory.copy()

    for level in range(2, engine.max_depth + 1):
      if self._expired() or not (result.omega > _TOL).any():
        break
      # Level 2 trades on the one-hop sets themselves, including complete graphs.
      if level > 2:
        structures = graph.aggregate_to_next_level(structures, engine._num_functions)
        if not structures:
          break
      while (result.omega > _TOL).any() and not self._expired():
        communication.hierarchy_state(structures, *omega.shape)
        engine._aggregate_residual_demand(structures, result.omega)
        bids = self._offers(level, structures, result, tokens, node_prices)
        # Price the advertised tokens first. A losing link must not open
        # places that a stateful seller could announce in a later auction.
        if engine._local_optimizer is not None and bids and (memory > 0).any():
          tokens = self._expand(x, replicas, memory, y, tokens, bids)
        offers = self._eligible(bids, tokens)
        communication.hierarchy_requests(offers, *omega.shape)
        accepted = self._clear(offers, result, tokens)
        communication.hierarchy_results(offers, accepted)
        if not accepted:
          if engine.iterative and offers:
            # _served closed the refusing seller/function. Other sellers may remain.
            continue
          break
        # Replaying the live grants restores displaced demand exactly once.
        live = [a for group in self.grants.values() for a in group]
        result = LevelResult(*apply_allocations(y, omega, live), live)
        if not engine.iterative:
          break
    return result

  def _expand(self, x, replicas, free_memory, y, tokens, bids) -> CapacityTokenManager:
    """Ask each node once for extra replicas, sharing RAM across its functions."""
    optimizer = self.engine._local_optimizer
    wanted = np.zeros_like(tokens.tokens)
    for bid in bids:
      wanted[bid.seller_node, bid.function] += bid.tokens
    need = (wanted > tokens.tokens) & (free_memory[:, None] > 0)
    links = [
      (b.buyer_node, b.seller_node, b.function) for b in bids if need[b.seller_node, b.function]
    ]
    if not links:
      return tokens
    requests = pd.DataFrame(links, columns=["i", "j", "f"])
    communication.requests("memory_request", requests)
    extra, _ = optimizer.grow(requests, replicas.copy(), free_memory.copy())
    # Capacity is measured relative to the original y. Rebase only these
    # sellers, charging their live grants even for partially filled tokens.
    sellers = need.any(axis=1)
    free_memory[sellers] = 0
    _, expanded, _ = optimizer.capacity(x, y, replicas + extra)
    remaining = tokens.tokens * self.quantum
    remaining[sellers] = expanded[sellers]
    for (j, f), grants in self.grants.items():
      if sellers[j]:
        remaining[j, f] -= sum(a.tokens for a in grants) * self.quantum[f]
    return CapacityTokenManager(remaining, self.quantum)

  @step_time.parallel
  def _prices(self, level, structures, tokens, prices):
    eta = self.engine._get_eta(level) if self.eta is None else self.eta
    # Free tokens change on every round, even when the structures are reused.
    on_device = self.engine._aggregate_cuda(structures, tokens.tokens, "indicative_tokens")
    for root, structure in step_time.timed(structures.items(), key=lambda item: item[0]):
      structure.structure_price = compute_structure_price(
        structure,
        prices,
        tokens.tokens,
        eta,
        epsilon=self.epsilon,
        token_sum=structure.indicative_tokens if on_device else None,
      )

  def _offers(self, level, structures, result, tokens, prices) -> list[TokenRequest]:
    """Route each physical bid through its best eligible buyer structure."""
    self._prices(level, structures, tokens, prices)
    sending = result.y.sum(axis=1) > _TOL
    buying = (result.omega > _TOL) & (result.y.sum(axis=0) <= _TOL)
    # For any physical edge i->j, every set containing i is adjacent to the
    # set rooted at j. If that is the buyer set, the set rooted at i contains
    # j as well. Choose the best price once per buyer, before visiting sellers.
    best = np.full(prices.shape, -np.inf)
    roots = np.full(prices.shape, -1, dtype=int)
    for root, structure in structures.items():
      if not structure.adjacent_structures or not structure.has_any_residual_demand():
        continue
      members = np.asarray(list(structure.member_nodes))
      price = structure.structure_price
      improve = price > best[members]
      roots[members] = np.where(improve, root, roots[members])
      best[members] = np.maximum(price, best[members])

    bids = []
    for i, f in zip(*np.nonzero(buying & (roots >= 0))):
      for j in self.engine._neighbors[i] - {i}:
        if sending[j, f]:
          continue
        bid = generate_structure_bid(best[i, f], prices[j, f], self.epsilon)
        value = bid - prices[j, f]
        if value > 0:
          quantity = result.omega[i, f]
          count = ceil(quantity / self.quantum[f])
          bids.append(TokenRequest(level, roots[i, f], i, j, f, count, value, quantity))
    return bids

  def _eligible(self, bids, tokens) -> list[TokenRequest]:
    """Only free tokens and strictly outbiddable reservations can be requested."""
    offers = []
    alternatives = np.zeros_like(tokens.tokens)
    for bid in bids:
      i, j, f = bid.buyer_node, bid.seller_node, bid.function
      available = tokens.available_tokens(j, f) + sum(
        a.tokens
        for a in self.grants.get((j, f), ())
        if a.buyer_node != i and a.bid_value < bid.bid_value
      )
      count = min(available, bid.tokens)
      if count:
        offers.append(
          replace(bid, tokens=count, quantity=min(bid.quantity, count * self.quantum[f]))
        )
        alternatives[i, f] += 1
    # Distinct eligible physical sellers, not the number of overlapping structures.
    return sorted(
      offers,
      key=lambda a: (
        -a.bid_value,
        alternatives[a.buyer_node, a.function],
        a.buyer_node,
        a.seller_node,
        a.function,
      ),
    )

  def _clear(self, offers, result, tokens) -> list[AcceptedAllocation]:
    """Reserve spare tokens first, then transfer strictly lower bids from earlier rounds."""
    remaining = result.omega.copy()
    spare = tokens.tokens.copy()
    sending, receiving = result.y.sum(axis=1) > _TOL, result.y.sum(axis=0) > _TOL
    fresh, transfers = [], []
    for offer in offers:
      i, j, f = offer.buyer_node, offer.seller_node, offer.function
      if receiving[i, f] or sending[j, f] or remaining[i, f] <= _TOL:
        continue
      q = self.quantum[f]
      count = min(offer.tokens, ceil(remaining[i, f] / q))
      new = min(count, spare[j, f])
      if new:
        quantity = min(remaining[i, f], new * q)
        fresh.append(
          AcceptedAllocation(
            offer.level, offer.buyer_structure, i, j, f, new, quantity, offer.bid_value
          )
        )
        spare[j, f] -= new
        remaining[i, f] -= quantity
      if new < count:
        shifted = self._transfer(offer, count - new, remaining[i, f])
        if shifted:
          transfers.append(shifted)
          remaining[i, f] -= shifted.quantity
        elif not new:
          continue
      sending[i, f] = receiving[j, f] = True

    if fresh:
      fresh = self.engine._served(fresh, tokens, result.y)
      tokens.commit(fresh)
    accepted = fresh + transfers
    for grant in accepted:
      self.grants[grant.seller_node, grant.function].append(grant)
    return accepted

  def _transfer(self, offer, count, demand) -> AcceptedAllocation | None:
    """A transfer changes the buyer of a sold token, without selling it twice."""
    j, f = offer.seller_node, offer.function
    old = self.grants[j, f]
    old.sort(key=lambda a: a.bid_value)
    moved = 0
    displaced = []
    for index, grant in enumerate(old):
      if moved >= count or grant.bid_value >= offer.bid_value:
        break
      if grant.buyer_node == offer.buyer_node:
        continue
      take = min(count - moved, grant.tokens)
      amount = min(take * self.quantum[f], grant.quantity)
      old[index] = replace(grant, tokens=grant.tokens - take, quantity=grant.quantity - amount)
      moved += take
      displaced.append((grant.buyer_node, j, f))
    if not moved:
      return None
    communication.capacity_replies(displaced)
    self.grants[j, f] = [a for a in old if a.tokens]
    return AcceptedAllocation(
      offer.level,
      offer.buyer_structure,
      offer.buyer_node,
      j,
      f,
      moved,
      min(demand, moved * self.quantum[f]),
      offer.bid_value,
    )
