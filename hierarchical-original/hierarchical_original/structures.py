"""Physical one-hop neighborhoods, recursive aggregation and Section IV.B prices."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .market import FloatArray


@dataclass
class Structure:
  """Coordination domain at a given hierarchy level.

  A structure combines adjacent sets from the previous level.
  Each node owns and accounts for its capacity tokens.
  """

  level: int
  root_node: int
  member_nodes: set[int]
  adjacent_structures: set[int]
  num_functions: int

  residual_demand: FloatArray = field(init=False)
  structure_price: FloatArray = field(init=False)
  indicative_tokens: np.ndarray | None = field(init=False, default=None, repr=False)

  def __post_init__(self) -> None:
    self.residual_demand = np.zeros(self.num_functions, dtype=float)
    self.structure_price = np.zeros(self.num_functions, dtype=float)

  def has_any_residual_demand(self, tolerance: float = 1e-10) -> bool:
    return bool((self.residual_demand > tolerance).any())


class StructureGraph:
  def __init__(
    self,
    neighborhood: FloatArray,
    max_depth: int = 5,
  ) -> None:
    self._neighborhood = neighborhood
    self._num_nodes = neighborhood.shape[0]
    self.max_depth = max_depth

  def build_level1(self, num_functions: int) -> dict[int, Structure]:
    structures: dict[int, Structure] = {}
    for i in range(self._num_nodes):
      neighbors = set(np.nonzero(self._neighborhood[i])[0])
      members = {i} | neighbors
      structures[i] = Structure(
        level=1,
        root_node=i,
        member_nodes=members,
        adjacent_structures=set(),
        num_functions=num_functions,
      )
    self.build_adjacency(structures)
    return structures

  def build_adjacency(self, structures: dict[int, Structure]) -> None:
    roots = sorted(structures.keys())
    for s in structures.values():
      s.adjacent_structures.clear()
    for idx_a, ri in enumerate(roots):
      si = structures[ri]
      for rj in roots[idx_a + 1 :]:
        sj = structures[rj]
        if self.are_adjacent(si, sj):
          si.adjacent_structures.add(rj)
          sj.adjacent_structures.add(ri)

  def are_adjacent(self, si: Structure, sj: Structure) -> bool:
    for u in si.member_nodes:
      for v in sj.member_nodes:
        if self._neighborhood[u, v] > 0:
          return True
    return False

  def aggregate_to_next_level(
    self,
    prev_level: dict[int, Structure],
    num_functions: int,
  ) -> dict[int, Structure]:
    """Return the next level, or no level if no structure gains members."""
    if not prev_level:
      return {}

    new_level_num = max(s.level for s in prev_level.values()) + 1
    structures: dict[int, Structure] = {}
    expanded = False

    for root, s_prev in prev_level.items():
      if not s_prev.adjacent_structures:
        continue

      merged_members: set[int] = set(s_prev.member_nodes)
      for adj_root in s_prev.adjacent_structures:
        if adj_root in prev_level:
          merged_members.update(prev_level[adj_root].member_nodes)
      expanded |= merged_members != s_prev.member_nodes

      structures[root] = Structure(
        level=new_level_num,
        root_node=root,
        member_nodes=merged_members,
        adjacent_structures=set(),
        num_functions=num_functions,
      )

    if not expanded:
      return {}
    self.build_adjacency(structures)
    return structures


def compute_structure_price(
  structure: Structure,
  node_prices: FloatArray,
  node_tokens: FloatArray,
  eta: float,
  epsilon: float = 1e-6,
  *,
  token_sum: np.ndarray | None = None,
) -> FloatArray:
  """Compute structure-level execution price (Eq.27).

  p̄ = (1/|S|) · Σ_{k∈S} p_k^f
  congestion = Ω^f / (Ω^f + T^f + ε)
  return p̄ + η · congestion, clipped to [0, ∞).
  """
  members = sorted(structure.member_nodes)
  if not members:
    return np.zeros(structure.num_functions, dtype=float)

  avg_price = node_prices[members, :].mean(axis=0)
  omega = structure.residual_demand
  if token_sum is None:
    token_sum = node_tokens[members, :].sum(axis=0)
  congestion = omega / (omega + token_sum + epsilon)
  return np.maximum(avg_price + eta * congestion, 0.0)


def generate_structure_bid(
  structure_price: float,
  node_price: float,
  epsilon: float = 1e-4,
) -> float:
  """Generate bid from structure to a specific seller node.

  Eq.28 + Eq.22: bid = max(p_S + ε, p_k).
  """
  return max(structure_price + epsilon, node_price)
