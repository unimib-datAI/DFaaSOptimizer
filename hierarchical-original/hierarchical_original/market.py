"""Node-owned capacity, bid records and replay of the surviving grants."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TokenRequest:
  level: int
  buyer_structure: int
  buyer_node: int
  seller_node: int
  function: int
  tokens: int
  bid_value: float
  quantity: float

  def __post_init__(self) -> None:
    if self.tokens <= 0:
      raise ValueError("tokens must be positive")
    if self.quantity <= 0:
      raise ValueError("quantity must be positive")


@dataclass(frozen=True)
class AcceptedAllocation:
  level: int
  buyer_structure: int
  buyer_node: int
  seller_node: int
  function: int
  tokens: int
  quantity: float
  bid_value: float


@dataclass
class LevelResult:
  """Output of a single run through higher levels."""

  y: FloatArray
  omega: FloatArray
  accepted_allocations: list[AcceptedAllocation] = field(default_factory=list)


class CapacityTokenManager:
  """Track free tokens at each seller. Reassignment changes the buyer."""

  def __init__(self, capacity: FloatArray, quantum: FloatArray) -> None:
    if (quantum <= 0).any():
      raise ValueError("service_quantum must be positive")
    self.tokens = np.floor(np.maximum(0.0, capacity) / quantum).astype(int)

  def available_tokens(self, node: int, function: int) -> int:
    return int(self.tokens[node, function])

  def close(self, node: int, function: int) -> None:
    self.tokens[node, function] = 0

  def commit(self, grants: list[AcceptedAllocation]) -> None:
    for grant in grants:
      j, f = grant.seller_node, grant.function
      self.tokens[j, f] = max(0, self.tokens[j, f] - grant.tokens)


def apply_allocations(
  y: FloatArray,
  omega: FloatArray,
  allocations: Sequence[AcceptedAllocation],
) -> tuple[FloatArray, FloatArray]:
  """Apply accepted allocations to y and residual demand.

  Parameters
  ----------
  y : np.ndarray, shape (Nn, Nn, Nf)
    Current horizontal offloading matrix.
  omega : np.ndarray, shape (Nn, Nf)
    Current residual demand per node and function.
  allocations : list[AcceptedAllocation]
    Accepted allocations to apply.

  Returns
  -------
  tuple[np.ndarray, np.ndarray]
    (new_y, new_omega) — copies; inputs are never mutated.
  """
  new_y = y.copy()
  new_omega = omega.copy()

  for a in allocations:
    quantity = min(a.quantity, new_omega[a.buyer_node, a.function])
    if quantity <= 0:
      continue
    new_y[a.buyer_node, a.seller_node, a.function] += quantity
    new_omega[a.buyer_node, a.function] = max(0.0, new_omega[a.buyer_node, a.function] - quantity)

  return new_y, new_omega
