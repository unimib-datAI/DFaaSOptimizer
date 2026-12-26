"""Section IV.B prices use the current free-token counts on either device."""

import os

import numpy as np
import pytest
from hierarchical_original.engine import HierarchicalAuctionEngine, _ManuscriptAuction
from hierarchical_original.market import CapacityTokenManager
from hierarchical_original.structures import Structure

from models import numeric_gpu
from utils.compute_backend import compute_session


def market(count=500):
  # Each of 500 overlapping structures omits a different node. The totals
  # must match the order of the structures, even for non-contiguous root IDs.
  n, nf = count + 1, 5
  engine = HierarchicalAuctionEngine(np.zeros((n, n)), nf, np.ones(nf))
  auction = _ManuscriptAuction(engine, time_limit=None, eta=0.3)
  structures = {}
  nodes = set(range(n))
  for root in reversed(range(1, n)):
    s = Structure(1, root, nodes - {root - 1}, set(), nf)
    s.residual_demand[:] = np.arange(1, nf + 1)
    structures[root] = s
  tokens = CapacityTokenManager(np.arange(n * nf).reshape(n, nf) % 7, np.ones(nf))
  prices = np.zeros((n, nf))
  return auction, structures, tokens, prices


def test_cuda_totals_drive_prices_and_are_refreshed_each_round(monkeypatch):
  auction, structures, tokens, prices = market()
  calls = []

  def aggregate(values, members, offsets):
    assert values.dtype == np.int64
    assert len(members) == 250_000 and len(offsets) == 501
    calls.append(values[0, 0])
    # Deliberately different from the host reduction. Recomputing a CPU
    # sum after the kernel would mask a disconnected GPU result.
    return np.full((500, 5), 10 + values[0, 0], dtype=np.int64)

  monkeypatch.setattr(numeric_gpu, "aggregate_groups_cuda", aggregate)
  first = next(iter(structures.values()))
  with compute_session({"compute_device": "cuda"}):
    for amount in (7, 3):
      tokens.tokens[0, 0] = amount
      auction._prices(2, structures, tokens, prices)
      omega = first.residual_demand
      expected = 0.3 * (omega / (omega + 10 + amount + auction.epsilon))
      np.testing.assert_array_equal(first.structure_price, expected)
  assert calls == [7, 3]

  # The same structures may be reused without a CUDA session.
  tokens.tokens[:] = 0
  auction._prices(2, structures, tokens, prices)
  np.testing.assert_array_equal(first.structure_price, 0.3 * (omega / (omega + auction.epsilon)))


def test_small_groups_use_host_tokens_even_with_cuda_selected(monkeypatch):
  auction, structures, tokens, prices = market(count=3)

  def forbidden(*args):
    pytest.fail("Small groups reached the CUDA kernel")

  monkeypatch.setattr(numeric_gpu, "aggregate_groups_cuda", forbidden)
  with compute_session({"compute_device": "cuda"}) as coverage:
    auction._prices(2, structures, tokens, prices)
  assert any(r["backend"] == "cpu" and "indicative_tokens" in r["reason"] for r in coverage)
  for s in structures.values():
    total = tokens.tokens[sorted(s.member_nodes)].sum(axis=0)
    expected = 0.3 * (s.residual_demand / (s.residual_demand + total + auction.epsilon))
    np.testing.assert_array_equal(s.structure_price, expected)


@pytest.mark.skipif(
  os.getenv("DFAAS_TEST_CUDA") != "1" and os.getenv("NUMBA_ENABLE_CUDASIM") != "1",
  reason="Requires an NVIDIA GPU or Numba CUDA simulator",
)
def test_integer_kernel_matches_cpu_prices():
  auction, structures, tokens, prices = market()
  tokens.tokens[0, 0] = 2**53 + 1
  auction._prices(2, structures, tokens, prices)
  expected = np.stack([s.structure_price for s in structures.values()])
  with compute_session({"compute_device": "cuda"}) as coverage:
    auction._prices(2, structures, tokens, prices)
  assert any(r["operation"] == "aggregate_groups" and r["backend"] == "cuda" for r in coverage)
  np.testing.assert_array_equal([s.structure_price for s in structures.values()], expected)
  for s in structures.values():
    assert s.indicative_tokens.dtype == np.int64
    np.testing.assert_array_equal(
      s.indicative_tokens, tokens.tokens[sorted(s.member_nodes)].sum(axis=0)
    )
