"""Section IV.B of the original manuscript, including the contested seller example."""

import numpy as np
import pytest
from hierarchical_original.engine import (
  HierarchicalAuctionEngine,
  IterativeHierarchicalAuctionEngine,
  run_hierarchy,
)

from local_optimizers.linear import Linear


def auction(
  edges,
  demand,
  capacity,
  *,
  engine_type=IterativeHierarchicalAuctionEngine,
  depth=2,
  eta=0.0,
  prices=None,
  memory=None,
  optimizer=None,
  y=None,
  budget=None,
  quantum=1.0,
):
  omega = np.asarray(demand, dtype=float)
  n, nf = omega.shape
  graph = np.zeros((n, n))
  for i, j in edges:
    graph[i, j] = graph[j, i] = 1
  engine = engine_type(
    graph,
    nf,
    np.full(nf, quantum),
    max_depth=depth,
    auction_options={"epsilon": 0.001, "eta": eta},
    local_optimizer=optimizer,
  )
  initial = np.zeros((n, n, nf)) if y is None else y.copy()
  result = run_hierarchy(
    engine,
    {},
    x=np.zeros_like(omega),
    replicas=np.zeros_like(omega),
    free_memory=np.zeros(n) if memory is None else memory,
    time_limit=budget,
    y=initial.copy(),
    omega=omega.copy(),
    residual_capacity=np.array(capacity, dtype=float),
    node_prices=np.zeros_like(omega) if prices is None else np.array(prices, float),
    latency=np.zeros_like(graph),
    fairness=np.zeros_like(omega),
  )
  added = result.y - initial
  np.testing.assert_allclose(added.sum(axis=1) + result.omega, omega)
  assert (added >= 0).all() and (result.omega >= 0).all()
  assert not added[graph == 0].any()
  assert not ((result.y.sum(axis=0) > 0) & (result.y.sum(axis=1) > 0)).any()
  replay = np.zeros_like(added)
  for a in result.accepted_allocations:
    replay[a.buyer_node, a.seller_node, a.function] += a.quantity
  np.testing.assert_allclose(replay, added)
  return result


@pytest.mark.parametrize("engine", [HierarchicalAuctionEngine, IterativeHierarchicalAuctionEngine])
@pytest.mark.parametrize("flexible, captive", [(0, 1), (1, 0)])
def test_fewer_alternatives_win_equal_bids_independently_of_numbering(engine, flexible, captive):
  demand = np.ones((4, 1))
  demand[flexible], demand[2:] = 2, 0
  result = auction(
    [(flexible, 2), (flexible, 3), (captive, 2)], demand, [[0], [0], [1], [2]], engine_type=engine
  )
  assert result.y[captive, 2, 0] == 1
  assert result.y[flexible, 3, 0] == 2


def test_one_hop_structures_trade_even_if_the_graph_cannot_expand():
  args = ([(0, 1)], [[2], [0]], [[0], [1]])
  assert not auction(*args, depth=1).y.any()
  assert not auction(*args, budget=0).y.any()
  result = auction(*args, eta=[0.0, 0.3])
  assert result.accepted_allocations[0].level == 2
  assert result.accepted_allocations[0].bid_value == pytest.approx(0.3 * 2 / 3.001 + 0.001)


def test_only_a_strict_price_increase_can_displace_a_previous_grant():
  # The first auction has equal bids. With no spare tokens the next price rises.
  args = ([(0, 2), (1, 2)], [[2], [1], [0]], [[0], [0], [2]])
  tied = auction(*args, eta=0)
  first = auction(*args, eta=1, engine_type=HierarchicalAuctionEngine)
  revised = auction(*args, eta=1)
  assert tied.y[0, 2, 0] == first.y[0, 2, 0] == 2
  np.testing.assert_array_equal(revised.y[:, 2, 0], [1, 1, 0])
  np.testing.assert_array_equal(revised.omega[:, 0], [1, 0, 0])
  assert sum(a.tokens for a in revised.accepted_allocations) == 2


def test_aggregation_can_unlock_an_unprofitable_offer_but_never_a_two_hop_flow():
  # Only the broader structure includes node 3's high price in node 0's bid.
  args = ([(0, 1), (1, 2), (2, 3)], [[2], [0], [0], [0]], [[0], [1], [1], [0]])
  prices = [[0], [1], [0], [8]]
  assert not auction(*args, prices=prices).y.any()
  result = auction(*args, prices=prices, depth=3)
  assert result.y[0, 1, 0] == 1
  assert result.accepted_allocations[0].level == 3


def test_expansion_respects_one_shared_memory_budget_and_copies_inputs():
  optimizer = Linear()
  optimizer.data = {
    None: {
      "Nn": {None: 2},
      "Nf": {None: 2},
      "memory_requirement": {1: 4, 2: 4},
      "demand": {(i, f): 0.5 for i in [1, 2] for f in [1, 2]},
      "max_utilization": {1: 1.0, 2: 1.0},
    }
  }
  memory = np.array([0.0, 4.0])
  result = auction([(0, 1)], [[3, 3], [0, 0]], np.zeros((2, 2)), optimizer=optimizer, memory=memory)
  assert result.y.sum() == 2
  assert np.count_nonzero(result.y) == 1
  np.testing.assert_array_equal(memory, [0.0, 4.0])


def test_roles_and_base_traffic_are_protected_and_tokens_are_indivisible():
  y = np.zeros((4, 4, 1))
  y[0, 1, 0] = 1
  result = auction(
    [(0, 1), (1, 2), (2, 3), (3, 0)],
    [[0], [2], [0], [3]],
    [[5], [0], [3.9], [0]],
    y=y,
    quantum=2,
    depth=4,
  )
  assert result.y[3, 2, 0] == 2 and result.y.sum() == 3


def test_appendix_graph_is_invariant_to_the_order_of_the_two_buyers():
  # Three six-node arms share node 0. d has only i, whereas a can use i or u.
  edges = []
  for arm in (0, 6, 12):
    edges.extend([(0, arm + 1), (arm + 1, arm + 2), (arm + 2, arm + 3)])
    edges.extend((arm + 3, arm + k) for k in (4, 5, 6))
  for a, d in [(2, 4), (4, 2)]:
    nodes = list(range(19))
    nodes[2], nodes[4] = a, d
    demand, capacity, prices = np.zeros((3, 19, 1))
    demand[[a, d], 0] = [2, 1]
    capacity[[1, 3], 0] = [2, 1]
    prices[[3, 1, 7], 0] = [0.018, 0.022, 0.158]
    case = ([(nodes[i], nodes[j]) for i, j in edges], demand, capacity)
    result = auction(*case, depth=3, prices=prices)
    assert result.y[d, 3, 0] == 1 and result.y[a, 1, 0] == 2


def test_partial_token_can_be_reassigned_in_full():
  result = auction([(0, 2), (1, 2)], [[1], [2], [0]], [[0], [0], [2]], quantum=2, eta=1)
  assert result.y[1, 2, 0] == 2
  assert result.omega[0, 0] == 1


def test_node_can_refuse_a_sale_then_an_alternative_can_serve_it():
  class Refusing(Linear):
    def accept(self, requests, spare, y, first=None):
      return requests.assign(d=requests.d.where(requests.j != 1, 0)), spare

  result = auction([(0, 1), (0, 2)], [[1], [0], [0]], [[0], [1], [1]], optimizer=Refusing())
  assert result.y[0, 2, 0] == 1


def test_policy_can_activate_structure_pricing_without_changing_flat_auction_eta():
  engine = HierarchicalAuctionEngine(1 - np.eye(2), 1, np.ones(1), auction_options={"eta": 0.0})
  zeros = np.zeros((2, 1))
  result = run_hierarchy(
    engine,
    {"hierarchy_eta": 0.3},
    x=zeros,
    replicas=zeros,
    free_memory=np.zeros(2),
    time_limit=None,
    y=np.zeros((2, 2, 1)),
    omega=np.array([[1.0], [0.0]]),
    residual_capacity=np.array([[0.0], [1.0]]),
    node_prices=np.array([[0.0], [0.2]]),
    latency=np.zeros((2, 2)),
    fairness=zeros,
  )
  assert result.y.sum() == 1 and engine._get_eta(2) == 0.0


def test_unprofitable_links_do_not_open_replicas_in_the_next_round():
  class NoSales(Linear):
    def grow(self, requests, r, rho):
      pytest.fail("no buyer can cover this seller's price")

  result = auction(
    [(0, 1)],
    [[2], [0]],
    [[0], [0]],
    prices=[[0], [1]],
    eta=0.3,
    memory=np.ones(2),
    optimizer=NoSales(),
  )
  assert not result.y.any()


def test_seller_may_expand_at_a_deeper_level_after_other_nodes_trade():
  class Expand(Linear):
    def grow(self, requests, r, rho):
      assert requests.j.tolist() == [1]
      r[1, 0] += 1
      return r, rho

    def capacity(self, x, y, r):
      total = r.copy()
      total[5, 0] = 1
      return total, total - y.sum(axis=0), y.sum(axis=0)

  result = auction(
    [(0, 1), (1, 2), (2, 3), (4, 5)],
    [[1], [0], [0], [0], [2], [0]],
    [[0], [0], [0], [0], [0], [1]],
    prices=[[0], [1], [0], [8], [0], [0]],
    depth=3,
    memory=np.array([0, 1, 0, 0, 0, 0]),
    optimizer=Expand(),
  )
  assert result.y[4, 5, 0] == 1
  assert result.y[0, 1, 0] == 1
  assert sorted(a.level for a in result.accepted_allocations) == [2, 3]
