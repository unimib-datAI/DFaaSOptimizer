from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("per_node", [False, True], ids=["node-function", "node"])
def test_routing_spaces_compare_across_different_node_degrees(per_node):
  pytest.importorskip("RL4CC")
  from ray.rllib.utils.spaces.simplex import Simplex
  from rlagents.ma_environment import FaaSMARLEnvironment, FaaSMARLEnvironment2

  neighbors = {1: [2], 2: [1, 3], 3: [2]}
  if per_node:
    env = SimpleNamespace(agents=["1", "2", "3"], functions=[1],
                          agent_neighbors={str(n): v for n, v in neighbors.items()})
    FaaSMARLEnvironment2.define_action_spaces(env)
    key = "xyz_1"
  else:
    agents = ["1_1", "2_1", "3_1"]
    env = SimpleNamespace(agents=agents, agent_neighbors=neighbors,
                          max_n_replicas=dict.fromkeys(agents, 2))
    FaaSMARLEnvironment.define_action_spaces(env)
    key = "xyz"
  first, middle, last = (env._action_space[agent] for agent in env.agents)
  assert first != middle
  assert middle != first
  assert first == last
  different_concentration = Simplex(first[key].shape, concentration=np.full(first[key].shape, 2.0))
  assert first[key] != different_concentration


@pytest.mark.parametrize("multi_agent", [False, True], ids=["single-agent", "per-node"])
def test_cpu_observation_with_zero_replicas(multi_agent):
  pytest.importorskip("RL4CC")
  from rlagents.ma_environment import FaaSMARLEnvironment2
  from rlagents.sa_environment import FaaSRLEnvironment

  # The first two functions get no replicas, the third gets both.
  loads = [0, 4, 4]
  agent = "1" if multi_agent else 1
  env = SimpleNamespace(
    Nn=1, Nf=3, nodes=[1], agents=[agent], functions=[1, 2, 3],
    agent_neighbors={agent: []},
    instance_data={
      "demand": {(1, f): 0.25 for f in (1, 2, 3)},
      "max_utilization": dict.fromkeys((1, 2, 3), 0.8),
      "memory_capacity": {1: 2}, "memory_requirement": dict.fromkeys((1, 2, 3), 1),
    },
    info={agent: {"input_rate": loads}} if multi_agent else {"input_rate": np.array([loads])},
  )
  action = {f"xyz_{f}": np.array([1.0, 0.0]) for f in env.functions}
  action["r"] = np.array([0.0, 0.0, 1.0])
  with np.errstate(divide="raise", invalid="raise"):
    if multi_agent:
      FaaSMARLEnvironment2.simulate_action(env, {agent: action})
      usage = env.info[agent]["cpu_utilization"]
    else:
      FaaSRLEnvironment.simulate_action(env, {agent: action})
      usage = env.info["cpu_utilization"][0]

  assert np.isfinite(usage).all()
  assert usage[0] == 0
  assert usage[1] > env.instance_data["max_utilization"][2]
  assert usage[2] == pytest.approx(0.5)
