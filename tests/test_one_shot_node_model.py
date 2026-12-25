"""The one-shot auction with nodes that answer for themselves (one_shot_node_model)."""
import json
import os
import random
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments" / "harmonization"), str(ROOT)]

import decentralized_auction  # noqa: E402
import run_faasmacro  # noqa: E402
import run_faasmadea  # noqa: E402
from capture_baseline import config_for  # noqa: E402
from one_shot_node_model import runner  # noqa: E402
from one_shot_node_model.instance import write_instance  # noqa: E402
from one_shot_node_model.rules import NodeModelRules  # noqa: E402
from remote_experiments.instances import load_materialized_instance  # noqa: E402
from utils import run_frame  # noqa: E402

DATA = ROOT / "tests" / "data" / "harmonization"
INSTANCES = sorted(p for p in DATA.iterdir() if (p / "metadata.json").exists())


class LegacyNodes:
  """Nodes that answer with the linear formulas of ``MADEA-one-shot-detailed``."""

  def __init__(self, ctx, data):
    self.data, self.values = data, data[None]
    plan = run_faasmacro.solve_subproblem(
      data, ctx.agents, decentralized_auction.LSP_detailed(), ctx.solver_name, ctx.general_options, 0)
    self.kept, self.replicas = plan[1], plan[5]
    self.names = [f"f{f}" for f in range(ctx.Nf)]

  def _size(self, n, f):
    """Requests that one replica serves, and its memory."""
    values = self.values
    return (values["max_utilization"][f + 1] / values["demand"][(n + 1, f + 1)],
            values["memory_requirement"][f + 1])

  def _enough(self, n, state):
    needed = [(state[name]["kept"] + state[name]["bought"]) / self._size(n, f)[0]
              for f, name in enumerate(self.names)]
    return [int(np.ceil(value - 1e-9)) for value in needed]

  def _answer(self, n, state, replicas):
    def with_replicas(counts):
      return {name: {**state[name], "concurrency": count, "quota": count}
              for name, count in zip(self.names, counts)}
    spare = {
      name: max(0.0, replicas[f] * self._size(n, f)[0] - state[name]["kept"] - state[name]["bought"])
      for f, name in enumerate(self.names)
    }
    used = sum(replicas[f] * self._size(n, f)[1] for f in range(len(self.names)))
    return {"state": with_replicas(replicas), "spare": spare,
            "free_bytes": (self.values["memory_capacity"][n + 1] - used) * 1e6,
            "end": with_replicas(self._enough(n, state))}

  def __call__(self, n, terms, step, state):
    if "plan" in step:
      state = {name: dict(kept=self.kept[n, f], bought=0, sold=0) for f, name in enumerate(self.names)}
      return self._answer(n, state, self.replicas[n])
    state = {name: dict(function) for name, function in state.items()}
    replicas = [state[name]["concurrency"] for name in self.names]
    if "accept" in step:
      left = {name: int(spare) for name, spare in self._answer(n, state, replicas)["spare"].items()}
      accepted = []
      for name, wanted in step["accept"]["bids"]:
        accepted.append(min(left[name], wanted))
        left[name] -= accepted[-1]
        state[name]["bought"] += accepted[-1]
      return {"accepted": accepted, "state": state}
    if "settle" in step:
      for name, sold in step["settle"]["sold"].items():
        state[name]["sold"] = sold
      return self._answer(n, state, self._enough(n, state))
    asked = [(n, f) for f, name in enumerate(self.names)
             for _ in range(step["grow"]["requests"][name])]
    used = sum(replicas[f] * self._size(n, f)[1] for f in range(len(self.names)))
    r, rho = np.zeros((n + 1, len(self.names))), np.zeros(n + 1)
    r[n] = replicas
    rho[n] = self.values["memory_capacity"][n + 1] - used
    more, _ = run_faasmadea.start_additional_replicas.__wrapped__(  # already inside a phase
      pd.DataFrame(asked, columns=["j", "f"]), r, self.data, rho)
    return self._answer(n, state, [int(a + b) for a, b in zip(replicas, more[n])])


def run_with(nodes, config):
  """The auction with these nodes: ``nodes(ctx, data)`` gives the call for one step."""
  def solve_step(ctx, t, data):
    rules = NodeModelRules([f"f{f}" for f in range(ctx.Nf)], nodes(ctx, data))
    return decentralized_auction._solve_step(ctx, t, data, rules=rules.table(), refinement=None)
  return Path(run_frame.run(
    config, 0, log_on_file=True, disable_plotting=True, method="MADEA-one-shot-detailed",
    outputs=run_frame.LSP_OUTPUTS, solve_step=solve_step))


def run_detailed(config):
  return Path(decentralized_auction.run(config, 0, True, True, detailed_init=True))


def decisions(folder):
  """Every decision a run saves: objective, flows, replicas, and how each step ended."""
  tables = {p.name: pd.read_csv(p) for p in sorted(folder.glob("*.csv")) if p.name != "runtime.csv"}
  ending = tables.pop("termination_condition.csv").iloc[:, -1]
  return tables, [text.split("; total runtime")[0] for text in ending]


def assert_same_decisions(folder, expected):
  (tables, endings), (expected_tables, expected_endings) = decisions(folder), decisions(expected)
  assert endings == expected_endings
  assert tables.keys() == expected_tables.keys() and len(tables) > 5
  for name, table in tables.items():
    pd.testing.assert_frame_equal(table, expected_tables[name], check_dtype=False, obj=name,
                                  check_exact=False, atol=1e-6)


@pytest.mark.parametrize("instance", INSTANCES, ids=lambda p: p.name[:12])
def test_the_auction_is_the_same_with_the_old_formula(instance, tmp_path):
  expected = run_detailed(config_for(instance, tmp_path / "a"))
  assert_same_decisions(run_with(LegacyNodes, config_for(instance, tmp_path / "b")), expected)


@pytest.mark.parametrize("options", [
  {"eta": [0.5, 0.3, 0.15], "zeta": 0.1, "latency_weight": 0.1, "fairness_weight": 0.1},
  {"unit_bids": True, "eta": 0.2, "zeta": 0.3},
], ids=["prices", "unit-bids"])
def test_prices_and_schedules_are_the_same(options, tmp_path):
  def config(folder):
    config = config_for(INSTANCES[0], tmp_path / folder, steps=1)
    config["solver_options"]["auction"].update(options)
    return config
  expected = run_detailed(config("a"))
  assert_same_decisions(run_with(LegacyNodes, config("b")), expected)


def test_a_node_that_opened_places_is_asked_again():
  """The auction reuses an optimal answer while flows do not change, but the node did."""
  asked = []

  def call(n, terms, step, state):
    asked.append(next(iter(step)))
    functions = {"f0": {"concurrency": 1, "quota": 0.2, "kept": 1, "bought": 0, "sold": 0}}
    return {"state": functions, "end": functions, "spare": {"f0": 0}, "free_bytes": 0}

  per_node = {name: {(1, 1): 1} for name in ("incoming_load", "alpha", "gamma", "delta", "demand")}
  data = {None: {"Nn": {None: 1}, "Nf": {None: 1}, "neighborhood": {}, **per_node}}
  rules, y, omega = NodeModelRules(["f0"], call), np.zeros((1, 1, 1)), np.zeros((1, 1))
  rules.solve_subproblem(data, [0])
  welfare = run_faasmacro.cache_fixed_welfare(lambda y, omega: rules.compute_social_welfare(
    None, data, [0], "", {}, y, omega, 0, np.ones((1, 1))))
  welfare(y, omega)
  rules.start_additional_replicas(pd.DataFrame({"i": [0], "j": [0], "f": [0]}), None, data, None)
  welfare(y, omega)
  assert asked == ["plan", "grow", "settle"]


# -- the real nodes

EXAMPLE = ROOT / "one_shot_node_model" / "example"
SIMULATOR = os.environ.get("NANOFAAS_SIM")
needs_simulator = pytest.mark.skipif(
  not SIMULATOR, reason="NANOFAAS_SIM: path of nanofaas-sim, from nanofaas-simulator-rust")


def example_nodes():
  return json.loads((EXAMPLE / "three_nodes" / "nodes.json").read_text())


def run_nodes(nodes, tmp_path, command=SIMULATOR, runner=runner.run):
  """Runs an instance with these nodes; the folder and, for the new method, the report."""
  folder = Path(tmp_path) / f"run-{len(list(Path(tmp_path).glob('*')))}"
  config = json.loads((EXAMPLE / "config.json").read_text())
  steps = len(next(iter(nodes["nodes"][0]["load"].values())))
  config.update(base_solution_folder=str(folder / "out"), max_steps=steps, max_run_time=steps, verbose=0)
  config["limits"]["path"] = str(write_instance(folder / "instance", nodes))
  config["solver_options"]["node_model"]["command"] = command
  out = Path(runner(config, 0, log_on_file=True, disable_plotting=True))
  report = out / "node_model.json"
  return out, json.loads(report.read_text()) if report.exists() else None


def random_nodes(seed):
  """Three or four nodes in a line, three functions, from idle to overloaded."""
  pick = random.Random(seed)
  nodes = example_nodes()
  nodes["settings"].update(flow_step=0.5, max_concurrency=3)
  nodes["check"]["duration_s"] = 60
  template = nodes["functions"]["memory"]
  nodes["functions"] = {f"f{f}": {
    **template, "cost_s": [pick.uniform(0.02, 0.35)], "shared_core_slowdown": pick.uniform(1.0, 2.5),
    "beta": pick.uniform(0.2, 1.1), "gamma": pick.uniform(0.0, 0.3),
  } for f in range(3)}
  count = pick.choice([3, 4])
  nodes["nodes"] = [{
    **nodes["nodes"][0], "cpus": cpus, "physical_cores": max(1, cpus // 2), "speed": pick.uniform(0.8, 1.3),
    "ram_bytes": pick.choice([200, 400, 4000]) * 1_000_000,
    "neighbours": [m for m in (n - 1, n + 1) if 0 <= m < count],
    "load": {f"f{f}": [int(pick.uniform(0, 1.2) * cpus / 0.5)] for f in range(3)},
  } for n, cpus in enumerate(pick.choices([1, 2, 4], k=count))]
  return nodes


def quota_total(functions):
  return sum(function["quota"] for function in functions.values())


def test_the_instance_is_readable_by_every_method(tmp_path):
  nodes = example_nodes()
  data, traces, _, graph = load_materialized_instance(EXAMPLE / "three_nodes")
  assert data[None]["Nn"][None] == graph.number_of_nodes() == 3
  assert data[None]["demand"][(3, 1)] == pytest.approx(0.095 / 1.2 * 0.1)
  assert data[None]["memory_requirement"][2] == 37  # 2.76 + 25.66 + 8.39 MB
  assert data[None]["memory_capacity"][1] == 3435   # the 80% of 4 GiB
  assert list(traces[1][2]) == nodes["nodes"][2]["load"]["memory"]
  out, _ = run_nodes(nodes, tmp_path, runner=decentralized_auction.run)
  assert len(pd.read_csv(out / "obj.csv")) == 2
  saved = {p.name: p.read_text() for p in (EXAMPLE / "three_nodes").iterdir()}
  write_instance(tmp_path / "again", nodes)
  for name in ("base_instance_data.json", "graph.json", "input_requests_traces.json", "load_limits.json"):
    assert (tmp_path / "again" / name).read_text() == saved[name], name


def test_missing_or_changed_nodes_are_an_error(tmp_path):
  config = json.loads((EXAMPLE / "config.json").read_text())
  config["base_solution_folder"] = str(tmp_path / "out")
  config["limits"]["path"] = str(INSTANCES[0])
  with pytest.raises(ValueError, match="nodes.json"):
    runner.run(config, 0)
  config["limits"]["path"] = str(write_instance(tmp_path / "instance", example_nodes()))
  with (tmp_path / "instance" / "nodes.json").open("a") as stream:
    stream.write(" ")
  with pytest.raises(ValueError, match="one_shot_node_model.instance"):
    runner.run(config, 0)
  assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("change, message", [
  (lambda nodes: nodes["nodes"][0].update(neighbours=[3]), "node 0: neighbours .* from 0 to 2"),
  (lambda nodes: nodes["nodes"][1].update(neighbours=[1]), "node 1: neighbours .* other nodes"),
  (lambda nodes: nodes.update(setting={"cpu_share": 0.3}), "unknown name: setting"),
  (lambda nodes: nodes["nodes"][2]["load"]["matrix"].pop(), "node 2: load"),
  (lambda nodes: nodes["nodes"][2]["load"].pop("matrix"), "node 2: load"),
  (lambda nodes: nodes["nodes"][2]["load"].update(other=[1, 1]), "node 2: load"),
], ids=["missing-node", "itself", "unknown-name", "short-load", "no-load", "unknown-function"])
def test_mistakes_in_the_nodes_are_an_error(change, message, tmp_path):
  nodes = example_nodes()
  change(nodes)
  with pytest.raises(ValueError, match=message):
    write_instance(tmp_path / "instance", nodes)
  assert not (tmp_path / "instance" / "metadata.json").exists()


def test_the_value_of_a_plan():
  """A node with 1 request of 10 lost, and one that sends 80 of 90 to it and the rest to the cloud."""
  nodes = {"functions": {"f0": {"alpha": 1.0, "beta": 0.5, "gamma": 0.1, "lost": 1.0}}}
  terms = [{"f0": {"load": 10}}, {"f0": {"load": 90}}]
  y = np.zeros((2, 2, 1))
  y[1, 0, 0] = 80
  solution = {"x": np.array([[10.0], [0.0]]), "y": y, "z": np.array([[0.0], [10.0]])}
  # the second node has an open container without requests
  checked = [{"f0": {"ram_bytes": 1, "simulated": {"rejected": 0.1}}}, {"f0": {"ram_bytes": 1}}]
  first, second = 10 * (0.9 - 0.1), 80 * (0.5 * 0.9 - 0.1) - 0.1 * 10
  pairs, per_request = runner.value(nodes, terms, solution, checked, "simulated")
  assert pairs == pytest.approx((first / 10 + second / 90) / 2)
  assert per_request == pytest.approx((first + second) / 100)


def test_simulator_errors_name_the_problem(tmp_path):
  with pytest.raises(RuntimeError, match="solver_options.node_model.command"):
    run_nodes(example_nodes(), tmp_path, command=str(tmp_path / "missing"))
  refuses = tmp_path / "refuses"
  refuses.write_text("#!/bin/sh\necho 'nanofaas-sim: not today' >&2\nexit 2\n")
  refuses.chmod(0o755)
  with pytest.raises(RuntimeError, match="node 0, step plan: nanofaas-sim: not today"):
    run_nodes(example_nodes(), tmp_path, command=str(refuses))
  refuses.write_text("#!/bin/sh\nexit 3\n")
  with pytest.raises(RuntimeError, match="node 0, step plan: exit status 3"):
    run_nodes(example_nodes(), tmp_path, command=str(refuses))
  refuses.write_text("#!/bin/sh\necho hello\n")
  with pytest.raises(RuntimeError, match="node 0, step plan: .*hello"):
    run_nodes(example_nodes(), tmp_path, command=str(refuses))


@needs_simulator
@pytest.mark.parametrize("seed", range(6))
def test_the_plan_is_sound(seed, tmp_path, monkeypatch):
  nodes, firsts = random_nodes(seed), {}
  ask = runner.node_plan

  def spy(command, nodes):
    call = ask(command, nodes)
    def remember(n, terms, step, state):
      answer = call(n, terms, step, state)
      if "plan" in step:
        firsts[n] = answer["state"]
      return answer
    return remember

  monkeypatch.setattr(runner, "node_plan", spy)
  _, (step,) = run_nodes(nodes, tmp_path)
  names = list(nodes["functions"])
  bought = {(n, name): 0.0 for n in range(len(nodes["nodes"])) for name in names}
  for n, functions in enumerate(step["nodes"]):
    machine = nodes["nodes"][n]
    for name, function in functions.items():
      # every request goes somewhere, and only to neighbours
      load = machine["load"][name][0] * 0.5
      assert function["kept"] + sum(function["sold"].values()) + function["cloud"] == pytest.approx(load)
      assert {int(m) for m in function["sold"]} <= set(machine["neighbours"])
      assert not (function["bought"] and function["sold"])
      for m, rate in function["sold"].items():
        bought[int(m), name] += rate
      # what was decided first can only grow
      first = firsts[n][name]
      assert function["quota"] >= first["quota"] and function["concurrency"] >= first["concurrency"]
      assert function["kept"] >= first["kept"] * 0.5
      # quotas are blocks of 0.2 CPU and every function is within its limits for the model
      assert function["quota"] * 5 == pytest.approx(round(function["quota"] * 5))
      if "predicted" in function:
        limits = nodes["functions"][name]
        assert function["predicted"]["response_p95_s"] <= limits["p95_max_s"] + 1e-9
        assert function["predicted"]["queued"] <= limits["queued_max"] + 1e-9
    assert quota_total(functions) <= 0.8 * machine["cpus"] + 1e-9
    opened = [function for function in functions.values() if function["concurrency"] > 0]
    assert sum(function["ram_bytes"] for function in opened) <= 0.8 * machine["ram_bytes"]
  for (n, name), rate in bought.items():
    assert step["nodes"][n][name]["bought"] == pytest.approx(rate)


@needs_simulator
def test_a_node_without_neighbours_plans_alone(tmp_path):
  nodes = example_nodes()
  for machine in nodes["nodes"]:
    machine["neighbours"] = []
  alone = deepcopy(nodes)
  alone["nodes"] = nodes["nodes"][:1]
  _, together = run_nodes(nodes, tmp_path)
  _, single = run_nodes(alone, tmp_path)
  for step, expected in zip(together, single):
    assert step["nodes"][0] == expected["nodes"][0]
    assert step["traffic"]["neighbours"] == 0.0


@needs_simulator
def test_neighbours_that_are_not_worth_it_get_nothing(tmp_path):
  nodes = example_nodes()
  for function in nodes["functions"].values():
    function["beta"] = -0.2  # the cloud costs 0.1
  _, steps = run_nodes(nodes, tmp_path)
  for machine in nodes["nodes"]:
    machine["neighbours"] = []
  _, alone = run_nodes(nodes, tmp_path)
  assert steps[0]["traffic"]["cloud"] > 0
  assert [step["nodes"] for step in steps] == [step["nodes"] for step in alone]


@needs_simulator
def test_no_load_gives_no_plan_and_no_nan(tmp_path):
  nodes = example_nodes()
  for machine in nodes["nodes"]:
    machine["load"] = {name: [0] for name in nodes["functions"]}
  out, (step,) = run_nodes(nodes, tmp_path)
  assert step["value"] == step["value_per_request"] == {"predicted": 0.0, "simulated": 0.0}
  assert step["traffic"] == {}
  assert all(quota_total(functions) == 0 for functions in step["nodes"])
  assert "NaN" not in (out / "node_model.json").read_text()


@needs_simulator
def test_the_example_uses_neighbours_and_cloud(tmp_path):
  nodes = example_nodes()
  out, steps = run_nodes(nodes, tmp_path)
  first = steps[0]["nodes"][0]
  assert first["matrix"]["kept"] == 14.0 and first["matrix"]["quota"] == 2.0
  assert first["memory"]["kept"] > 0 and first["memory"]["sold"] and first["memory"]["cloud"] > 0
  assert list(pd.read_csv(out / "obj.csv").columns) == ["One-shot-node-model"]
  assert json.loads((out / "nodes.json").read_text()) == nodes
  for machine in nodes["nodes"]:
    machine["neighbours"] = []
  _, alone = run_nodes(nodes, tmp_path)
  for step, without in zip(steps, alone):
    assert step["value"]["simulated"] > without["value"]["simulated"]
  # the same input gives the same output
  _, again = run_nodes(example_nodes(), tmp_path)
  assert again == steps
