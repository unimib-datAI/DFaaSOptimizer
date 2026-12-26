"""The algorithms with another local optimizer (local_optimizers), and the model of the real node."""
import itertools
import json
import os
import random
import sys
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments" / "harmonization"), str(ROOT)]

import decentralized_auction  # noqa: E402
import decentralized_gcaa  # noqa: E402
import decentralized_diffusion  # noqa: E402
import decentralized_dual  # noqa: E402
import decentralized_greedy_rr  # noqa: E402
import decentralized_powerd  # noqa: E402
import madea2  # noqa: E402
import run_faasmacro  # noqa: E402
import run_faasmadea  # noqa: E402
from capture_baseline import config_for  # noqa: E402
from hierarchical_auction import madea_cycles_runner, madea_level_cycles_runner  # noqa: E402
from hierarchical_auction import runner as hierarchical  # noqa: E402
from hierarchical_auction.iterative_engine import IterativeHierarchicalAuctionEngine  # noqa: E402
from local_optimizers.linear import Linear  # noqa: E402
from local_optimizers.node_model import runner  # noqa: E402
from local_optimizers.node_model.benefit import random_federation  # noqa: E402
from local_optimizers.node_model.instance import write_instance  # noqa: E402
from local_optimizers.node_model.optimizer import NodeModel  # noqa: E402
from models.sp import LSP, LSP_detailed, LSPr  # noqa: E402
from remote_experiments.instances import load_materialized_instance  # noqa: E402
from utils import communication, step_time  # noqa: E402

DATA = ROOT / "tests" / "data" / "harmonization"
INSTANCES = sorted(p for p in DATA.iterdir() if (p / "metadata.json").exists())


class Announced(Linear):
  """In MADEA and diffusion a seller with this optimizer sells only what it announced, like ``LegacyNodes``:
  whole requests, and it opens replicas for the buyers that ask for them, never inside the auction."""

  accept_grows = True

  def accept(self, requests, spare, y, first=None):
    return requests, np.floor(spare)


class Whole(Announced):
  """The dual sells all the capacity it sees, also a part of a request: real nodes announce whole ones."""

  def capacity(self, x, y, r):
    capacity, spare, load = super().capacity(x, y, r)
    return capacity, np.floor(spare), load


# each algorithm with the linear optimizer that starts from LSP_detailed and keeps that local traffic
ALGORITHMS = {
  "one-shot": (decentralized_auction.run, {"detailed_init": True}),
  "greedy-rr": (decentralized_greedy_rr.run, {}),
  "hierarchical-one-shot": (
    partial(hierarchical.run, engine_class=IterativeHierarchicalAuctionEngine), {"detailed_init": True}),
  "gcaa": (decentralized_gcaa.run, {"local_optimizer": Linear(LSP_detailed)}),
  "madea": (run_faasmadea.run, {"local_optimizer": Announced(LSP_detailed)}),
  "madea2": (madea2.run, {"local_optimizer": Announced(LSP_detailed, madea2.start_replicas_by_value)}),
  "diffusion": (decentralized_diffusion.run, {"local_optimizer": Announced(LSP_detailed)}),
  "power-of-d": (decentralized_powerd.run, {"local_optimizer": Announced(LSP_detailed)}),
  "dual": (decentralized_dual.run, {"local_optimizer": Whole(LSP_detailed)}),
  "hierarchical-madea": (madea_level_cycles_runner.run, {"local_optimizer": Announced(LSP_detailed)}),
  "hierarchical-madea-cycles": (madea_cycles_runner.run, {"local_optimizer": Announced(LSP_detailed)}),
  "madea2-one-shot": (madea2.run_one_shot, {"local_optimizer": Linear(LSP_detailed, madea2.start_replicas_by_value)}),
}
SIMULATOR = os.environ.get("NANOFAAS_SIM")
needs_simulator = pytest.mark.skipif(
  not SIMULATOR, reason="NANOFAAS_SIM: path of nanofaas-sim, from nanofaas-simulator-rust")
every_algorithm = pytest.mark.parametrize("algorithm", ALGORITHMS)


class LegacyNodes:
  """Nodes that answer ``NodeModel`` with the linear formulas, as ``Linear`` does in the algorithm."""

  def __init__(self, ctx, data, algorithm):
    self.data, self.values, self.algorithm = data, data[None], algorithm
    plan = run_faasmacro.solve_subproblem(
      data, ctx.agents, LSP_detailed(), ctx.solver_name, ctx.general_options, 0)
    self.kept, self.replicas = plan[1], plan[5]
    self.names = [f"f{f}" for f in range(ctx.Nf)]

  def _size(self, n, f):
    """Requests that one replica serves, and its memory."""
    values = self.values
    return (values["max_utilization"][f + 1] / values["demand"][(n + 1, f + 1)],
            values["memory_requirement"][f + 1])

  def _free(self, n, replicas):
    used = sum(replicas[f] * self._size(n, f)[1] for f in range(len(self.names)))
    return self.values["memory_capacity"][n + 1] - used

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
    if self.algorithm == "dual":
      spare = {name: float(int(value)) for name, value in spare.items()}
    end = self._enough(n, state)
    return {"state": with_replicas(replicas), "spare": spare, "free_bytes": self._free(n, replicas) * 1e6,
            "end": with_replicas(end), "end_free_bytes": self._free(n, end) * 1e6}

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
      # Greedy-RR never gives back the replicas it opened
      return self._answer(n, state, replicas if self.algorithm == "greedy-rr" else self._enough(n, state))
    if "offers" in step["grow"]:
      asked = [(0, n, self.names.index(name), d, v) for name, d, v in step["grow"]["offers"]]
      rule = madea2.start_replicas_by_value
    else:
      asked = [(i, n, f) for f, name in enumerate(self.names)
               for i in range(step["grow"]["requests"][name])]
      rule = run_faasmadea.start_additional_replicas
    r, rho = np.zeros((n + 1, len(self.names))), np.zeros(n + 1)
    r[n] = replicas
    rho[n] = self._free(n, replicas)
    if self.algorithm == "greedy-rr":  # both already inside a phase
      more, _ = decentralized_greedy_rr.allocate_memory.__wrapped__(
        asked, r, rho, np.zeros(r.shape, bool), self.data)
    else:
      columns = ["i", "j", "f", "d", "v"][:len(asked[0])]
      more, _ = rule.__wrapped__(pd.DataFrame(asked, columns=columns), r, self.data, rho)
    return self._answer(n, state, [int(a + b) for a, b in zip(replicas, more[n])])


class OldFormula(NodeModel):
  name = "old-formula"

  def __init__(self, count, algorithm):
    super().__init__([f"f{f}" for f in range(count)], None)
    self.algorithm = algorithm

  def plan(self, ctx, data):
    self.call = LegacyNodes(ctx, data, self.algorithm)
    answer = super().plan(ctx, data)
    # Diffusion asks for places only where a replica fits; these nodes check their memory by themselves.
    memory = dict.fromkeys(data[None]["memory_capacity"], np.inf)
    self.data = {None: {**data[None], "memory_capacity": memory}}
    return answer


def run_old_formula(config, algorithm, count):
  run, _ = ALGORITHMS[algorithm]
  return Path(run(config, 0, True, True, local_optimizer=OldFormula(count, algorithm)))


def run_linear(config, algorithm):
  run, options = ALGORITHMS[algorithm]
  return Path(run(config, 0, True, True, **options))


def decisions(folder):
  """Every decision a run saves: objective, flows, replicas, and how each step ended."""
  tables = {p.name: pd.read_csv(p) for p in sorted(folder.glob("*.csv")) if p.name != "runtime.csv"}
  ending = tables.pop("termination_condition.csv").iloc[:, -1]
  tables["obj.csv"].columns = ["objective"]  # it had the name of the method
  return tables, [text.split("; total runtime")[0] for text in ending]


def assert_same_decisions(folder, expected):
  (tables, endings), (expected_tables, expected_endings) = decisions(folder), decisions(expected)
  assert endings == expected_endings
  assert tables.keys() == expected_tables.keys() and len(tables) > 5
  for name, table in tables.items():
    pd.testing.assert_frame_equal(table, expected_tables[name], check_dtype=False, obj=name,
                                  check_exact=False, atol=1e-6)


def functions_of(instance):
  return json.loads((instance / "base_instance_data.json").read_text())["None"]["Nf"]["None"]


@every_algorithm
@pytest.mark.parametrize("instance", INSTANCES, ids=lambda p: p.name[:12])
def test_the_algorithm_is_the_same_with_the_old_formula(instance, algorithm, tmp_path):
  expected = run_linear(config_for(instance, tmp_path / "a"), algorithm)
  got = run_old_formula(config_for(instance, tmp_path / "b"), algorithm, functions_of(instance))
  assert_same_decisions(got, expected)


@pytest.mark.parametrize("options", [
  {"eta": [0.5, 0.3, 0.15], "zeta": 0.1, "latency_weight": 0.1, "fairness_weight": 0.1},
  {"unit_bids": True, "eta": 0.2, "zeta": 0.3},
], ids=["prices", "unit-bids"])
def test_prices_and_schedules_are_the_same(options, tmp_path):
  def config(folder):
    config = config_for(INSTANCES[0], tmp_path / folder, steps=1)
    config["solver_options"]["auction"].update(options)
    return config
  expected = run_linear(config("a"), "one-shot")
  assert_same_decisions(run_old_formula(config("b"), "one-shot", functions_of(INSTANCES[0])), expected)


@every_algorithm
def test_the_name_of_the_optimizer_ends_the_name_of_the_method(algorithm, tmp_path):
  config = config_for(INSTANCES[0], tmp_path, steps=1)
  folder = run_old_formula(config, algorithm, functions_of(INSTANCES[0]))
  names = {"one-shot": "MADEA-one-shot", "greedy-rr": "Greedy-RR", "gcaa": "FaaS-MAGCAA", "madea": "MADEA",
           "madea2": "MADEA2", "diffusion": "FaaS-MADiG", "power-of-d": "FaaS-MAPoD", "dual": "FaaS-MALD",
           "madea2-one-shot": "MADEA2-one-shot"}
  method = names.get(algorithm, algorithm) + "-old-formula"
  assert list(pd.read_csv(folder / "obj.csv").columns) == [method]
  saved = json.loads((folder / "config.json").read_text())
  assert (saved["algorithm"], saved["local_reference"]) == (method, "old-formula")
  assert Linear(LSP_detailed).name == "LSP_detailed"


@pytest.mark.parametrize("module, options", [
  (decentralized_auction, {"detailed_init": True}),
  (decentralized_auction, {"selective_memory": True}), (decentralized_auction, {"refine_welfare": True}),
  (hierarchical, {"detailed_init": True}), (hierarchical, {"refine_welfare": True}),
  (run_faasmadea, {"detailed_init": True}), (run_faasmadea, {"selective_memory": True}),
  (run_faasmadea, {"refine_welfare": True}),
  (madea_cycles_runner, {"detailed_init": True}), (madea_level_cycles_runner, {"detailed_init": True}),
], ids=lambda value: next(iter(value)) if isinstance(value, dict) else value.__name__.split(".")[0])
def test_linear_options_and_a_local_optimizer_are_an_error(module, options, tmp_path):
  config = config_for(INSTANCES[0], tmp_path / "out", steps=1)
  with pytest.raises(ValueError, match="local_optimizer"):
    module.run(config, 0, local_optimizer=OldFormula(1, "one-shot"), **options)
  assert not (tmp_path / "out").exists()


@every_algorithm
def test_a_fixed_reference_and_a_local_optimizer_are_an_error(algorithm, tmp_path):
  config = {**config_for(INSTANCES[0], tmp_path / "out", steps=1), "opt_solution_folder": "somewhere"}
  with pytest.raises(ValueError, match="opt_solution_folder"):
    run_old_formula(config, algorithm, 1)
  assert not (tmp_path / "out").exists()


class Witness(Linear):
  """Checks that the algorithm goes on from the last answers, and keeps the cost of the rounds."""

  def plan(self, ctx, data):
    self.x, self.offered, self.r, self.rho = (np.array(a) for a in super().plan(ctx, data))
    self.y, self.costs, self.opened = np.zeros((ctx.Nn, ctx.Nn, ctx.Nf)), [], 0
    return self.x.copy(), self.offered.copy(), self.r.copy(), self.rho.copy()

  def check(self, x, y, r, rho=None):
    for name, value in dict(x=x, y=y, r=r, rho=self.rho if rho is None else rho).items():
      np.testing.assert_array_equal(value, getattr(self, name), err_msg=name)

  def capacity(self, x, y, r):
    self.check(x, y, r)
    return super().capacity(x, y, r)

  def accept(self, requests, spare, y, first=None):
    self.check(self.x, y, self.r)
    return super().accept(requests, spare, y, first)

  def settle(self, x, y):
    self.y = y.copy()
    x, r, rho, cost = super().settle(x, y)
    self.x, self.r, self.rho = x.copy(), r.copy(), rho.copy()
    self.costs.append(cost)
    return x, r, rho, cost

  def grow(self, requests, r, rho):
    self.check(self.x, self.y, r, rho)
    more, left = super().grow(requests, r, rho)
    self.r, self.rho, self.opened = self.r + more, left.copy(), self.opened + more.sum()
    return more, left

  def solution(self, x, y, r, rho):
    self.check(x, y, r, rho)
    return super().solution(x, y, r, rho)


class GreedyWitness(Witness):
  """In Greedy-RR a node that offers a function never receives it, and the rounds do not settle."""

  def accept(self, requests, spare, y, first=None):
    served, spare = super().accept(requests, spare, y, first)
    assert not self.offered[served["j"], served["f"]].any()
    np.add.at(self.y, (served["i"], served["j"], served["f"]), served["d"])
    return served, spare

  def grow(self, requests, r, rho):
    assert not self.offered[requests["j"].to_numpy(int), requests["f"].to_numpy(int)].any()
    return super().grow(requests, r, rho)


def test_greedy_goes_on_from_the_last_answers(tmp_path):
  opened = 0
  for seed in range(4):
    nodes = random_nodes(seed)
    local_optimizer = GreedyWitness(LSP_detailed, decentralized_greedy_rr._add_replicas)
    folder = Path(decentralized_greedy_rr.run(
      config_of(nodes, tmp_path / f"a{seed}"), 0, True, True, local_optimizer=local_optimizer))
    assert_same_decisions(folder, run_linear(config_of(nodes, tmp_path / f"b{seed}"), "greedy-rr"))
    opened += local_optimizer.opened
  assert opened > 0


def test_the_auction_goes_on_from_the_last_answers(tmp_path):
  local_optimizer = Witness(LSP_detailed)
  # the last rounds cost less than the first: the solution saved as LSP is not the first
  folder = Path(decentralized_auction.run(
    config_for(INSTANCES[0], tmp_path / "a", steps=1), 0, True, True, local_optimizer=local_optimizer))
  assert local_optimizer.opened > 0 and local_optimizer.y.any()
  ending = pd.read_csv(folder / "termination_condition.csv").iloc[0, -1]
  costs, best = local_optimizer.costs, int(ending.split("; best it: ")[1].split(";")[0])
  assert best > 0 and min(costs) < costs[0]
  assert_same_decisions(folder, run_linear(config_for(INSTANCES[0], tmp_path / "b", steps=1), "one-shot"))


@pytest.mark.parametrize("run, rule", [
  (run_faasmadea.run, run_faasmadea.start_additional_replicas), (madea2.run, madea2.start_replicas_by_value),
], ids=["madea", "madea2"])
def test_madea_goes_on_from_the_last_answers(run, rule, tmp_path):
  """Without an optimizer it has the linear one, with its own rule for the replicas."""
  opened = 0
  for seed in range(4):
    witness = Witness(LSP, rule)
    folder = Path(run(hard_config(random_nodes(seed), seed, tmp_path / f"a{seed}"), 0, True, True, local_optimizer=witness))
    expected = Path(run(hard_config(random_nodes(seed), seed, tmp_path / f"b{seed}"), 0, True, True))
    assert_same_decisions(folder, expected)
    assert list(pd.read_csv(expected / "obj.csv").columns) == ["FaaS-MADeA"]
    opened += witness.opened
  assert opened > 0


class GcaaWitness(Witness):
  """A seller hears one request at a time for each function, from the most useful."""

  def accept(self, requests, spare, y, first=None):
    assert first == "utility" and set(requests["d"]) <= {1}
    assert not requests.duplicated(["j", "f"]).any()
    served, spare = super().accept(requests, spare, y, first)
    self.sales += len(served)
    return served, spare

  def settle(self, x, y):
    self.check(x, self.y, self.r)
    answer = super().settle(x, y)
    self.taken_back += (answer[0] - x).clip(0).sum()
    return answer


def test_gcaa_goes_on_from_the_last_answers(tmp_path):
  """Its own linear optimizer decides again, after each round, what the nodes keep: some take back
  traffic they had offered."""
  def config(folder):
    return {**config_for(INSTANCES[0], tmp_path / folder, steps=1), "max_iterations": 20}
  witness = GcaaWitness(LSP, restricted=LSPr)
  witness.sales = witness.taken_back = 0
  folder = Path(decentralized_gcaa.run(config("a"), 0, True, True, local_optimizer=witness))
  expected = Path(decentralized_gcaa.run(config("b"), 0, True, True))
  assert_same_decisions(folder, expected)
  assert list(pd.read_csv(expected / "obj.csv").columns) == ["FaaS-MAGCAA"]
  assert witness.sales > 0 and witness.taken_back > 0


def test_gcaa_buyers_can_see_the_capacity_really_left(tmp_path):
  """By default a seller still advertises what it has already sold: its buyers insist until the last round."""
  def outcome(**option):
    config = {**config_for(INSTANCES[0], tmp_path / str(len(option)), steps=1), "max_iterations": 20}
    config["solver_options"]["gcaa"].update(option)
    folder = Path(decentralized_gcaa.run(config, 0, True, True))
    return pd.read_csv(folder / "obj.csv").iloc[0, 0], pd.read_csv(folder / "termination_condition.csv").iloc[0, -1]
  (value, ending), (better, sooner) = outcome(), outcome(residual_blackboard=True)
  assert ending.startswith("max iterations reached") and not sooner.startswith("max iterations reached")
  assert better > value


class DiffusionWitness(GcaaWitness):
  """Each seller hears its requests from the most useful, if it answers by itself."""

  def accept(self, requests, spare, y, first=None):
    self.check(self.x, y, self.r)
    utility = requests["utility"].to_numpy()
    assert first is None and (np.diff(utility) <= 0).all()
    self.sales += int((np.diff(utility) < 0).any())
    return requests, np.floor(spare)


@pytest.mark.parametrize("sellers_answer", [False, True])
def test_diffusion_goes_on_from_the_last_answers(sellers_answer, tmp_path):
  """Like GCAA, after each round it decides again what the nodes keep."""
  witness = DiffusionWitness(LSP, restricted=LSPr)
  witness.accept_grows, witness.sales, witness.taken_back = sellers_answer, 0, 0

  def config(name):
    config = hard_config(random_nodes(0), 0, tmp_path / name)
    config["solver_options"]["diffusion"]["residual_blackboard"] = False  # the default of the original method
    return config

  folder = Path(decentralized_diffusion.run(config("a"), 0, True, True, local_optimizer=witness))
  assert witness.taken_back > 0
  if sellers_answer:
    assert witness.sales > 0
  else:
    expected = Path(decentralized_diffusion.run(config("b"), 0, True, True))
    assert_same_decisions(folder, expected)
    assert list(pd.read_csv(expected / "obj.csv").columns) == ["FaaS-MADiG"]


class DualWitness(GcaaWitness):
  """Each seller hears its requests from the most useful, and here serves them all."""

  def accept(self, requests, spare, y, first=None):
    self.check(self.x, y, self.r)
    assert first == "utility"
    self.sales += requests["utility"].nunique() > 1
    return requests, spare


def test_the_dual_goes_on_from_the_last_answers(tmp_path):
  """Like GCAA, after each round it decides again what the nodes keep."""
  witness, sales, taken_back, opened = DualWitness(LSP, restricted=LSPr), 0, 0, 0
  for seed in range(6):
    witness.sales = witness.taken_back = 0
    folder = Path(decentralized_dual.run(
      hard_config(random_nodes(seed), seed, tmp_path / f"a{seed}"), 0, True, True, local_optimizer=witness))
    expected = Path(decentralized_dual.run(hard_config(random_nodes(seed), seed, tmp_path / f"b{seed}"), 0, True, True))
    assert_same_decisions(folder, expected)
    assert list(pd.read_csv(expected / "obj.csv").columns) == ["FaaS-MALD"]
    sales, taken_back, opened = sales + witness.sales, taken_back + witness.taken_back, opened + witness.opened
  assert sales > 0 and taken_back > 0 and opened > 0


class Reluctant(Announced):
  """After one request, the sellers serve no other until somebody asks them for places."""
  asked, sold = False, 0

  def accept(self, requests, spare, y, first=None):
    if self.asked:
      self.sold += requests["d"].sum()
      return requests, np.floor(spare)
    return requests.assign(d=[float(not y.any()), *[0.0] * (len(requests) - 1)]), np.floor(spare)

  def grow(self, requests, r, rho):
    self.asked = True
    return super().grow(requests, r, rho)


def test_diffusion_uses_the_places_obtained_after_many_rounds_without_sales(tmp_path):
  """The buyers see enough capacity: they ask for places only after ``patience`` rounds."""
  nodes = random_nodes(0)
  for n, machine in enumerate(nodes["nodes"]):
    machine["ram_bytes"] = 4_000_000_000 if n else 100_000_000
    machine["load"] = {name: [1 if n else 8] for name in machine["load"]}
  config, sellers = config_of(nodes, tmp_path), Reluctant(LSP)
  folder = Path(decentralized_diffusion.run(config, 0, True, True, local_optimizer=sellers))
  ending = pd.read_csv(folder / "termination_condition.csv").iloc[0, -1]
  assert sellers.sold > 0, ending
  assert f"best it: {config['patience'] + 1};" in ending


class HierarchicalWitness(Witness):
  """The higher levels may sell more than once before the traffic is settled."""

  def plan(self, ctx, data):
    self.sold, self.sales = np.zeros((ctx.Nn, ctx.Nn, ctx.Nf)), []
    return super().plan(ctx, data)

  def accept(self, requests, spare, y, first=None):
    np.testing.assert_array_equal(y, self.y + self.sold)
    served, spare = super(Witness, self).accept(requests, spare, y, first)
    np.add.at(self.sold, (served["i"], served["j"], served["f"]), served["d"])
    return served, spare

  def settle(self, x, y):
    # the first level may leave out offers that are too low
    assert (y <= self.y + self.sold).all()
    self.sales.append(np.array_equal(y, self.y + self.sold))
    self.sold[:] = 0
    return super().settle(x, y)


def hard_config(nodes, seed, folder):
  """Much traffic, little memory, and bids that become convenient only at the higher levels."""
  pick, nodes = random.Random(seed), deepcopy(nodes)
  for machine in nodes["nodes"]:
    machine["ram_bytes"] = pick.choice([200, 400, 800]) * 1_000_000
    machine["load"] = {name: [steps * pick.choice([1, 3, 6])] for name, (steps,) in machine["load"].items()}
  config = config_of(nodes, folder)
  config["solver_options"]["auction"].update(
    eta=[0.0, 0.3, 0.6], latency_weight=pick.choice([0.0, 0.1]), fairness_weight=pick.choice([0.0, 0.3]))
  return config


def test_the_hierarchy_goes_on_from_the_last_answers(tmp_path, monkeypatch):
  """The higher levels sell too, one after the other, and ``Linear`` and nodes with its formula agree."""
  sold = []
  higher_levels = IterativeHierarchicalAuctionEngine.run_higher_levels

  def spy(self, **inputs):
    result = higher_levels(self, **inputs)
    sold.append(sum(a.quantity for a in result.accepted_allocations))
    return result

  monkeypatch.setattr(IterativeHierarchicalAuctionEngine, "run_higher_levels", spy)
  opened, higher = 0, 0
  for seed in range(8):
    nodes, name = random_nodes(seed), "hierarchical-one-shot"
    expected = run_linear(hard_config(nodes, seed, tmp_path / f"a{seed}"), name)
    sold.clear()
    witness = HierarchicalWitness(LSP_detailed)
    run, _ = ALGORITHMS[name]
    folder = Path(run(hard_config(nodes, seed, tmp_path / f"b{seed}"), 0, True, True, local_optimizer=witness))
    assert_same_decisions(folder, expected)
    opened, higher = opened + witness.opened, higher + (sum(sold) > 0)
    assert_same_decisions(run_old_formula(hard_config(nodes, seed, tmp_path / f"c{seed}"), name, 3), expected)
  assert opened > 0 and higher >= 2


class CyclesWitness(HierarchicalWitness):
  """Only the higher levels ask the sellers: MADEA sells the free capacity by itself."""
  higher = 0

  def settle(self, x, y):
    if self.sold.any():
      np.testing.assert_array_equal(y, self.y + self.sold)
      self.higher += 1
    self.sold[:] = 0
    return super(HierarchicalWitness, self).settle(x, y)


@pytest.mark.parametrize("module", [madea_cycles_runner, madea_level_cycles_runner], ids=["cycles", "level-cycles"])
def test_madea_and_the_hierarchy_go_on_from_the_last_answers(module, tmp_path):
  """With one round of MADEA for each cycle something is left for the higher levels."""
  opened, higher = 0, 0
  for seed in range(8):
    def config(name):
      return {**hard_config(random_nodes(seed), seed, tmp_path / f"{name}{seed}"), "max_iterations": 1}
    witness = CyclesWitness(LSP)
    folder = Path(module.run(config("a"), 0, True, True, local_optimizer=witness))
    assert_same_decisions(folder, Path(module.run(config("b"), 0, True, True)))
    opened, higher = opened + witness.opened, higher + witness.higher
  assert opened > 0 and higher > 0


class Sellers:
  """Sellers that serve at most ``limits[j, f]`` in all, whatever they announced."""

  def __init__(self, limits):
    self.limits, self.asked = dict(limits), []

  def accept(self, requests, spare, y, first=None):
    self.asked.append((requests.copy(), np.array(spare), y.copy(), first))
    served = []
    for j, f, d in zip(requests["j"], requests["f"], requests["d"]):
      served.append(min(d, self.limits[j, f]))
      self.limits[j, f] -= served[-1]
    return requests.assign(d=served), spare


def higher_levels(engine_class, sellers, demand, spare):
  """Two buyers (0 and 1) and two sellers (2 and 3), all neighbours; the last node is far away."""
  linked = np.zeros((5, 5))
  linked[:4, :4] = 1 - np.eye(4)
  linked[3, 4] = linked[4, 3] = 1
  engine = engine_class(linked, 2, np.ones(2), auction_options={"eta": 0.0, "epsilon": 0.01},
                        local_optimizer=sellers)
  return engine.run_higher_levels(
    y=np.zeros((5, 5, 2)), omega=np.array(demand, float), residual_capacity=np.array(spare, float),
    node_prices=np.zeros((5, 2)), latency=np.zeros((5, 5)), fairness=np.zeros((5, 2)))


NOTHING = [0, 0]


def test_the_sellers_have_the_last_word_at_the_higher_levels():
  """Seller 3 announced 5 of each function, but not together: it takes 5 and 1. What it refuses goes
  to seller 2 in the next round, and nobody asks seller 3 for that function again."""
  sellers = Sellers({(3, 0): 5, (3, 1): 1, (2, 0): 9, (2, 1): 9})
  result = higher_levels(IterativeHierarchicalAuctionEngine, sellers, [[5, 4], *[NOTHING] * 4],
                         [NOTHING, NOTHING, [9, 9], [5, 5], NOTHING])
  assert result.y[0, 3].tolist() == [5, 1] and result.y[0, 2].tolist() == [0, 3]
  assert not result.omega.any()
  assert sum(a.quantity for a in result.accepted_allocations) == 9
  assert all(a.tokens == a.quantity for a in result.accepted_allocations)
  (requests, spare, y, first), (again, left, sold, _) = sellers.asked
  assert (first, spare[3].tolist(), y.any()) == ("b", [5, 5], False)
  assert requests[["i", "j", "f", "d"]].to_numpy().tolist() == [[0, 3, 0, 5], [0, 3, 1, 4]]
  assert (requests["b"] > 0).all()
  assert again[["i", "j", "f", "d"]].to_numpy().tolist() == [[0, 2, 1, 3]]
  assert left[3].tolist() == [0, 0] and sold[0, 3].tolist() == [5, 1]


@pytest.mark.parametrize("engine_class", [hierarchical.HierarchicalAuctionEngine, IterativeHierarchicalAuctionEngine])
def test_sellers_that_refuse_everything_end_the_higher_levels(engine_class):
  sellers = Sellers({(j, f): 0 for j in range(5) for f in range(2)})
  result = higher_levels(engine_class, sellers, [[5, 4], [0, 2], *[NOTHING] * 3],
                         [NOTHING, NOTHING, [9, 9], [5, 5], NOTHING])
  assert not result.y.any() and result.accepted_allocations == []
  assert result.omega.tolist() == [[5, 4], [0, 2], *[NOTHING] * 3]
  assert len(sellers.asked) <= 2  # once for each level


@every_algorithm
@pytest.mark.parametrize("accepted", ["less", "more"])
def test_the_sellers_have_the_last_word(accepted, algorithm, tmp_path, monkeypatch):
  """Less than they announced, because all their functions count together, or more, because they
  can raise a concurrency. ``NodeModel`` stops the run if the traffic is not what they accepted."""
  answer, changed = LegacyNodes.__call__, []

  def different(self, n, terms, step, state):
    if "accept" not in step:
      return answer(self, n, terms, step, state)
    state = {name: dict(function) for name, function in state.items()}
    wanted = [(name, int(d)) for name, d in step["accept"]["bids"]]
    announced = answer(self, n, terms, step, state)["accepted"]
    quantities = [d * (k % 2) for k, d in enumerate(announced)] if accepted == "less" else [d for _, d in wanted]
    changed.append(quantities != announced)
    for (name, _), d in zip(wanted, quantities):
      state[name]["bought"] += d
    return {"accepted": quantities, "state": state}

  monkeypatch.setattr(LegacyNodes, "__call__", different)
  config = config_for(INSTANCES[0], tmp_path, steps=1)
  folder = run_old_formula(config, algorithm, functions_of(INSTANCES[0]))
  # a buyer of Greedy-RR and of the dual never asks for more than what is announced, one of GCAA for one request
  assert any(changed) or (algorithm in ("greedy-rr", "gcaa", "dual") and accepted == "more")
  assert pd.read_csv(folder / "LSPc_detailed_fwd_solution.csv").iloc[0].sum() > 0


def small_market(nodes, accepted=None):
  """A ``NodeModel`` after its plan, with one function, and the questions its nodes received."""
  asked = []

  def call(n, terms, step, state):
    asked.append((n, step))
    function = {"concurrency": 1, "quota": 0.2, "kept": 1, "bought": 0, "sold": 0}
    if "accept" in step:
      return {"accepted": accepted, "state": {"f0": {**function, "bought": sum(accepted)}}}
    functions = {"f0": function} if state is None else state
    return {"state": functions, "end": functions, "spare": {"f0": 3},
            "free_bytes": 0, "end_free_bytes": 0}

  per_node = {name: {(n + 1, 1): 1 for n in range(nodes)}
              for name in ("alpha", "gamma", "delta", "demand")}
  pairs = [(n + 1, m + 1) for n in range(nodes) for m in range(nodes)]
  data = {None: {
    "Nn": {None: nodes}, "Nf": {None: 1}, **per_node, "incoming_load": {(n + 1, 1): 3 for n in range(nodes)},
    "neighborhood": {(n, m): int(n != m) for n, m in pairs}, "beta": {(n, m, 1): 0.5 for n, m in pairs},
    "memory_capacity": {n + 1: 0 for n in range(nodes)},
  }}
  model = NodeModel(["f0"], call)
  model.plan(SimpleNamespace(agents=list(range(nodes))), data)
  asked.clear()
  return model, asked


@pytest.mark.parametrize("question", ["settle", "capacity", "grow", "solution"])
def test_nodes_settle_once_when_the_sales_are_over(question):
  """The places opened stay while sellers are still asked, and are released if nobody needs them:
  not before a sale, or nobody could buy them."""
  model, asked = small_market(4, accepted=[2])
  x, r, y, spare = np.ones((4, 1)), np.ones((4, 1)), np.zeros((4, 4, 1)), np.full((4, 1), 3.0)
  model.grow(pd.DataFrame({"i": [1], "j": [0], "f": [0]}), r, np.zeros(4))
  model.capacity(x, y, r)
  for buyer, seller in ((1, 2), (3, 0)):
    model.accept(pd.DataFrame({"i": [buyer], "j": [seller], "f": [0], "d": [2]}), spare, y)
    y[buyer, seller, 0] = 2
  steps = [(n, next(iter(step))) for n, step in asked]
  assert steps == [(0, "grow"), (2, "accept"), (0, "accept")]
  asked.clear()
  arguments = {"settle": (x, y), "capacity": (x, y, r), "solution": (x, y, r, None),
               "grow": (pd.DataFrame({"i": [1], "j": [2], "f": [0]}), r, None)}[question]
  getattr(model, question)(*arguments)
  getattr(model, question)(*arguments)
  settled = [(n, step["settle"]["sold"]["f0"]) for n, step in asked if "settle" in step]
  assert settled == [(0, 0), (1, 2), (2, 0), (3, 2)]
  assert "settle" in asked[0][1]


@pytest.mark.parametrize("first, order, left", [("b", [4, 3], [0, 0, 4]), (None, [3, 4], [3, 0, 1])])
def test_a_seller_starts_from_the_best_offer_or_follows_the_order(first, order, left):
  model, asked = small_market(4, accepted=[4, 0] if first else [3, 1])
  y = np.zeros((4, 4, 1))
  requests = pd.DataFrame({"i": [0, 3, 1], "j": 2, "f": 0, "d": [3, 9, 4], "b": [0.1, 0.9, 0.5]})
  y[0, 3, 0] = 1  # node 3 sells this function: it cannot buy it
  served, spare = model.accept(requests, np.full((4, 1), 3.0), y, first)
  assert asked[0] == (2, {"accept": {"bids": [["f0", d] for d in order]}})
  assert served["d"].tolist() == left
  assert requests["d"].tolist() == [3, 9, 4]  # the offers of the buyers are theirs
  assert spare[:, 0].tolist() == [3, 3, 4, 3]  # it may give more than it announced


def test_a_buyer_can_be_outbid():
  """The seller serves the same traffic: only the buyers choose again."""
  model, asked = small_market(4, accepted=[2])
  x, y = np.ones((4, 1)), np.zeros((4, 4, 1))
  model.accept(pd.DataFrame({"i": [1], "j": [2], "f": [0], "d": [2]}), np.full((4, 1), 3.0), y)
  y[1, 2, 0] = 2
  model.settle(x, y)
  asked.clear()
  y[1, 2, 0], y[3, 2, 0] = 0, 2
  model.settle(x, y)
  assert [(n, step["settle"]["sold"]["f0"]) for n, step in asked] == [(1, 0), (3, 2)]


def test_a_seller_can_be_asked_inside_a_phase_of_the_algorithm(monkeypatch):
  """MADEA asks one seller at a time, in the task of that seller: its time counts once."""
  now = [0.0]
  monkeypatch.setattr(step_time, "perf_counter", lambda: now[0])
  model, _ = small_market(4, accepted=[2])
  answer = model.call

  def slow(*question):
    now[0] += 5.0
    return answer(*question)

  model.call = slow
  clock = step_time.start_step()
  with step_time.parallel_phase():
    for j in step_time.timed([2, 0]):
      requests = pd.DataFrame({"i": [j + 1], "j": [j], "f": [0], "d": [2]})
      model.accept(requests, np.full((4, 1), 3.0), np.zeros((4, 4, 1)))
  row = step_time.end_step(clock)
  assert (row["wall_s"], row["algorithm_s"]) == (10.0, 5.0)


@needs_simulator
@pytest.mark.parametrize("seed", [0, 4])
@pytest.mark.parametrize("algorithm", ["diffusion", "power-of-d"])
def test_diffusion_ends_when_nothing_improves(algorithm, seed, tmp_path):
  """A node has almost always some memory left, that can be useless: its neighbours would ask forever.
  In the first case a node also opens places that nobody uses."""
  method = partial(runner.run, algorithm=ALGORITHMS[algorithm][0])
  out, (step,) = run_nodes(random_federation(seed, 5, "random"), tmp_path, runner=method)
  ending = pd.read_csv(out / "termination_condition.csv").iloc[0, -1]
  assert not ending.startswith("max iterations reached") and step["rounds"] < 40


class Refuses:
  """A seller that announces 5 and serves ``limits``, best offer first."""

  def __init__(self, *limits):
    self.limits, self.asked = limits, []

  def __call__(self, bids, spare, y):
    self.asked.append((bids["i"].tolist(), y.copy()))
    return bids.assign(d=self.limits[:len(bids)]), spare


def outbid(accept, b, d=(4, 3), y=None):
  """Buyers 0 and 1 make offers to seller 3, that serves 6 requests of buyer 2 already."""
  y = np.zeros((4, 4, 1)) if y is None else y
  y[2, 3, 0] = 6
  data = {None: {"Nn": {None: 4}, "Nf": {None: 1}}}
  spare = np.array([[0.0], [0.0], [0.0], [5.0]])
  bids = pd.DataFrame({"i": [0, 1], "j": 3, "f": 0, "d": d, "b": b})
  p = np.zeros((4, 1))
  p[3] = 0.5
  new, prices, more, _ = run_faasmadea.evaluate_bids(
    bids, spare + 6, data, y, y.sum(axis=0), p, spare + 6, np.zeros((4, 1)), {"eta": 0.0, "zeta": 0.0},
    residual_capacity=spare, accept=accept)
  assert not more.any()
  return new[:, 3, 0].tolist(), prices[3, 0]


def test_what_a_seller_refuses_can_replace_a_lower_offer():
  """It announced 5 and serves 1 and 2: the rest of an offer above the price takes the place of buyer 2."""
  sellers = Refuses(1, 2)
  assert outbid(sellers, b=[0.4, 0.9]) == ([2, 3, -2, 0], 0.4)
  (order, y), = sellers.asked
  assert order == [1, 0] and y[2, 3, 0] == 6
  # an offer that is not above the price gets only what the seller has free
  assert outbid(Refuses(0, 0), b=[0.5, 0.4]) == ([0, 0, 0, 0], 0.5)
  assert outbid(Refuses(0, 0), b=[0.6, 0.4]) == ([4, 0, -4, 0], 0.6)


def reassign(offers, last=2.0, free=5.0, d=(4, 3), beta=(0.9, 0.5, 0.4)):
  """Buyers 0 and 1 ask seller 3, that has ``free`` and serves ``last`` requests of buyer 2 already."""
  y = np.zeros((4, 4, 1))
  y[2, 3, 0] = last
  data = {None: {"Nn": {None: 4}, "Nf": {None: 1},
                 "beta": {(i + 1, j + 1, 1): (*beta, 0.0)[i] for i in range(4) for j in range(4)}}}
  bids = pd.DataFrame({"i": [1, 0], "j": 3, "f": 0, "d": d[::-1], "utility": [beta[1], beta[0]]})
  spare = np.array([[0.0], [0.0], [0.0], [free]])
  new, more, _ = decentralized_diffusion.evaluate_assignments(
    bids, spare, data, y.sum(axis=0), np.zeros((4, 1)), np.zeros(4), False, last_y=y,
    offers=None if offers is None else bids.assign(d=offers[::-1]))
  assert not more.any()
  return new[:, 3, 0].tolist()


def test_in_diffusion_what_a_seller_refuses_can_replace_a_less_useful_request():
  assert reassign(None) == [4, 3, -2, 0]
  # it announced 5 and serves 1 and 2: the buyer that gains more takes the place of buyer 2
  assert reassign((1, 2)) == [3, 2, -2, 0]
  assert reassign((1, 2), last=9.0) == [4, 3, -4, 0]
  assert reassign((1, 2), beta=(0.4, 0.5, 0.4)) == [1, 3, -1, 0]
  # it raised its concurrency and serves more than it announced
  assert reassign((4, 3), free=7.0, beta=(0.4, 0.3, 0.4)) == [4, 3, 0, 0]


def test_a_buyer_can_obtain_what_is_free_and_what_less_useful_requests_have():
  """Seller 3 has 1 free and serves 2 requests of buyer 0, 4 of buyer 1 and 8 of buyer 2."""
  y = np.zeros((5, 5, 1))
  y[:3, 3, 0] = 2, 4, 8
  beta = (0.9, 0.5, 0.4, 0.0, 0.5)
  data = {None: {"beta": {(i + 1, j + 1, 1): beta[i] for i in range(5) for j in range(5)}}}
  free = np.array([[0.0], [0.0], [0.0], [1.0], [7.0]])

  def room(**weights):
    options = {"latency_weight": 0.0, "fairness_weight": 0.0, **weights}
    latency, fairness = np.zeros((5, 5)), np.zeros((5, 1))
    latency[2, 3], fairness[1, 0] = -1.0, -1.0
    return decentralized_diffusion.obtainable(free, y, data, np.ones((5, 5)), options, latency, fairness)

  # equal requests do not replace each other, and nobody replaces its own
  assert room()[:, 3, 0].tolist() == [13, 9, 1, 1, 9]
  assert room()[:, 4, 0].tolist() == [7] * 5
  # latency and fairness count as in the choice of the seller
  assert room(latency_weight=1.0)[:, 3, 0].tolist() == [5, 1, 7, 1, 1]
  assert room(fairness_weight=1.0)[:, 3, 0].tolist() == [9, 11, 1, 1, 9]


@pytest.mark.parametrize("assign", [
  partial(decentralized_diffusion.define_assignments, force_memory_bids=False),
  partial(decentralized_powerd.sample_assignments, force_memory_bids=False, rng=np.random.default_rng(0)),
], ids=["diffusion", "power-of-d"])
def test_each_buyer_asks_for_what_it_can_obtain(assign):
  """Seller 2 has room for buyer 1 only, seller 3 for buyer 0 only."""
  shown = np.zeros((4, 4, 1))
  shown[1, 2, 0], shown[0, 3, 0] = 5, 7
  pairs = [(i, j, 1) for i in range(1, 5) for j in range(1, 5)]
  data = {None: {"beta": dict.fromkeys(pairs, 0.9), "gamma": {(i, 1): 0.0 for i in range(1, 5)},
                 "memory_requirement": {1: 100}}}
  neighbours = np.zeros((4, 4))
  neighbours[:2, 2:] = neighbours[2:, :2] = 1
  bids, _, _ = assign(np.array([[3.0], [4.0], [0.0], [0.0]]), shown, data, neighbours, np.zeros(4),
                      {"latency_weight": 0.0, "fairness_weight": 0.0, "d": 2}, np.zeros((4, 4)), np.zeros((4, 1)))
  assert bids[["i", "j", "d"]].to_numpy().tolist() == [[0, 3, 3], [1, 2, 4]]


@pytest.mark.parametrize("module, method", [(decentralized_diffusion, "diffusion"), (decentralized_powerd, "powerd")],
                         ids=["diffusion", "power-of-d"])
def test_a_buyer_leaves_a_full_neighbour(module, method, tmp_path):
  """Two buyers prefer the same seller, worth the same: with the option the second goes to the other one,
  otherwise it insists until the last round. As in GCAA it is off by default: earlier results do not change."""
  nodes = random_nodes(0)
  template, functions = nodes["nodes"][0], {"f0": {**nodes["functions"]["f0"], "beta": 0.9}}
  nodes["functions"] = functions
  nodes["nodes"] = [{**template, "cpus": 4, "physical_cores": 2, "ram_bytes": ram, "load": {"f0": [load]}, "neighbours": near}
                    for ram, load, near in ((100_000_000, 40, [2, 3]), (100_000_000, 40, [2, 3]),
                                            (150_000_000, 1, [0, 1]), (400_000_000, 1, [0, 1]))]

  def outcome(local_optimizer=None, **option):
    config = config_of(nodes, tmp_path / str(next(run)))
    config["solver_options"][method].update(option)
    folder = Path(module.run(config, 0, True, True, local_optimizer=local_optimizer))
    return pd.read_csv(folder / "obj.csv").iloc[0, 0], pd.read_csv(folder / "termination_condition.csv").iloc[0, -1]

  run, linear = itertools.count(), Linear(LSP, restricted=LSPr)
  (value, ending), (better, sooner) = outcome(), outcome(residual_blackboard=True)
  assert better > 1.1 * value
  assert ending.startswith("max iterations reached") and not sooner.startswith("max iterations reached")
  # an optimizer of the caller has no earlier results: there the default is the other one
  assert outcome(linear)[0] == better and outcome(linear, residual_blackboard=False)[0] == value


def test_a_seller_knows_what_the_sellers_before_it_agreed():
  """Seller 1 gives the place of buyer 2 to buyer 3, that from now on cannot serve that function."""
  asked = []

  def accept(bids, spare, y):
    asked.append((int(bids["j"].iloc[0]), y.copy()))
    return bids.assign(d=0), spare

  y = np.zeros((4, 4, 1))
  y[2, 1, 0] = 2
  spare = np.array([[0.0], [1.0], [0.0], [1.0]])
  bids = pd.DataFrame({"i": [3, 0], "j": [1, 3], "f": 0, "d": [2, 1], "b": [0.9, 0.9]})
  new, *_ = run_faasmadea.evaluate_bids(
    bids, spare + 2, {None: {"Nn": {None: 4}, "Nf": {None: 1}}}, y, y.sum(axis=0), np.zeros((4, 1)), spare + 2,
    np.zeros((4, 1)), {"eta": 0.0, "zeta": 0.0}, residual_capacity=spare, accept=accept)
  (first, before), (second, after) = asked
  assert (first, before[:, 1, 0].tolist()) == (1, [0, 0, 2, 0])
  assert (second, after[:, 1, 0].tolist()) == (3, [0, 0, 0, 2])
  assert new[3, 1, 0] == 2 and new[2, 1, 0] == -2 and not new[:, 3].any()


def test_the_buyers_of_madea2_say_what_their_requests_are_worth():
  model, asked = small_market(3)
  requests = pd.DataFrame({"i": [1, 2, 1], "j": [0, 0, 2], "f": 0, "d": [2.0, 3.0, 1.0], "v": [0.5, 0.7, 0.9]})
  model.grow(requests, np.ones((3, 1)), np.zeros(3))
  assert asked == [(0, {"grow": {"offers": [["f0", 2, 0.5], ["f0", 3, 0.7]]}}),
                   (2, {"grow": {"offers": [["f0", 1, 0.9]]}})]


@pytest.mark.parametrize("open_run, bid_only, ending", [
  (madea2.run, madea2.run_b, ""), (madea2.run_one_shot, madea2.run_one_shot_b, "-one-shot"),
], ids=["madea2", "madea2-one-shot"])
def test_madea2_b_does_not_reveal_the_value_of_a_request(open_run, bid_only, ending, tmp_path, monkeypatch):
  """Its offers to open places are like those for capacity: here the price, 0, and epsilon."""
  values, grow = [], NodeModel.grow

  def spy(self, requests, r, rho):
    values.append(requests["v"].min())
    return grow(self, requests, r, rho)

  monkeypatch.setattr(NodeModel, "grow", spy)
  smallest = {}
  for run in (open_run, bid_only):
    values.clear()
    config = config_for(INSTANCES[0], tmp_path / run.__name__, steps=1)
    folder = Path(run(config, 0, True, True, local_optimizer=OldFormula(functions_of(INSTANCES[0]), "madea2")))
    smallest[pd.read_csv(folder / "obj.csv").columns[0]] = min(values)
  assert smallest[f"MADEA2-b{ending}-old-formula"] < 0.1 < smallest[f"MADEA2{ending}-old-formula"]


def test_a_disagreement_on_the_traffic_stops_the_run():
  model, _ = small_market(2, accepted=[1])
  y = np.zeros((2, 2, 1))
  model.accept(pd.DataFrame({"i": [0], "j": [1], "f": [0], "d": [1]}), np.ones((2, 1)), y)
  for question in (lambda: model.settle(np.ones((2, 1)), y), lambda: model.solution(np.ones((2, 1)), y, None, None)):
    with pytest.raises(RuntimeError, match="traffic bought"):
      question()


# -- the real nodes

EXAMPLE = ROOT / "local_optimizers" / "node_model" / "example"


def example_nodes():
  return json.loads((EXAMPLE / "three_nodes" / "nodes.json").read_text())


def config_of(nodes, folder):
  config = json.loads((EXAMPLE / "config.json").read_text())
  steps = len(next(iter(nodes["nodes"][0]["load"].values())))
  config.update(base_solution_folder=str(folder / "out"), max_steps=steps, max_run_time=steps, verbose=0)
  config["limits"]["path"] = str(write_instance(folder / "instance", nodes))
  return config


def run_nodes(nodes, tmp_path, command=SIMULATOR, runner=runner.run):
  """Runs an instance with these nodes; the folder and, for the new method, the report."""
  folder = Path(tmp_path) / f"run-{len(list(Path(tmp_path).glob('*')))}"
  config = config_of(nodes, folder)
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


@every_algorithm
@pytest.mark.parametrize("seed", range(12))
def test_the_rounds_are_the_same_on_random_federations(seed, algorithm, tmp_path):
  """Much traffic and little memory: sellers open places and buyers come back for more."""
  pick, nodes = random.Random(seed), random_nodes(seed)
  for machine in nodes["nodes"]:
    machine["ram_bytes"] = pick.choice([200, 300, 500, 800]) * 1_000_000
    machine["load"] = {name: [steps * 6] for name, (steps,) in machine["load"].items()}
  options = {"eta": pick.choice([0.0, 0.3]), "zeta": pick.choice([0.0, 0.2]), "unit_bids": pick.random() < 0.3,
             "latency_weight": pick.choice([0.0, 0.1]), "fairness_weight": pick.choice([0.0, 2.0])}

  def config(name):
    config = config_of(nodes, tmp_path / name)
    config["solver_options"]["auction"].update(options)
    for method in ("gcaa", "diffusion", "powerd", "dual"):
      config["solver_options"].setdefault(method, {}).update({name: options[name] for name in ("latency_weight", "fairness_weight")})
    return config

  assert_same_decisions(run_old_formula(config("b"), algorithm, 3), run_linear(config("a"), algorithm))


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
  with pytest.raises(ValueError, match="local_optimizers.node_model.instance"):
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
@every_algorithm
@pytest.mark.parametrize("seed", range(6))
def test_the_plan_is_sound(seed, algorithm, tmp_path, monkeypatch):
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
  rounds = []
  monkeypatch.setattr(communication, "begin_round", rounds.append)  # only counts messages, off here
  method = partial(runner.run, algorithm=ALGORITHMS[algorithm][0])
  out, (step,) = run_nodes(nodes, tmp_path, runner=method)
  # these do not count their messages
  assert step["rounds"] == len(rounds) or algorithm in ("gcaa", "diffusion", "power-of-d", "dual")
  names = list(nodes["functions"])
  # the report is about the plan in the files
  saved = pd.read_csv(out / "LSPc_solution.csv").iloc[0]
  memory = pd.read_csv(out / "LSPc_residual_capacity.csv").iloc[0]
  bought = {(n, name): 0.0 for n in range(len(nodes["nodes"])) for name in names}
  for n, functions in enumerate(step["nodes"]):
    machine = nodes["nodes"][n]
    for name, function in functions.items():
      # every request goes somewhere, and only to neighbours
      load = machine["load"][name][0] * 0.5
      f = names.index(name)
      assert function["kept"] == saved[f"n{n}_f{f}_loc"] * 0.5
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
    used = sum(function["ram_bytes"] for function in opened)
    assert used <= 0.8 * machine["ram_bytes"]
    # the free memory in the files is that of this plan, in MB
    assert memory[f"n{n}"] == pytest.approx((0.8 * machine["ram_bytes"] - used) / 1e6, abs=1)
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
  assert list(pd.read_csv(out / "obj.csv").columns) == ["MADEA-one-shot-node-model"]
  assert json.loads((out / "nodes.json").read_text()) == nodes
  for machine in nodes["nodes"]:
    machine["neighbours"] = []
  _, alone = run_nodes(nodes, tmp_path)
  for step, without in zip(steps, alone):
    assert step["value"]["simulated"] > without["value"]["simulated"]
  # the same input gives the same output
  _, again = run_nodes(example_nodes(), tmp_path)
  assert again == steps
