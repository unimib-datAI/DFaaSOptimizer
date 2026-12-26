"""An algorithm of the project with the nanoFaaS node model: run, check with the simulator, report.

  python -m local_optimizers.node_model.runner -c local_optimizers/node_model/example/config.json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from functools import partial
from pathlib import Path

import pandas as pd

import decentralized_auction
import decentralized_bestresponse
import decentralized_diffusion
import decentralized_dual
import decentralized_frankwolfe
import decentralized_gcaa
import decentralized_greedy_rr
import decentralized_potentialgame
import decentralized_powerd
import hierarchical_frankwolfe
import hierarchical_auction.runner
import madea2
import madea_pg
import one_shot_pg
import plasma.runner
import plasma.welfare
import run_faasmacro
import run_faasmadea
from hierarchical_auction import madea_cycles_runner, madea_level_cycles_runner, madea_runner
from hierarchical_auction.iterative_engine import IterativeHierarchicalAuctionEngine
from local_optimizers.node_model.instance import SETTINGS, load_nodes
from local_optimizers.node_model.node_plan import node_plan
from local_optimizers.node_model.optimizer import Call, NodeModel
from utils.common import load_configuration

ALGORITHMS = {
  "one-shot": decentralized_auction.run,
  "madea2-one-shot": madea2.run_one_shot,
  "madea2-b-one-shot": madea2.run_one_shot_b,
  "greedy-rr": decentralized_greedy_rr.run,
  "gcaa": decentralized_gcaa.run,
  "hierarchical-one-shot": partial(
    hierarchical_auction.runner.run, engine_class=IterativeHierarchicalAuctionEngine),
  "madea": run_faasmadea.run,
  "madea2": madea2.run,
  "madea2-b": madea2.run_b,
  "hierarchical-madea": madea_level_cycles_runner.run,
  "hierarchical-madea-cycles": madea_cycles_runner.run,
  "hierarchical-madea-legacy": madea_runner.run,
  "diffusion": decentralized_diffusion.run,
  "power-of-d": decentralized_powerd.run,
  "dual": decentralized_dual.run,
  "macro": run_faasmacro.run,
  "plasma": plasma.runner.run,
  "plasma-welfare": plasma.welfare.run,
  "best-response": decentralized_bestresponse.run_br_s,
  "best-response-random": decentralized_bestresponse.run_br_r,
  "best-response-reopt": decentralized_bestresponse.run_br_o,
  "potential-game": decentralized_potentialgame.run_pg_s,
  "potential-game-random": decentralized_potentialgame.run_pg_r,
  "frank-wolfe": decentralized_frankwolfe.run,
  "frank-wolfe-price": hierarchical_frankwolfe.run_mafw_b,
  "hierarchical-frank-wolfe": hierarchical_frankwolfe.run,
  # followed by a potential game
  "one-shot-pg": one_shot_pg.run,
  "madea2-one-shot-pg": madea2.run_one_shot_pg,
  "madea2-b-one-shot-pg": madea2.run_one_shot_b_pg,
  "hierarchical-one-shot-pg": one_shot_pg.run_hierarchical,
  "madea-pg": madea_pg.run,
  "hierarchical-madea-pg": madea_pg.run_hierarchical,
  "frank-wolfe-pg": hierarchical_frankwolfe.run_flat_pg,
  "frank-wolfe-price-pg": hierarchical_frankwolfe.run_flat_pg_b,
  "hierarchical-frank-wolfe-pg": hierarchical_frankwolfe.run_hierarchical_pg,
}


def run(
    config: dict, parallelism: int, log_on_file: bool = False, disable_plotting: bool = False,
    *, algorithm=decentralized_auction.run,
  ) -> str:
  """Same arguments and files as the other methods, and ``node_model.json``. The nodes answer
  one after the other: ``parallelism`` is not used."""
  nodes = load_nodes(config["limits"].get("path", ""))
  command = config.get("solver_options", {}).get("node_model", {}).get("command", "nanofaas-sim")
  call = node_plan(command, nodes)
  local_optimizer = NodeModel(list(nodes["functions"]), call)
  folder = algorithm(config, parallelism, log_on_file, disable_plotting, local_optimizer=local_optimizer)
  shutil.copy2(Path(config["limits"]["path"]) / "nodes.json", folder)
  endings = pd.read_csv(Path(folder) / "termination_condition.csv").iloc[:, -1]
  steps = [
    {"step": t, "rounds": int(re.findall(r"\(it: (\d+)", endings[t])[0]) + 1,
     **report(nodes, step["terms"], step["best"], call)}
    for t, step in enumerate(local_optimizer.steps)
  ]
  (Path(folder) / "node_model.json").write_text(json.dumps(steps, indent=1) + "\n")
  return folder


def report(nodes: dict, terms: list[dict], solution: dict, call: Call) -> dict:
  """The plan of one step in requests per second, with what the model expects and what the
  simulator measures."""
  names, y = list(nodes["functions"]), solution["y"]
  flow_step = {**SETTINGS, **nodes.get("settings", {})}["flow_step"]
  check = nodes.get("check", {})

  def rate(steps) -> float:
    return float(steps) / (1.0 / flow_step)

  # a different seed for each node: their requests are independent
  checked = [
    call(n, terms[n], {"check": {**check, "seed": check.get("seed", 0) + n}}, state)["functions"]
    for n, state in enumerate(solution["nodes"])
  ]
  over_limit, details = [], []
  for n, state in enumerate(solution["nodes"]):
    functions = {}
    for f, name in enumerate(names):
      seen = checked[n].get(name, {})
      functions[name] = {
        "concurrency": state[name]["concurrency"], "quota": state[name]["quota"],
        "kept": rate(state[name]["kept"]), "bought": rate(state[name]["bought"]),
        "sold": {str(m): rate(q) for m, q in enumerate(y[n, :, f]) if q > 0},
        "cloud": rate(solution["z"][n, f]), **seen,
      }
      limits = nodes["functions"][name]
      if "simulated" in seen and (seen["simulated"]["response_p95_s"] > limits["p95_max_s"]
                                  or seen["simulated"]["queued"] > limits["queued_max"]):
        over_limit.append({"node": n, "function": name})
    details.append(functions)
  values = {kind: value(nodes, terms, solution, checked, kind) for kind in ("predicted", "simulated")}
  served, total = solution["x"].sum() + y.sum(), solution["x"].sum() + y.sum() + solution["z"].sum()
  return {
    "value": {kind: pairs for kind, (pairs, _) in values.items()},
    "value_per_request": {kind: per_request for kind, (_, per_request) in values.items()},
    "traffic": {} if total == 0 else {
      "local": solution["x"].sum() / total, "neighbours": y.sum() / total, "cloud": 1.0 - served / total,
    },
    "over_limit": over_limit,
    "nodes": details,
  }


def value(nodes: dict, terms: list[dict], solution: dict, checked: list[dict], kind: str) -> tuple[float, float]:
  """Two means: over the pairs of node and function with a load, which count the same whatever
  their load (as in the auction), and over the requests. Requests are lost where they run."""
  values, loads = [], []
  for f, (name, function) in enumerate(nodes["functions"].items()):
    lost = [by_name.get(name, {}).get(kind, {}).get("rejected", 0.0) for by_name in checked]

    def served(quantity, worth, m):
      return quantity * (worth * (1.0 - lost[m]) - function["lost"] * lost[m])

    for n, node_terms in enumerate(terms):
      if node_terms[name]["load"] > 0:
        loads.append(node_terms[name]["load"])
        values.append(
          served(solution["x"][n, f], function["alpha"], n) - function["gamma"] * solution["z"][n, f]
          + sum(served(q, function["beta"], m) for m, q in enumerate(solution["y"][n, :, f])))
  if not loads:
    return 0.0, 0.0
  pairs = [value / load for value, load in zip(values, loads)]
  return float(sum(pairs) / len(pairs)), float(sum(values) / sum(loads))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("-c", "--config", required=True)
  parser.add_argument("--algorithm", choices=ALGORITHMS, default="one-shot")
  parser.add_argument("--disable_plotting", action="store_true")
  args = parser.parse_args()
  run(load_configuration(args.config), 0, disable_plotting=args.disable_plotting,
      algorithm=ALGORITHMS[args.algorithm])
