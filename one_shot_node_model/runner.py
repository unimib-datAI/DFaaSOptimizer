"""One-shot auction with the nanoFaaS node model: run, check with the simulator, report.

  python -m one_shot_node_model.runner -c one_shot_node_model/example/config.json
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import decentralized_auction
from one_shot_node_model.instance import SETTINGS, load_nodes
from one_shot_node_model.node_plan import node_plan
from one_shot_node_model.rules import Call, NodeModelRules
from utils import run_frame, step_time
from utils.common import load_configuration

# The final checks of the frame use the linear capacity: `node-plan` checks its own.
OUTPUTS = {
  "LSP": run_frame.Output(plot_filename="sp.png", check=False),
  "LSPc": run_frame.Output(check=False),
}


def run(config: dict, parallelism: int, log_on_file: bool = False, disable_plotting: bool = False) -> str:
  """Same arguments and files as the other methods, and ``node_model.json``. The nodes answer
  one after the other: ``parallelism`` is not used."""
  nodes = load_nodes(config["limits"].get("path", ""))
  command = config.get("solver_options", {}).get("node_model", {}).get("command", "nanofaas-sim")
  call, steps = node_plan(command, nodes), []

  def solve_step(ctx, t, data):
    rules = NodeModelRules(list(nodes["functions"]), call)
    result = decentralized_auction._solve_step(ctx, t, data, rules=rules.table(), refinement=None)
    with step_time.untimed():
      steps.append({"step": t, "rounds": rules.rounds,
                    **report(nodes, rules.terms, result.solutions["LSPc"], call)})
    return result

  folder = run_frame.run(
    config, parallelism, log_on_file=log_on_file, disable_plotting=disable_plotting,
    method="One-shot-node-model", outputs=OUTPUTS, solve_step=solve_step,
  )
  shutil.copy2(Path(config["limits"]["path"]) / "nodes.json", folder)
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
  parser.add_argument("--disable_plotting", action="store_true")
  args = parser.parse_args()
  run(load_configuration(args.config), 0, disable_plotting=args.disable_plotting)
