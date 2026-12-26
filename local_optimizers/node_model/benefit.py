"""Value of the plans with and without neighbours, and of the plans of the same algorithm with
its linear local optimizer, all measured by the simulator of the node.

  python -m local_optimizers.node_model.benefit --command /path/to/nanofaas-sim \\
    [--algorithm one-shot] [--cases 20] [--jobs 5]

``seconds`` is the time of the auction if the nodes worked in parallel: measure it with ``--jobs 1``.

Five nodes linked as in the nanoFaaS Multipass campaign, functions with random profiles, two kinds
of load: random, or two nodes overloaded and the others almost idle.
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import repeat
from math import exp, log
from pathlib import Path
from subprocess import run as run_process
from typing import Callable

import numpy as np
import pandas as pd

import decentralized_auction
import decentralized_gcaa
import decentralized_greedy_rr
from local_optimizers.node_model import runner
from local_optimizers.node_model.instance import load_nodes, write_instance

LINKS = [[1, 2], [0, 2], [0, 1, 3, 4], [2, 4], [2, 3]]
ROWS = [(5, "random"), (10, "random"), (5, "overloaded"), (10, "overloaded")]
LINEAR = {
  "one-shot": partial(decentralized_auction.run, detailed_init=True),
  "greedy-rr": decentralized_greedy_rr.run,
  "gcaa": decentralized_gcaa.run,
  "hierarchical-one-shot": partial(runner.ALGORITHMS["hierarchical-one-shot"], detailed_init=True),
}
EXAMPLE = Path(__file__).parent / "example" / "config.json"


def random_federation(seed: int, count: int, load: str) -> dict:
  """Nodes from 1 to 8 CPUs; functions of 0.02-0.35 CPU-seconds and 5-60 MB per request."""
  pick = random.Random(f"{seed}-{count}-{load}")
  functions = {f"f{f:02}": {
    "cost_s": [exp(pick.uniform(log(0.02), log(0.35)))], "handoff_s": 0.0015,
    "shared_core_slowdown": pick.uniform(1.0, 2.5),
    "memory": {"base_bytes": int(pick.uniform(5e6, 30e6)),
               "job_bytes": (peak := int(pick.uniform(5e6, 60e6))), "job_peak_bytes": peak},
    "p95_max_s": 1.0, "queued_max": 2.0, "alpha": 1.0, "beta": 0.9, "gamma": 0.1, "lost": 1.0,
  } for f in range(count)}
  # half to one and a half times the memory of every function with three requests in parallel
  every = sum(f["memory"]["base_bytes"] + 8e6 + 3 * f["memory"]["job_peak_bytes"] for f in functions.values())
  nodes = []
  for n, links in enumerate(LINKS):
    cpus, cores = pick.choice([(1, 1), (2, 1), (2, 2), (4, 2), (8, 4)])
    speed = pick.uniform(0.8, 1.3)
    if load == "random":
      level = pick.uniform(0.2, 1.4)
    else:
      level = pick.uniform(1.5, 3.0) if n < 2 else pick.uniform(0.05, 0.4)
    weights = [pick.uniform(0.1, 1.0) for _ in functions]
    rates = [w / sum(weights) * level * cores * speed / f["cost_s"][0]
             for w, f in zip(weights, functions.values())]
    nodes.append({
      "cpus": cpus, "physical_cores": cores, "speed": speed, "queue_limit": 200, "deadline_s": 2.0,
      "ram_bytes": int(every * pick.uniform(0.5, 1.5)), "neighbours": links,
      "load": {name: [max(1, round(rate / 0.1))] for name, rate in zip(functions, rates)},
    })
  return {"check": {"duration_s": 1200, "seed": 3}, "functions": functions, "nodes": nodes}


def _run(method: Callable, nodes: dict, command: str, folder: Path) -> Path:
  config = json.loads(EXAMPLE.read_text())
  config.update(base_solution_folder=str(folder / "out"), max_steps=1, max_run_time=1, verbose=0)
  config["limits"]["path"] = str(write_instance(folder / "instance", nodes))
  config["solver_options"]["node_model"]["command"] = command
  return Path(method(config, 0, log_on_file=True, disable_plotting=True))


def _linear(nodes: dict, folder: Path, command: str) -> dict:
  """The plan of the linear model on the simulator: its replicas become the places of one
  container, with a CPU for each replica up to those of the node."""
  machines, names = nodes["nodes"], list(nodes["functions"])
  replicas = pd.read_csv(folder / "LSPc_replicas.csv").iloc[0]
  local = pd.read_csv(folder / "LSPc_solution.csv").iloc[0]
  sent = pd.read_csv(folder / "LSPc_detailed_fwd_solution.csv").iloc[0]
  N, F = range(len(machines)), range(len(names))
  x = np.array([[local[f"n{n}_f{f}_loc"] for f in F] for n in N])
  y = np.array([[[sent[f"n{n}_f{f}_n{m}_tot"] if m != n else 0.0 for f in F] for m in N] for n in N])
  lost, over = np.zeros(x.shape), 0
  p95 = 0.0
  traffic = x + y.sum(axis=0)
  for n in N:
    on = [f for f in F if traffic[n, f] > 0]
    if not on:
      continue
    places = {names[f]: int(min(replicas[f"n{n}_f{f}"], 256)) for f in on}
    keep = ("cost_s", "handoff_s", "shared_core_slowdown", "memory")
    document = {
      "node": {k: v for k, v in machines[n].items() if k not in ("neighbours", "load", "ram_bytes")},
      "functions": {names[f]: {**{k: nodes["functions"][names[f]][k] for k in keep},
                               "quota": min(places[names[f]], machines[n]["cpus"])} for f in on},
      "concurrency": places,
      "load": {"rates": {names[f]: traffic[n, f] / 10 for f in on}, "duration_s": 1200, "seed": 3 + n},
    }
    answer = run_process([command, "node", "/dev/stdin"], input=json.dumps(document), check=True,
                         capture_output=True, text=True)
    for f in on:
      seen = json.loads(answer.stdout)["functions"][names[f]]
      lost[n, f] = seen["rejected"]
      p95 = max(p95, seen["response_p95_s"])
      over += _far_over(seen, nodes["functions"][names[f]])
  load = np.array([[m["load"][name][0] for name in names] for m in machines])
  z = load - x - y.sum(axis=1)
  value = x * (1 - 2 * lost) - 0.1 * z + (y * (0.9 - 1.9 * lost)[None]).sum(axis=1)
  return {"value": float((value / load).mean()), "per_request": float(value.sum() / load.sum()),
          "lost": float((traffic * lost).sum() / load.sum()),
          "over": over / (traffic > 0).sum(), "p95": p95}


def _far_over(seen: dict, limits: dict) -> bool:
  return seen["response_p95_s"] > 1.1 * limits["p95_max_s"] or seen["queued"] > 1.1 * limits["queued_max"]


def _measured(folder: Path) -> dict:
  nodes, (step,) = load_nodes(folder), json.loads((folder / "node_model.json").read_text())
  used = [(function, nodes["functions"][name]) for functions in step["nodes"]
          for name, function in functions.items() if "simulated" in function]
  served = [f["kept"] + f["bought"] for f, _ in used]
  lost = sum(rate * f["simulated"]["rejected"] for rate, (f, _) in zip(served, used))
  total = sum(sum(steps) for machine in nodes["nodes"] for steps in machine["load"].values()) / 10
  return {
    "value": step["value"]["simulated"], "expected": step["value"]["predicted"],
    "per_request": step["value_per_request"]["simulated"], **step["traffic"],
    "lost": lost / total, "over": np.mean([_far_over(f["simulated"], limits) for f, limits in used]),
    "p95": max(f["simulated"]["response_p95_s"] for f, _ in used), "rounds": step["rounds"],
    "seconds": pd.read_csv(folder / "runtime.csv")["algorithm_s"].iloc[0],
  }


def case(seed: int, count: int, load: str, command: str, algorithm: str) -> dict:
  node_model = partial(runner.run, algorithm=runner.ALGORITHMS[algorithm])
  nodes = random_federation(seed, count, load)
  separated = {**nodes, "nodes": [{**machine, "neighbours": []} for machine in nodes["nodes"]]}
  with tempfile.TemporaryDirectory() as folder:
    runs = {}
    for name, method, federation in [
      ("with_neighbours", node_model, nodes), ("alone", node_model, separated),
      ("linear", LINEAR[algorithm], nodes),
    ]:
      runs[name] = _run(method, federation, command, Path(folder) / name)
    alone = _measured(runs["alone"])
    return {**_measured(runs["with_neighbours"]),
            "alone": alone["value"], "alone_per_request": alone["per_request"],
            **{f"linear_{k}": v for k, v in _linear(nodes, runs["linear"], command).items()}}


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--command", default="nanofaas-sim")
  parser.add_argument("--algorithm", choices=LINEAR, default="one-shot")
  parser.add_argument("--cases", type=int, default=20)
  parser.add_argument("--jobs", type=int, default=5)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    for count, load in ROWS:
      results = pd.DataFrame(
        pool.map(case, range(args.cases), repeat(count), repeat(load), repeat(args.command),
                 repeat(args.algorithm)))
      summary = {name: results[name].max() if name.endswith("p95") else results[name].mean() for name in results}
      worse = int((results["value"] < results["alone"] - 1e-9).sum())
      print(f"{count} functions, {load}: " + ", ".join(f"{k} {v:.4f}" for k, v in summary.items())
            + f", cases worse than alone {worse}", flush=True)
