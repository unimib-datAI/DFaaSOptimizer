"""Instances with real nodes: ``nodes.json`` and, from it, the data every method reads.

  python -m local_optimizers.node_model.instance FOLDER    # after writing or changing FOLDER/nodes.json

The other methods know replicas with a linear capacity: here one of theirs is a container
that serves one request at a time, on the share of the memory that may be assigned.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path

import networkx as nx

from remote_experiments.instances import PAYLOAD_FILES
from utils.common import delete_tuples

SETTINGS = {"quota_step": 0.2, "cpu_share": 0.8, "ram_share": 0.8, "flow_step": 0.1, "max_concurrency": 8}
MARGIN_BYTES = 8 << 20


def _sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def load_nodes(folder: str | Path) -> dict:
  """``nodes.json`` of an instance, if the other files were written from it."""
  path, metadata = Path(folder) / "nodes.json", Path(folder) / "metadata.json"
  if not path.is_file():
    raise ValueError(f"missing instance file: {path} (the node model needs the real nodes)")
  files = json.loads(metadata.read_text())["files"] if metadata.is_file() else {}
  if files.get("nodes.json") != _sha256(path):
    raise ValueError(f"{path} changed: write the other files again with "
                     f"'python -m local_optimizers.node_model.instance {folder}'")
  return json.loads(path.read_text())


def _check(nodes: dict) -> None:
  """Mistakes that would silently give another problem; the simulator checks the other values."""
  unknown = nodes.keys() - {"settings", "check", "functions", "nodes"}
  if unknown:
    raise ValueError(f"nodes.json: unknown name: {', '.join(sorted(unknown))}")
  machines = nodes["nodes"]
  steps = [len(loads) for loads in machines[0]["load"].values()][:1]
  for n, machine in enumerate(machines):
    if not set(machine["neighbours"]) <= set(range(len(machines))) - {n}:
      raise ValueError(f"nodes.json, node {n}: neighbours must be numbers of other nodes, "
                       f"from 0 to {len(machines) - 1}")
    load = machine["load"]
    if load.keys() != nodes["functions"].keys() or any([len(rates)] != steps for rates in load.values()):
      raise ValueError(f"nodes.json, node {n}: load needs every function, all with the same steps")


def base_data(nodes: dict) -> dict:
  """The instance as the linear models see it."""
  settings = {**SETTINGS, **nodes.get("settings", {})}
  functions, machines = list(nodes["functions"].values()), nodes["nodes"]
  N, F = range(len(machines)), range(len(functions))

  def replica_mb(memory: dict) -> int:
    used = memory["base_bytes"] + memory["job_peak_bytes"] + memory.get("margin_bytes", MARGIN_BYTES)
    return ceil(used / 1e6)

  def per_node(name: str) -> dict:
    return {(n + 1, f + 1): float(functions[f][name]) for n in N for f in F}

  linked = {(n, m): int(m != n and m in machines[n]["neighbours"]) for n in N for m in N}
  return {None: {
    "Nn": {None: len(machines)}, "Nf": {None: len(functions)},
    "demand": {
      (n + 1, f + 1): sum(functions[f]["cost_s"]) / len(functions[f]["cost_s"])
      / machines[n].get("speed", 1.0) * settings["flow_step"] for n in N for f in F
    },
    "max_utilization": {f + 1: settings["cpu_share"] for f in F},
    "memory_requirement": {f + 1: replica_mb(functions[f]["memory"]) for f in F},
    "memory_capacity": {n + 1: int(machines[n]["ram_bytes"] * settings["ram_share"] / 1e6) for n in N},
    "neighborhood": {(n + 1, m + 1): value for (n, m), value in linked.items()},
    "alpha": per_node("alpha"), "gamma": per_node("gamma"), "delta": per_node("beta"),
    "beta": {(n + 1, m + 1, f + 1): float(functions[f]["beta"]) for n in N for m in N for f in F},
  }}


def write_instance(folder: str | Path, nodes: dict | None = None) -> Path:
  """Writes a complete instance. Without ``nodes`` it starts from ``nodes.json`` in the folder."""
  folder = Path(folder)
  folder.mkdir(parents=True, exist_ok=True)
  if nodes is not None:
    (folder / "nodes.json").write_text(json.dumps(nodes, indent=2) + "\n")
  nodes = json.loads((folder / "nodes.json").read_text())
  _check(nodes)
  data, machines = base_data(nodes), nodes["nodes"]
  graph = nx.Graph()
  graph.add_nodes_from(range(len(machines)))
  graph.add_edges_from(
    ((n, m) for n, machine in enumerate(machines) for m in machine["neighbours"]), network_latency=1.0)
  loads = {f: {n: machine["load"][name] for n, machine in enumerate(machines)}
           for f, name in enumerate(nodes["functions"])}
  contents = {
    "base_instance_data.json": delete_tuples(data),
    "load_limits.json": {f: dict.fromkeys(by_node) for f, by_node in loads.items()},
    "input_requests_traces.json": loads,
    "graph.json": nx.node_link_data(graph, edges="edges"),
  }
  for name in PAYLOAD_FILES:
    (folder / name).write_text(json.dumps(contents[name], indent=1) + "\n")
  files = {name: _sha256(folder / name) for name in (*PAYLOAD_FILES, "nodes.json")}
  (folder / "metadata.json").write_text(json.dumps(
    {"schema_version": 1, "suite": "node-model", "files": files}, indent=1) + "\n")
  return folder


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("folder", help="folder with nodes.json")
  write_instance(parser.parse_args().folder)
