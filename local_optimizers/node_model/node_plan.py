"""Questions to one node: ``nanofaas-sim node-plan``, one process per question.

The command remembers nothing, so the state of the node goes with every question. It
answers about one node only: no part of an algorithm decides looking at all of them.
"""
from __future__ import annotations

import json
import subprocess

from local_optimizers.node_model.instance import SETTINGS
from local_optimizers.node_model.optimizer import Call


def node_plan(command: str, nodes: dict) -> Call:
  """Asks the simulator at ``command`` about the nodes of a ``nodes.json`` document."""
  def call(n: int, terms: dict, step: dict, state: dict | None) -> dict:
    document = {
      "settings": {**SETTINGS, **nodes.get("settings", {})},
      "node": {k: v for k, v in nodes["nodes"][n].items() if k not in ("neighbours", "load")},
      "functions": {
        name: {**{k: v for k, v in nodes["functions"][name].items() if k != "beta"}, **values}
        for name, values in terms.items()
      },
      "step": step,
    }
    if state is not None:
      document["state"] = state
    try:
      answer = subprocess.run(
        [command, "node-plan", "/dev/stdin"], input=json.dumps(document), capture_output=True, text=True,
      )
    except OSError as error:
      raise RuntimeError(
        f"cannot run the simulator '{command}' ({error}): build nanofaas-sim and give its path in "
        "solver_options.node_model.command"
      ) from error
    where = f"node {n}, step {next(iter(step))}"
    if answer.returncode != 0:
      raise RuntimeError(f"{where}: {answer.stderr.strip() or f'exit status {answer.returncode}'}")
    try:
      return json.loads(answer.stdout)
    except json.JSONDecodeError as error:
      raise RuntimeError(f"{where}: '{command}' answered {answer.stdout[:200]!r}") from error
  return call
