"""Run one or more original Section IV.B algorithms from a DFaaSOptimizer checkout."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from hierarchical_original import ALIASES, METHODS, run  # noqa: E402


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  selection = parser.add_mutually_exclusive_group(required=True)
  selection.add_argument("--list", action="store_true", help="List distinct method names")
  selection.add_argument("--all", action="store_true", help="Run each compatible method once")
  selection.add_argument("-m", "--method", "--methods", nargs="+", choices=[*METHODS, *ALIASES])
  parser.add_argument("-c", "--config", type=Path, default=HERE / "example.json")
  parser.add_argument("-j", "--parallelism", type=int, default=0)
  parser.add_argument("--output", type=Path, help="Override the result directory")
  parser.add_argument("--plot", action="store_true", help="Generate plots in addition to CSVs")
  parser.add_argument("--node-model", action="store_true", help="Use the nanoFaaS node simulator")
  args = parser.parse_args()
  if args.list:
    print(*METHODS, sep="\n")
    return

  config = json.loads(args.config.read_text())
  if args.config.resolve() == HERE / "example.json":
    config["limits"]["path"] = str(REPO / config["limits"]["path"])
    config["base_solution_folder"] = str(REPO / config["base_solution_folder"])
  if args.output is not None:
    config["base_solution_folder"] = str(args.output.resolve())
  names = list(METHODS) if args.all else list(dict.fromkeys(ALIASES.get(n, n) for n in args.method))
  if args.node_model:
    if args.all:
      names = [name for name in names if not name.endswith("-detailed")]
    elif any(name.endswith("-detailed") for name in names):
      parser.error("The node model and LSP_detailed each provide the local plan. Choose one.")
    from local_optimizers.node_model import runner

  for name in names:
    algorithm = partial(run, name)
    if args.node_model:
      algorithm = partial(runner.run, algorithm=algorithm)
    folder = algorithm(config, args.parallelism, log_on_file=True, disable_plotting=not args.plot)
    print(name, folder, sep="\t", flush=True)


if __name__ == "__main__":
  main()
