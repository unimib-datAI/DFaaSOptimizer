"""Method names select level one, the number of rounds and the optional PG pass."""

from copy import deepcopy
from functools import partial
from pathlib import Path

from local_optimizers import LocalOptimizer

from . import cycles, frank_wolfe, madea, one_shot
from .engine import IterativeHierarchicalAuctionEngine

_iterative_one_shot = partial(one_shot.run, engine_class=IterativeHierarchicalAuctionEngine)
_level_cycles = partial(
  cycles._run,
  engine_class=IterativeHierarchicalAuctionEngine,
  name="hierarchical-madea",
  result_name="HierarchicalMADeALevelCycles",
)

_RUNNERS = {
  "hierarchical": one_shot.run,
  "hierarchical-one-shot": _iterative_one_shot,
  "hierarchical-one-shot-detailed": partial(_iterative_one_shot, detailed_init=True),
  "hierarchical-one-shot-pg": partial(_iterative_one_shot, refine_welfare=True),
  "hierarchical-madea-legacy": madea.run,
  "hierarchical-madea-cycles": cycles.run,
  "hierarchical-madea-cycles-detailed": partial(cycles.run, detailed_init=True),
  "hierarchical-madea": _level_cycles,
  "hierarchical-madea-detailed": partial(
    _level_cycles, detailed_init=True, result_name="hierarchical-madea-detailed"
  ),
  "hierarchical-madea-pg": partial(
    _level_cycles,
    refine_welfare=True,
    name="hierarchical-madea-pg",
    result_name="HierarchicalMADeALevelCyclesPG",
  ),
  "hierarchical-MAFW": frank_wolfe.run,
  "hierarchical-MAFW-PG": partial(frank_wolfe.run, refine_welfare=True),
}

ALIASES = {
  "hierarchical-madea-level-cycles": "hierarchical-madea",
  "hierarchical-madea-level-cycles-pg": "hierarchical-madea-pg",
  "hierarchical-frank-wolfe": "hierarchical-MAFW",
  "hierarchical-frank-wolfe-pg": "hierarchical-MAFW-PG",
}


def run(
  name: str,
  config: dict,
  parallelism: int = 0,
  log_on_file: bool = False,
  disable_plotting: bool = True,
  *,
  local_optimizer: LocalOptimizer | None = None,
) -> str:
  """Run a paper method and store its identity with the result, preserving the input."""
  method = ALIASES.get(name, name)
  if method not in _RUNNERS:
    raise ValueError(f"Unknown hierarchical method {name!r}")
  settings = deepcopy(config)
  settings.update(hierarchy_policy="manuscript", hierarchy_method=method, algorithm=method)
  settings["base_solution_folder"] = str(Path(settings["base_solution_folder"]) / method)
  if method == "hierarchical-one-shot-pg":
    options = settings.setdefault("solver_options", {}).setdefault("madea_pg", {})
    if not {"time_limit", "time_limit_per_node"}.intersection(options):
      options["time_limit_per_node"] = 0.25
  return _RUNNERS[method](
    settings, parallelism, log_on_file, disable_plotting, local_optimizer=local_optimizer
  )


# Keep the standard DFaaSOptimizer signature for callers that iterate over methods.
METHODS = {name: partial(run, name) for name in _RUNNERS}
