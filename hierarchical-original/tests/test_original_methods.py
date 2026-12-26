"""Exercise the stand-alone method registry on the bundled 30-node instance."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from hierarchical_original import ALIASES, METHODS, run
from hierarchical_original.engine import _ManuscriptAuction

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
  "hierarchical-original",
  "hierarchical-original-one-shot",
  "hierarchical-original-one-shot-detailed",
  "hierarchical-original-madea",
  "hierarchical-original-madea-detailed",
  "hierarchical-original-madea-cycles",
  "hierarchical-original-madea-cycles-detailed",
  "hierarchical-original-madea-legacy",
  "hierarchical-original-MAFW",
  "hierarchical-original-one-shot-pg",
  "hierarchical-original-madea-pg",
  "hierarchical-original-MAFW-PG",
}


def test_paper_registry_and_aliases():
  from methods import HARMONIZED, SEQUENTIAL_METHODS

  assert set(METHODS) == NAMES
  assert (set(METHODS) | set(ALIASES)).isdisjoint(set(HARMONIZED) | set(SEQUENTIAL_METHODS))
  assert ALIASES == {
    "hierarchical-original-madea-level-cycles": "hierarchical-original-madea",
    "hierarchical-original-madea-level-cycles-pg": "hierarchical-original-madea-pg",
    "hierarchical-original-frank-wolfe": "hierarchical-original-MAFW",
    "hierarchical-original-frank-wolfe-pg": "hierarchical-original-MAFW-PG",
  }
  assert set(ALIASES.values()) <= NAMES


def test_cli_lists_all_canonical_methods_from_another_directory(tmp_path):
  listing = subprocess.check_output(
    [sys.executable, str(ROOT / "run.py"), "--list"], cwd=tmp_path, text=True
  )
  assert set(listing.splitlines()) == NAMES


@pytest.mark.parametrize("name", sorted(NAMES))
def test_each_method_reaches_the_paper_auction(name, tmp_path, monkeypatch):
  calls = []
  original = _ManuscriptAuction.run

  def observe(self, *args, **kwargs):
    calls.append(self.eta)
    return original(self, *args, **kwargs)

  monkeypatch.setattr(_ManuscriptAuction, "run", observe)
  config = json.loads((ROOT / "example.json").read_text())
  config["limits"]["path"] = str(ROOT.parent / config["limits"]["path"])
  config["base_solution_folder"] = str(tmp_path)
  config["communication_metrics"] = name.endswith("-detailed")
  before = deepcopy(config)
  assert "hierarchy_policy" not in config
  folder = Path(run(name, config, parallelism=0, log_on_file=True, disable_plotting=True))
  assert calls and set(calls) == {config["hierarchy_eta"]}
  assert config == before
  saved = json.loads((folder / "config.json").read_text())
  assert saved["hierarchy_method"] == saved["algorithm"] == name
  assert (folder / "obj.csv").read_text().splitlines()[0] == name
  if config["communication_metrics"]:
    assert saved["local_reference"] == "LSP_detailed"
    metrics = json.loads((folder / "communication.json").read_text())
    assert metrics["complete"] and metrics["method"] == name
  assert saved["hierarchy_policy"] == "manuscript"
  assert folder.parent.name == name
  assert (folder / "obj.csv").is_file() and (folder / "LSPc_solution.csv").is_file()
  assert (folder / "refinement.csv").is_file() == name.lower().endswith("-pg")


def test_registered_callable_always_records_paper_mode(tmp_path):
  config = json.loads((ROOT / "example.json").read_text())
  config["limits"]["path"] = str(ROOT.parent / config["limits"]["path"])
  config.update(base_solution_folder=str(tmp_path), hierarchy_policy="legacy")
  folder = Path(METHODS["hierarchical-original-madea"](config, 0))
  settings = json.loads((folder / "config.json").read_text())
  assert settings["hierarchy_policy"] == "manuscript"
  assert folder.parent.name == settings["hierarchy_method"] == "hierarchical-original-madea"
  assert config["hierarchy_policy"] == "legacy"
