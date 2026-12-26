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
  "hierarchical",
  "hierarchical-one-shot",
  "hierarchical-one-shot-detailed",
  "hierarchical-madea",
  "hierarchical-madea-detailed",
  "hierarchical-madea-cycles",
  "hierarchical-madea-cycles-detailed",
  "hierarchical-madea-legacy",
  "hierarchical-MAFW",
  "hierarchical-one-shot-pg",
  "hierarchical-madea-pg",
  "hierarchical-MAFW-PG",
}


def test_paper_registry_and_aliases():
  assert set(METHODS) == NAMES
  assert ALIASES == {
    "hierarchical-madea-level-cycles": "hierarchical-madea",
    "hierarchical-madea-level-cycles-pg": "hierarchical-madea-pg",
    "hierarchical-frank-wolfe": "hierarchical-MAFW",
    "hierarchical-frank-wolfe-pg": "hierarchical-MAFW-PG",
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
  before = deepcopy(config)
  assert "hierarchy_policy" not in config
  folder = Path(run(name, config, parallelism=0, log_on_file=True, disable_plotting=True))
  assert calls and set(calls) == {config["hierarchy_eta"]}
  assert config == before
  saved = json.loads((folder / "config.json").read_text())
  assert saved["hierarchy_method"] == name
  assert saved["hierarchy_policy"] == "manuscript"
  assert folder.parent.name == name
  assert (folder / "obj.csv").is_file() and (folder / "LSPc_solution.csv").is_file()
  assert (folder / "refinement.csv").is_file() == name.lower().endswith("-pg")


def test_registered_callable_always_records_paper_mode(tmp_path):
  config = json.loads((ROOT / "example.json").read_text())
  config["limits"]["path"] = str(ROOT.parent / config["limits"]["path"])
  config.update(base_solution_folder=str(tmp_path), hierarchy_policy="legacy")
  folder = Path(METHODS["hierarchical-madea"](config, 0))
  settings = json.loads((folder / "config.json").read_text())
  assert settings["hierarchy_policy"] == "manuscript"
  assert folder.parent.name == settings["hierarchy_method"] == "hierarchical-madea"
  assert config["hierarchy_policy"] == "legacy"
