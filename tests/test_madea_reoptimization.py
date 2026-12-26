import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo
import pytest

import run_faasmadea as madea
from local_optimizers import linear


@pytest.mark.parametrize("optimal", [True, False])
def test_identical_flows_reuse_only_optimal_reoptimization(tmp_path, monkeypatch, optimal):
  if not pyo.SolverFactory("glpk").available(exception_flag=False):
    pytest.skip("GLPK needed for the real MADEA cycle")
  config = json.loads((Path(__file__).resolve().parents[1] /
                       "config_files/hierarchical_madea_cycles.json").read_text())
  config.update(base_solution_folder=str(tmp_path), solver_name="glpk", max_run_time=0)
  config["solver_options"]["general"] = {"TimeLimit": 120, "mipgap": 1e-5}
  flows, auctions = [], []
  real_welfare, real_evaluate = linear.compute_social_welfare, madea.evaluate_bids

  def welfare(*args, **kwargs):
    flows.append(args[5].copy())
    solution, objective, condition, runtime = real_welfare(*args, **kwargs)
    return solution, objective, condition if optimal else "maxTimeLimit", runtime

  def evaluate(*args, **kwargs):
    auctions.append(1)
    # Force one unchanged round independently of the bidding trajectory.
    if len(auctions) == 2:
      return np.zeros_like(args[3]), args[5], np.zeros_like(args[6]), 0
    return real_evaluate(*args, **kwargs)

  monkeypatch.setattr(linear, "compute_social_welfare", welfare)
  monkeypatch.setattr(madea, "evaluate_bids", evaluate)
  folder = madea.run(config, parallelism=0, log_on_file=True, disable_plotting=True)

  assert len(flows) > 1  # Changed assignments must still be reoptimized.
  if optimal:
    assert len(flows) < len(auctions)
    assert all(not np.array_equal(a, b) for a, b in zip(flows, flows[1:]))
  else:
    assert len(flows) == len(auctions)
    assert any(np.array_equal(a, b) for a, b in zip(flows, flows[1:]))
  objective = pd.read_csv(Path(folder) / "obj.csv")["FaaS-MADeA"].iloc[0]
  assert objective >= 150.5905885342843 - 1e-6
