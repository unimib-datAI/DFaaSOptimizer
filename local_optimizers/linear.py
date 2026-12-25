"""The local problems of the project: a replica serves ``max_utilization / demand`` requests."""
from __future__ import annotations

from copy import deepcopy

from models.sp import LSP, LSPr_x
from run_faasmacro import cache_fixed_welfare, combine_solutions, compute_social_welfare, solve_subproblem
from run_faasmadea import compute_residual_capacity, start_additional_replicas
from utils import run_log, step_time

log = run_log.logger(__name__)


class Linear:
  """``problem`` makes the plan of each node; ``grow`` is the rule that adds replicas."""

  def __init__(self, problem=LSP, grow=start_additional_replicas):
    self._problem, self._add_replicas = problem(), grow
    self.name = self._problem.name

  def plan(self, ctx, data):
    self.data, x, _, _, omega, r, rho, _, cost, condition, runtime = solve_subproblem(
      deepcopy(data), ctx.agents, self._problem, ctx.solver_name, ctx.general_options, ctx.parallelism)
    restricted = LSPr_x()
    self._welfare = cache_fixed_welfare(lambda y, sold: compute_social_welfare(
      restricted, self.data, ctx.agents, ctx.solver_name, ctx.general_options, y, sold, ctx.parallelism, x))
    with step_time.untimed():
      log.debug("    sp: DONE  (%s; obj = %s; runtime = %s)", condition["tot"], cost["tot"], runtime["tot"])
    return x, omega, r, rho

  def capacity(self, x, y, r):
    return compute_residual_capacity(x, y, r, self.data)

  def accept(self, requests, spare, y, first=None):
    # replicas of different functions share no CPU here: the capacity announced is the real one
    return requests, spare

  def settle(self, x, y):
    (*_, r, rho), cost, condition, runtime = self._welfare(y, y.sum(axis=1))
    with step_time.untimed():
      log.debug("        solve 'restricted problem': DONE (%s; obj: %s; runtime = %s)", condition, cost, runtime)
    return r, rho, cost

  def grow(self, requests, r, rho):
    return self._add_replicas(requests, r, self.data, rho)

  def solution(self, x, y, r, rho):
    Nn, Nf = x.shape
    return combine_solutions(
      Nn, Nf, self.data, self.data[None]["incoming_load"], x, r, rho, None, y, None, None, None, None)
