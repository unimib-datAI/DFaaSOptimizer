"""The local problems of the project: a replica serves ``max_utilization / demand`` requests."""
from __future__ import annotations

from copy import deepcopy

from models.sp import LSP, LSPr_x
from run_faasmacro import cache_fixed_welfare, combine_solutions, compute_social_welfare, solve_subproblem
from run_faasmadea import compute_residual_capacity, start_additional_replicas
from utils import run_log, step_time

log = run_log.logger(__name__)


class Linear:
  """``problem`` makes the plan of each node, ``grow`` is the rule that adds replicas, ``restricted``
  the problem of each round: the replicas (``LSPr_x``), or also the traffic a node keeps (``LSPr``).
  ``respond`` is the rule by which one node decides again (best response, potential games)."""

  accept_grows = False

  def __init__(self, problem=LSP, grow=start_additional_replicas, restricted=LSPr_x, respond=None):
    self._problem, self._add_replicas, self._restricted, self._decide_again = problem(), grow, restricted, respond
    self.name = self._problem.name

  def plan(self, ctx, data):
    self._ctx = ctx
    return self._plan(deepcopy(data))

  def plan_again(self, prices):
    return self._plan(self.data, detailed_pi=prices)

  def _plan(self, data, **prices):
    ctx = self._ctx
    data, x, _, _, omega, r, rho, _, cost, condition, runtime = solve_subproblem(
      data, ctx.agents, self._problem, ctx.solver_name, ctx.general_options, ctx.parallelism, **prices)
    self.start(data, x, ctx.agents, ctx.solver_name, ctx.general_options, ctx.parallelism)
    with step_time.untimed():
      log.debug("    sp: DONE  (%s; obj = %s; runtime = %s)", condition["tot"], cost["tot"], runtime["tot"])
    return x, omega, r, rho

  def start(self, data, x, agents, solver_name, options, parallelism):
    """The rounds after a plan, also one made elsewhere: ``x`` is the traffic each node keeps."""
    self.data, self._solver = data, (solver_name, options, parallelism)
    restricted = self._restricted()
    self._keeps = isinstance(restricted, LSPr_x)
    fixed = (x,) if self._keeps else ()

    def welfare(y, sold):
      return compute_social_welfare(restricted, data, agents, solver_name, options, y, sold, parallelism, *fixed)

    # with LSPr GCAA and diffusion solve every round, also if nothing was sold: their measured times count it
    self._welfare = cache_fixed_welfare(welfare) if self._keeps else welfare

  def capacity(self, x, y, r):
    return compute_residual_capacity(x, y, r, self.data)

  def respond(self, node, most, x, y, r):
    return self._decide_again(node, most, y, self.data, *self._solver)

  def withdraw(self, y):
    pass  # the other questions say again what is agreed

  def accept(self, requests, spare, y, first=None):
    # replicas of different functions share no CPU here: the capacity announced is the real one
    return requests, spare

  def settle(self, x, y):
    (kept, *_, r, rho), cost, condition, runtime = self._welfare(y, y.sum(axis=1))
    with step_time.untimed():
      log.debug("        solve 'restricted problem': DONE (%s; obj: %s; runtime = %s)", condition, cost, runtime)
    return x if self._keeps else kept, r, rho, cost

  def grow(self, requests, r, rho):
    return self._add_replicas(requests, r, self.data, rho)

  def solution(self, x, y, r, rho):
    Nn, Nf = x.shape
    return combine_solutions(
      Nn, Nf, self.data, self.data[None]["incoming_load"], x, r, rho, None, y, None, None, None, None)
