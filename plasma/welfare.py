"""PLASMA-Welfare: local replica decisions with reserved marginal-value offers.

The engine transports messages and serializes transactions. Nodes never read
another node's state or a global objective. Reliable atomic commit is a simulator
assumption, not a crash-tolerant distributed transaction implementation.
"""
from contextlib import contextmanager, ExitStack
from copy import copy
from dataclasses import dataclass
from math import isfinite
from numbers import Integral
import multiprocessing as mp

import numpy as np

from plasma.core.protocol import HeartbeatCache
from plasma.core.sbm import minimize_replica_costs
from plasma.core.types import Heartbeat
from plasma.engine import PlasmaEngine, StepResult
from run_faasmacro import parallel_solver_run, parallel_solver_session, _available_cpu_count
from utils import step_time


@dataclass(frozen=True)
class WelfareOptions:
  W: float = 1.
  rounds_per_step: int = 20
  epsilon: float = 1e-6
  hb_latency_rounds: int = 1
  hb_loss: float = 0.
  staleness_rounds: int = 3

  @classmethod
  def from_config(cls, config):
    return cls(**config.get('solver_options', {}).get('plasma_welfare', {}))

  def __post_init__(self):
    for name in ('W', 'epsilon'):
      value = getattr(self, name)
      if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError(f'plasma_welfare.{name} must be finite and positive')
    for name, minimum in (('rounds_per_step', 1), ('hb_latency_rounds', 0), ('staleness_rounds', 0)):
      value = getattr(self, name)
      if type(value) is not int or value < minimum:
        raise ValueError(f'Invalid plasma_welfare.{name}')
    if self.hb_latency_rounds > self.staleness_rounds:
      raise ValueError('Heartbeat latency exceeds staleness limit')
    if isinstance(self.hb_loss, bool) or not isinstance(self.hb_loss, (int, float)) or not 0 <= self.hb_loss <= 1:
      raise ValueError('plasma_welfare.hb_loss must be in [0, 1]')


@dataclass(frozen=True)
class Offer:
  function: int
  local: bool
  quantity: int
  gain: float


@dataclass(frozen=True)
class Reservation:
  sender: int
  receiver: int
  epoch: int
  serial: int
  items: tuple[Offer, ...]


@dataclass
class Plan:
  r: np.ndarray
  x: np.ndarray
  accepted: tuple[tuple[int, ...], ...]
  gain: float


@dataclass(frozen=True)
class PreparedWelfarePlan:
  costs: list
  memory: np.ndarray
  ram_cap: float
  allocations: list
  gain_local: np.ndarray
  reservations: object


class WelfareNode:
  def __init__(self, params, opts: WelfareOptions, rng):
    self.params, self.opts, self.rng = params, opts, rng
    self.Nf = len(params.alpha)
    self.alive = True
    self.cache = HeartbeatCache()
    self.epoch = -1
    self._seq = 0
    self.reservation = None
    self.r = np.zeros(self.Nf, dtype=int)

  def init_replicas(self):
    # Placement requires this window's own demand, supplied by start_window.
    self.r[:] = 0

  def start_window(self, arrivals, epoch, *, initialize=True):
    values = np.asarray(arrivals)
    if (values.shape != (self.Nf,) or not np.isfinite(values).all()
        or (values < 0).any() or not np.equal(values, np.floor(values)).all()):
      raise ValueError('Arrivals must be a finite nonnegative integer vector')
    self.epoch = epoch
    self.reservation = None
    self.load = values.astype(int)
    self.x = np.zeros(self.Nf, dtype=int)
    self.z = self.load.copy()
    self.y = np.zeros((len(self.params.nbrs), self.Nf), dtype=int)
    self.incoming = np.zeros(self.Nf, dtype=int)
    self.r[:] = 0
    if self.alive and initialize:
      plan = self.plan(())
      self.r, self.x = plan.r, plan.x
      self.z = self.load - self.x

  def reserve(self, receiver, epoch):
    if (not self.alive or epoch != self.epoch or receiver not in self.params.nbrs
        or self.reservation is not None):
      return None
    k = self.params.nbrs.index(receiver)
    items = []
    for f in range(self.Nf):
      if self.incoming[f] or not self.load[f]:
        continue
      for local, quantity, gain in (
        (False, self.z[f], self.params.beta[k, f] + self.params.gamma[f]),
        (True, self.x[f], self.params.beta[k, f] - self.params.alpha[f]),
      ):
        if quantity > 0 and gain > 0:
          items.append(Offer(f, local, int(quantity), float(gain / self.load[f])))
    if not items:
      return None
    self._seq += 1
    self.reservation = Reservation(self.params.node_id, receiver, epoch, self._seq, tuple(items))
    return self.reservation

  def prepare(self, receiver, reservation, accepted):
    if (not self.alive or reservation != self.reservation or reservation is None
        or receiver != reservation.receiver or self.epoch != reservation.epoch
        or len(accepted) != len(reservation.items)):
      return False
    for offer, count in zip(reservation.items, accepted):
      available = self.x[offer.function] if offer.local else self.z[offer.function]
      if (isinstance(count, bool) or not isinstance(count, Integral)
          or not 0 <= count <= min(offer.quantity, available)
          or self.incoming[offer.function]):
        return False
    return True

  def commit(self, receiver, reservation, accepted):
    if not self.prepare(receiver, reservation, accepted):
      return False
    k = self.params.nbrs.index(receiver)
    for offer, count in zip(reservation.items, accepted):
      f = offer.function
      (self.x if offer.local else self.z)[f] -= count
      self.y[k, f] += count
      # Release now-idle replicas, retaining all accepted incoming traffic.
      traffic = self.x[f] + self.incoming[f]
      self.r[f] = (int(np.ceil(traffic / (self.params.u_max[f] * self.opts.W) - 1e-12))
                   if traffic else 0)
    self.reservation = None
    return True

  def cancel(self, receiver, reservation):
    if self.reservation == reservation and reservation is not None and reservation.receiver == receiver:
      self.reservation = None
    return True

  def plan(self, reservations):
    """Optimize own RAM using only local state and neighbor offer payloads."""
    prepared=self._prepare_plan(reservations)
    r=minimize_replica_costs(prepared.costs,prepared.memory,prepared.ram_cap)
    return self._finish_plan(prepared,r)

  def _prepare_plan(self,reservations) -> PreparedWelfarePlan:
    if self.reservation is not None:
      raise RuntimeError('A source with locked offers cannot reallocate its traffic')
    gain_local = (self.params.alpha + self.params.gamma) / np.where(self.load > 0, self.load, 1)
    available = self.load - self.y.sum(axis=0)
    outgoing = self.y.sum(axis=0)
    levels, allocations = [], []
    for f in range(self.Nf):
      # Ties prefer own traffic; each segment is a batch, never one item/request.
      segments = [(float(gain_local[f]), -1, -1, int(available[f]))]
      if not outgoing[f]:
        for j, reservation in enumerate(reservations):
          if (reservation.receiver != self.params.node_id or reservation.epoch != self.epoch
              or reservation.sender not in self.params.nbrs):
            raise ValueError('Offer has wrong destination, epoch or neighbor')
          segments.extend((offer.gain, j, k, offer.quantity)
                          for k, offer in enumerate(reservation.items) if offer.function == f)
      segments.sort(key=lambda s: (-s[0], s[1], s[2]))
      max_r = int(self.params.ram_cap // self.params.ram_req[f])
      costs, choices = [], []
      for replicas in range(max_r + 1):
        capacity = int(replicas * self.params.u_max[f] * self.opts.W + 1e-9) - self.incoming[f]
        counts, benefit = [], 0.
        if capacity < 0:
          costs.append(np.inf)
          choices.append(())
          continue
        for gain, j, k, quantity in segments:
          count = min(capacity, quantity) if gain > 0 else 0
          capacity -= count
          benefit += gain * count
          counts.append((j, k, count))
        costs.append(-benefit)
        choices.append(tuple(counts))
      levels.append(np.array(costs))
      allocations.append(choices)
    return PreparedWelfarePlan(levels,self.params.ram_req,self.params.ram_cap,allocations,gain_local,reservations)

  def _finish_plan(self,prepared,r) -> Plan:
    allocations,gain_local,reservations=prepared.allocations,prepared.gain_local,prepared.reservations
    x = np.zeros(self.Nf, dtype=int)
    accepted = [[0] * len(reservation.items) for reservation in reservations]
    for f, replicas in enumerate(r):
      for j, k, count in allocations[f][replicas]:
        if j == -1:
          x[f] = count
        else:
          accepted[j][k] = count
    gain = float(gain_local @ (x - self.x)) + sum(
      offer.gain * count for reservation, counts in zip(reservations, accepted)
      for offer, count in zip(reservation.items, counts)
    )
    return Plan(r, x, tuple(tuple(counts) for counts in accepted), gain)

  @contextmanager
  def offers(self, round_, send):
    """Hold neighbor offers until the local plan is committed or abandoned."""
    reservations = []
    try:
      for neighbor in self.params.nbrs if self.alive else ():
        if self.cache._fresh(neighbor, round_, self.opts.staleness_rounds) is None:
          continue
        offer = send(neighbor, 'reserve', self.epoch)
        if offer is not None:
          reservations.append(offer)
      yield reservations
    finally:
      for reservation in reservations:
        send(reservation.sender, 'cancel', reservation)

  def accept_plan(self, reservations, plan, send):
    if plan.gain <= self.opts.epsilon:
      return False
    # Every quantity is locked before preparing; no traffic has moved yet.
    if not all(send(r.sender, 'prepare', r, counts)
               for r, counts in zip(reservations, plan.accepted)):
      return False
    # ponytail: atomic reliable RPC in this simulator; an asynchronous
    # deployment needs durable prepare/commit and recovery.
    for reservation, counts in zip(reservations, plan.accepted):
      if not send(reservation.sender, 'commit', reservation, counts):
        raise RuntimeError('Atomic commit interrupted after successful prepare')
    self.r, self.x = plan.r, plan.x
    self.z = self.load - self.y.sum(axis=0) - self.x
    for reservation, counts in zip(reservations, plan.accepted):
      for offer, count in zip(reservation.items, counts):
        self.incoming[offer.function] += count
    return True

  def negotiate(self, round_, send):
    with self.offers(round_, send) as reservations:
      if not reservations:
        return False
      return self.accept_plan(reservations, self.plan(reservations), send)

  def make_heartbeat(self):
    self._seq += 1
    capacity = np.floor(self.r * self.params.u_max * self.opts.W + 1e-9).astype(int)
    spare = np.maximum(0, capacity - self.x - self.incoming)
    spare[self.y.sum(axis=0) > 0] = 0
    return Heartbeat(self.params.node_id, self._seq, tuple(spare),
                     tuple(self.params.alpha), tuple(self.z))

  def on_heartbeat(self, hb, round_):
    if self.alive:
      self.cache.store(hb, round_)


def _plan_job(node, reservations):
  # A worker receives one node's state and explicit offers, never the network.
  local = copy(node)
  local.cache = HeartbeatCache()
  local.rng = None
  return local, reservations


def _solve_plan(job):
  node, reservations = job
  return node.plan(reservations)


def _timed_plan(job):
  """Worker side: the plan and the node's own computation time."""
  started = step_time.now()
  plan = _solve_plan(job)
  return plan, step_time.now() - started


class WelfareEngine(PlasmaEngine):
  def __init__(self, nodes, opts, rng, *, parallelism=0):
    super().__init__(nodes, opts, rng)
    self.parallelism = parallelism
    self.workers = 0  # pool size, set by run_rounds

  def _send(self, source, target, operation, *payload):
    if target not in self.nodes[source].params.nbrs:
      raise ValueError('Messages may only cross a neighbor edge')
    if operation not in {'reserve', 'prepare', 'commit', 'cancel'}:
      raise ValueError('Unknown transaction message')
    self.msg_count += 2  # one request and one reply, batched by neighbor
    return getattr(self.nodes[target], operation)(source, *payload)

  def _sender(self, i):
    def send(target, operation, *payload):
      return self._send(i, target, operation, *payload)
    return send

  def _negotiate_batch(self, round_, batch, pool):
    """One parallel phase: the nodes of a conflict-free batch negotiate at once."""
    with step_time.parallel_phase() as phase, ExitStack() as stack:
      from utils.compute_backend import cuda_dp_compute_enabled
      gpu=cuda_dp_compute_enabled()
      if pool is None and not gpu:
        for i in step_time.timed(batch):
          self.accepted_trades += self.nodes[i].negotiate(round_, self._sender(i))
        return
      pending = []
      for i in step_time.timed(batch):
        send = self._sender(i)
        reservations = stack.enter_context(self.nodes[i].offers(round_, send))
        if reservations:
          pending.append((i, reservations, send))
      from_gpu=False
      if gpu and len(pending)>=2:
        from plasma.gpu import dp_batch_eligible,welfare_plan_batch
        from_gpu=dp_batch_eligible([self.nodes[i] for i,_,_ in pending])
        if from_gpu:
          plans=welfare_plan_batch([(self.nodes[i],r) for i,r,_ in pending])
          for (i,reservations,send),plan in zip(pending,plans):
            self.accepted_trades+=self.nodes[i].accept_plan(reservations,plan,send)
      # A single ready plan is cheaper inline than a process round trip.
      if from_gpu:
        return
      from utils.compute_backend import record_operation
      record_operation('plasma_welfare_plan','cpu',len(pending),reason='no eligible independent batch: both CUDA options, >=2 jobs, >=5000 DP candidates and >=200 per job average required')
      if len(pending) == 1:
        i, reservations, send = pending[0]
        with step_time.task(i):
          node = self.nodes[i]
          self.accepted_trades += node.accept_plan(reservations, node.plan(reservations), send)
      elif pending:
        with step_time.offloaded(self.workers):
          if pool is None:
            results=[_timed_plan((self.nodes[i],r)) for i,r,_ in pending]
          else:
            results = pool.map(_timed_plan, [_plan_job(self.nodes[i], r) for i, r, _ in pending],
                               chunksize=1)
          for (i, _, _), (_, seconds) in zip(pending, results):
            phase.add(i, seconds)
        for (i, reservations, send), (plan, _) in zip(pending, results):
          with step_time.task(i):
            self.accepted_trades += self.nodes[i].accept_plan(reservations, plan, send)

  @parallel_solver_run
  def run_rounds(self, n_rounds, arrivals, *, time_limit=float('inf')):
    if not isinstance(n_rounds, Integral) or n_rounds < 1:
      raise ValueError('n_rounds must be positive')
    for node, load in zip(self.nodes, arrivals):
      node.start_window(load, self.clock.round, initialize=False)
    pool = self._first_plans([i for i, node in enumerate(self.nodes) if node.alive])
    self.accepted_trades = 0

    def on_round(round_):
      # No predefined turns: nodes negotiate in a seeded random arrival order.
      for batch in self._negotiation_batches(self._arrival_order()):
        self._negotiate_batch(round_, batch, pool)
      self._send_heartbeats(round_)

    def should_stop():
      return step_time.current_modelled() >= time_limit

    completed = self.clock.run(n_rounds, on_round, should_stop=should_stop)
    limit_reached = should_stop()
    # Observer/export only. No global arrays are used to select transactions.
    with step_time.untimed():
      x = np.array([node.x for node in self.nodes])
      z = np.array([node.z for node in self.nodes])
      r = np.array([node.r for node in self.nodes])
      y = np.zeros((len(self.nodes), len(self.nodes), self.nodes[0].Nf))
      for i, node in enumerate(self.nodes):
        for k, j in enumerate(node.params.nbrs):
          y[i, j] = node.y[k]
      return StepResult(x, z, y, np.transpose(y, (1, 0, 2)), r,
                        completed_rounds=completed, time_limit_reached=limit_reached)

  def _first_plans(self, alive):
    """The plan of each node by itself, and the pool that made them, if any."""
    from utils.compute_backend import cuda_dp_compute_enabled
    gpu_jobs=0
    gpu_batch=False
    if cuda_dp_compute_enabled():
      from plasma.gpu import node_problem_fits,dp_batch_eligible
      gpu_jobs=sum(node_problem_fits(self.nodes[i]) for i in alive)
      gpu_batch=dp_batch_eligible([self.nodes[i] for i in alive])
    pool, self.workers = None, 0
    if self.parallelism and alive and not (gpu_batch and gpu_jobs==len(alive)):
      with parallel_solver_session() as state:
        if state['pool'] is None:
          available = _available_cpu_count() if self.parallelism < 0 else self.parallelism
          state['workers'] = max(1, min(available, len(alive)))
          state['pool'] = mp.Pool(processes=state['workers'])
        pool, self.workers = state['pool'], state['workers']
    # initial plans: every alive node optimizes its own RAM at once
    with step_time.parallel_phase() as phase:
      if gpu_batch:
        from plasma.gpu import welfare_plan_batch
        results=[(plan,0.) for plan in welfare_plan_batch([(self.nodes[i],()) for i in alive])]
      else:
        from utils.compute_backend import record_operation
        record_operation('plasma_welfare_plan','cpu',len(alive),reason='initial jobs require both CUDA options, >=2 supported jobs, >=5000 DP candidates and >=200 per job average')
        with step_time.offloaded(self.workers):
          if pool is not None:
            results = pool.map(_timed_plan, [_plan_job(self.nodes[i], ()) for i in alive], chunksize=1)
          else:
            results = [_timed_plan((self.nodes[i], ())) for i in alive]
          for i, (_, seconds) in zip(alive, results):
            phase.add(i, seconds)
      for i, (plan, _) in zip(alive, results):
        node = self.nodes[i]
        node.r, node.x = plan.r, plan.x
        node.z = node.load - node.x
    return pool


def run(config, parallelism=0, log_on_file=False, disable_plotting=False, *, local_optimizer=None):
  from plasma.runner import run as run_plasma
  WelfareOptions.from_config(config)
  return run_plasma(config, parallelism, log_on_file, disable_plotting, welfare=True, local_optimizer=local_optimizer)


if __name__ == '__main__':
  from plasma.cli import parse_arguments
  from utils.common import load_configuration
  args = parse_arguments()
  run(load_configuration(args.config), args.parallelism, disable_plotting=args.disable_plotting)
