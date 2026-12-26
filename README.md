# DFaaSOptimizer

The repository includes the implementation of the centralized 
LoadManagementModel (LMM) and the FaaS-MACrO (Multi-Agent Cooperative 
Orchestration) approach developed to tackle the Function Replica Allocation 
and Load Balancing problem (FRALB) problem (and its distributed version 
DiFRALB) in a FaaS-enabled Edge-Cloud continuum.

The repository includes scripts to run each approach independently, run both 
sequentially for comparison, post-process results, and perform “what-if” 
analyses regarding incomplete convergence in FaaS-MACrO.

Follow the instructions in the next sections to install and run the two 
methods:
- [Installation instructions](#installation-instructions)
- [How to run experiments](#how-to-run-experiments)
- [How to configure experiments](#how-to-configure-experiments)
- [Compare results](#compare-results)

LMM and FaaS-MACrO were presented in a 
[paper](https://www.sciencedirect.com/science/article/pii/S1383762126001050) 
published in the Journal of Systems Architecture. If you use or refer to these 
methods in your work, please cite:

```
@article{filippini2026jsa,
  title = {{Distributed replica allocation and load balancing for Edge-Cloud 
  FaaS: A cooperative multi-agent orchestration approach}},
  journal = {Journal of Systems Architecture},
  pages = {103787},
  year = {2026},
  issn = {1383-7621},
  doi = {https://doi.org/10.1016/j.sysarc.2026.103787},
  url = {https://www.sciencedirect.com/science/article/pii/S1383762126001050},
  author = {Federica Filippini and Marin Lujak and Michele Ciavotta},
}
```

> [!NOTE]
> The specific version of the code used for the experiments published in 
> the paper above is available at 
> [25.11.22](https://github.com/unimib-datAI/DFaaSOptimizer/releases/tag/25.11.22)

## Installation instructions

This repository is configured as an `uv` project for Python 3.10. To create a
local environment and install dependencies, run:

```
uv venv --python 3.10
uv sync
```

Then run scripts through `uv`:

```
uv run run_centralized_model.py --help
uv run run_faasmacro.py --help
uv run run.py --help
```

To run the code quality checks and test suite:

```
uv run --locked ruff check .
uv run --locked mypy
uv run --locked pytest -q
```

The pre-push hooks run Ruff and mypy using the versions in `uv.lock`. Install
them with `uv run pre-commit install --hook-type pre-push`.

RL training uses Ray/RLlib 2.60.1, PyTorch, and RL4CC commit `dbd914a`.
PPO and MAPPO support training, evaluation, and checkpoint restore on the
ten-node DFaaS instance. Use MAPPO's default `concat` mode for nodes with
different routing dimensions. TensorFlow is optional. [RL4CC pull request #33](https://github.com/FFede0/RL4CC/pull/33)

Tests that require Gurobi check an actual solve before running and skip with
an explicit reason if the package or license is unavailable. Numerical
regression tests can use the system GLPK executable (`glpsol`); these skip
explicitly if GLPK is absent. See [the regression map](tests/REGRESSIONS.md).

> [!NOTE]
> The provided code was tested under Python versions 3.10.15 and 3.12.3

> [!CAUTION]
> After installing [Pyomo](https://www.pyomo.org), it is necessary to check 
> that sub-optimal solutions can be saved if the model exits due to exceeding 
> the maximum time limit (but a feasible solution exists). To do so, remove 
> line `result.solution.clear()` (l. 669 in pyomo versions 6.9.0, 6.9.2) from 
> `.venv/lib/python3.10/site-packages/pyomo/opt/base/solvers.py` (method 
> `OptSolver.solve`, after calling `_model.solutions.load_from`)

### Install with conda (optional)

Planar graph generation no longer requires Sage. The degree-three sampler
generates connected cubic planar graphs by vertex expansion; it is not a
uniform sampler over all such graphs. The Euclidean planar generator is a
separate topology family controlled by mean degree.

```
conda create -n sage_venv -c conda-forge sage
conda activate sage_venv
conda install -c conda-forge pip
pip install -r requirements.txt
```

## How to run experiments

### LoadManagementModel

The entrypoint to execute LMM is the 
[`run_centralized_model.py`](run_centralized_model.py) 
script. After 
properly defining the 
[experiment configuration](#how-to-configure-experiments), the intended usage 
is:

```
usage: run_centralized_model.py [-h] [-c CONFIG] [--disable_plotting]

Run LoadManagementModel (LMM)

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
                        Configuration file (default: config_files/manual_config.json)
  --disable_plotting    True to disable automatic plot generation for each 
                        experiment (default: False)
```

### FaaS-MACrO

The entrypoint to execute FaaS-MACrO is the 
[`run_faasmacro.py`](run_faasmacro.py) 
script. After 
properly defining the 
[experiment configuration](#how-to-configure-experiments), the intended usage 
is:

```
usage: run_faasmacro.py [-h] [-c CONFIG] [-j PARALLELISM] [--disable_plotting]

Run FaaS-MACrO

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
                        Configuration file (default: config_files/manual_config.json)
  -j PARALLELISM, --parallelism PARALLELISM
                        Number of parallel processes to start 
                        (-1: auto, 0: sequential) (default: -1)
  --disable_plotting    True to disable automatic plot generation for each 
                        experiment (default: False)
```

> [!CAUTION]
> The parallelism level determines how many local subproblems are solved in 
> parallel. When setting it, mind that MILP solvers as Gurobi usually 
> exploit multithreading. Keep `j` small to avoid issues with aggressive 
> over-commitment.

### Optional internal value for auction bids

Add `"use_internal_value": true` to `solver_options.auction` to form bids
using the buyer's internal value `v = (beta + gamma) / incoming_load`.
The default is `false`; omitting the option preserves the original behavior.
With the option enabled, utility is `v - price - latency_penalty - fairness_penalty`,
only positive-utility offers are submitted, and bids are capped at `v`:
`min(v, price + epsilon + utility_difference_to_next_candidate)`.
As in the welfare objective, zero load uses a denominator of 1; positive
fractional loads are preserved.

This applies to the shared MADEA/one-shot bid generator, including the level-one
auction in their hierarchical variants. Higher-level allocation and PG refinement
rules are unchanged. No marginal-value field is added to bid messages.
Price updates are unchanged: tune `epsilon`, `eta`, and any latency/fairness weights
for the normalized value scale. The option does not guarantee improved welfare.

### Hierarchical MADEA variants

Three separate algorithms are available:

- `hierarchical-madea-legacy` retains the existing interleaved auction implementation.
- `hierarchical-madea` selects the level-cycles implementation in campaigns,
  `run.py`, and remote jobs. Before the October 2026 audit fix, `run.py` and
  remote jobs used this same name for the legacy variant; historical results
  must be distinguished by their `obj.csv` model header (`HierarchicalMADeA`
  versus `HierarchicalMADeALevelCycles`). Do not merge those variants by alias alone.
- `hierarchical-madea-cycles` completes the production MADEA loop before invoking
  higher-level auctions. If the actual stopping reason is `all load assigned`,
  it terminates immediately. Other convergence reasons invoke the hierarchy,
  followed by a new complete MADEA cycle, unless a global budget is exhausted.
- `hierarchical-madea-level-cycles` uses the same complete MADEA phases, with
  repeated auctions inside each hierarchy level before advancing to the next.
- `hierarchical-madea-cycles-detailed` selects the single-round-per-level cycle
  engine with the same fixed `LSP_detailed` local allocation as
  `hierarchical-madea-detailed`. Select it by name in the campaign harness.

After a hierarchy → MADEA pass, the cycle variant also stops if neither total
assigned load nor best centralized welfare improves beyond `tolerance`. This
avoids repeating route swaps without progress. The best solution is retained.

Both cycle variants also support optional budgets, reset at each simulation
timestep:

- `max_cycles`: positive integer limiting complete MADEA + hierarchy pairs.
  For example, `"max_cycles": 10` permits at most ten pairs. Omit it or use
  `null` for no cycle cap. `max_iterations` still limits iterations within each
  MADEA phase.
- `solver_options.general.TimeLimit`: the existing time limit in seconds now
  also stops the outer cycle loop. Omit it for no time cap. It uses cumulative
  algorithm runtime (including the initial local solve and hierarchy), not
  wall-clock elapsed time. Checks occur between phases, in addition to MADEA's
  existing internal checks; a running phase can exceed the budget.

Budget exhaustion saves the best solution found and records `max cycles reached`
or `reached time limit` in `termination_condition.csv`. If the initial local solve
exhausts the time budget, its local-only solution is saved without starting MADEA.

The cycle variant preserves allocations, prices, replicas, fairness, the best
centralized solution and cumulative runtime. It resets the local iteration
counter and convergence queues between cycles. A list-valued `eta` retains
MADEA's per-iteration schedule; the hierarchy reads the same list by level.

The supplied 10-node, 5-function configuration (seed 4850) is available at
[`config_files/hierarchical_madea_cycles.json`](config_files/hierarchical_madea_cycles.json).
Run either the new module directly or both variants through the experiment runner:

```sh
uv run --locked python -m hierarchical_auction.madea_cycles_runner \
  -c config_files/hierarchical_madea_cycles.json -j 0 --disable_plotting
uv run --locked python run.py -c config_files/hierarchical_madea_cycles.json \
  --methods hierarchical-madea hierarchical-madea-cycles \
  --reference_method hierarchical-madea --n_experiments 1 --loop_over Nn -j 0
```

The variants export distinct objective columns: `HierarchicalMADeA` and
`HierarchicalMADeACycles`. The third variant exports `HierarchicalMADeALevelCycles`.

For the third variant, use `--methods hierarchical-madea-level-cycles` or:

```sh
uv run --locked python -m hierarchical_auction.madea_level_cycles_runner \
  -c config_files/hierarchical_madea_cycles.json -j 0 --disable_plotting
```

Its `IterativeHierarchicalAuctionEngine` separates level progression (levels 2
through `max_hierarchy_depth`, preserving existing numbering) from repeated
auctions at that level. It reuses the original bid generation, conflict resolution,
capacity commits and flow mapping. A level completes when an iteration accepts
no allocations; the engine can then try the next level, whose structures and
prices may differ. If residual demand is exhausted, the hierarchy finishes.
No fixed minimum number of iterations is imposed on an already completed level.

Structures remain the same objects within a level. Flows, residual demand and
committed capacity persist across iterations and levels; demand aggregates,
indicative token counts and structure prices are refreshed from that state.
Pending offers belong to one auction round and are discarded before rebidding;
node prices and fairness retain the original engine's read-only semantics.
Each productive iteration spends at least one indivisible token, so the finite
initial token budget bounds repetition without an extra convergence threshold.
The external no-progress stopping rule above applies to both cycle variants.

### Detailed local initialization variants

The method registry exposes `MADEA-detailed`, `MADEA-one-shot-detailed`,
`hierarchical-one-shot-detailed` and `hierarchical-madea-detailed` in `HARMONIZED`, and `FaaS-MAPG-R-detailed` in `SEQUENTIAL_METHODS` (explicit selection).
They select `detailed_init=True` in the corresponding runner. Original entry
points keep their existing LSP initialization by default.

Only initialization changes to `LSP_detailed`. It uses the node's own outgoing
beta values and known neighbors, without knowing destination capacities. The
existing solution merger computes omega as the sum of proposed y; the auction
starts with zero accepted flows. MADEA/one-shot preserve the initial x, whereas
PG-R keeps its existing LSP_pg proposals (including delta), inbound commitments,
capacity caps and beta-aware utility acceptance. PG-R does not guarantee a floor
on alpha*x simply by sharing the same initialization.

The variants record distinct algorithm names and `local_reference: LSP_detailed`
in config.json and use distinct objective-column labels. Batched local solves
support the existing `use_dp: true`, `dp_device: cuda` path and optional
`compute_device: cuda`; PG sweeps remain sequential. `opt_solution_folder` is
rejected because a detailed fixed-replica initializer is not implemented.

Select `hierarchical-one-shot-detailed` in a campaign to run the iterative
hierarchical One-shot auction with the same local initialization as
`MADEA-one-shot-detailed`. The auction keeps x fixed and supports
`communication_metrics: true` at both the local and higher levels.

`hierarchical-madea-detailed` retains the complete MADEA cycles and iterative
higher-level auctions of `hierarchical-madea`, replacing only its local
initializer with `LSP_detailed`. Select it through the method registry /
`dfaas-lab` campaign YAML. The historical `run.py` CLI has its own method list.
Set both `dp_device: cuda` and `compute_device: cuda` with `use_dp: true`
for batched GPU local solves and supported numerical phases. Hierarchy control
remains on CPU; small or unsupported batches retain the existing CPU paths.
Inspect `compute_coverage.json` to verify actual CUDA use.
`communication_metrics: true` is supported, including higher-level state,
offers, decisions and shared-ledger synchronization; see the
[communication model](docs/decentralized-algorithms/communication-accounting.md).

A real-device CPU/GPU parity and feasibility check is available in
`tests/test_hierarchical_detailed_gpu.py`; set `DFAAS_TEST_CUDA=1` and
`DFAAS_GPU_INSTANCE` to a materialized instance of at least 30 nodes.

### Greedy-RR: coordination without auctions

`Greedy-RR` is a separate harmonized method (`decentralized_greedy_rr.run`), not an
auction variant. Each step starts with LSP_detailed, fixes local x, and discards
its unaccepted offload proposals. Each node/function with residual load is a
sender for the whole step: it advertises zero receiving capacity and rejects
memory requests for that function. This conservative role assignment prevents
no-ping-pong violations, but may exclude otherwise feasible allocations.

Each round proceeds as follows:

1. A sender requests service from its highest-beta outgoing neighbor with free
   integer capacity (ties by node ID), up to its own residual load and the
   advertised capacity. The message is `(i,j,f,quantity)`, without prices or
   private utility values.
2. Each receiver/function allocates capacity in round-robin request-sized turns
   among its senders. A local cursor persists across rounds; complete turns are
   batched arithmetically to avoid looping over large request counts. Accepted
   traffic is never displaced.
3. Remaining demand generates ordinary `(i,j,f)` memory requests to neighbors
   advertising free RAM. Each receiver counts distinct requesters, prioritizes
   the most requested function (ties by function ID), and opens one smallest
   useful replica batch that fits. Unaffordable functions and functions for
   which it is a sender are skipped. Demand is re-evaluated next round.

Stop on no progress, exhausted iteration/time budget or fully assigned load;
residual requests go to the cloud. The final solution keeps the detailed local
processing reference and is eligible for the usual selfish-centralized warm-start
validation. The method currently supports integer flows and rejects fixed-replica
`opt_solution_folder` mode. Initialization uses the existing CPU/CUDA local DP
backend; coordination is CPU sender/receiver-local work. No welfare-optimality or
runtime advantage over the other methods is assumed. This method is selectable
through the registry/harness and is not automatically added to existing campaigns.

### Selective memory requests

`MADEA-selective` and `MADEA-one-shot-selective` initialize with `LSP_detailed`
and preserve that local x, like the corresponding `-detailed` variants. After
capacity bidding, each sender confirms its remaining demand and sends at most
one memory request per function. Among the existing candidates it chooses the
highest own beta minus the advertised price and latency penalty (ties by node ID).
The transmitted request still contains only `(i,j,f)`; neither beta, gamma nor
residual quantities are added to memory messages.

A sender tries unvisited candidates on later rounds while its residual demand
is unchanged. Changed demand resets that pair's attempts; each physical step
starts fresh. If another candidate remains, soft stops such as a plateau or no
capacity are deferred, but iteration and time budgets still apply. Exhausting
candidates does not certify that no better allocation exists.

The one-shot variant also processes confirmed memory requests after a capacity
auction with unmet demand, while retaining one-shot acceptance (no replacement
of previous assignments). Original and `-detailed` runners are unchanged unless
`selective_memory=True` is explicitly selected. Config artifacts record the
variant name, `local_reference: LSP_detailed`, and `memory_requests: selective`.
The local initializer retains CUDA support; selection runs on CPU as independent
sender-local work. Fewer requests per round do not guarantee fewer total rounds
or messages, nor higher welfare.

### Reusing unchanged one-shot restricted solutions

All flat one-shot variants (original, detailed, selective, MADEA2, MADEA2-b and
their PG refinements) and the hierarchical one-shot runners reuse the last optimal
restricted solution when both accepted flows and offloaded totals are unchanged.
The cache belongs to one physical step with fixed local x and input data. It
copies arrays to isolate tentative replicas, retries nonoptimal solves, and is
invalidated by changed flows, including higher-level hierarchical allocations.
Cache hits report zero solver time; comparison and copying still count as work.

This saves repeated computation without changing auction rules or messages.
With a binding time budget, the saved work can allow more rounds or PG moves,
so final results need not match a slower run stopped by its time limit. Existing
remote runs keep their provisioned code; the optimization takes effect on the
next campaign provisioning.

### Local optimizers: how each node decides, apart from the algorithm

The one-shot auction, MADEA, MADEA2 (also one-shot), the hierarchical one-shot and MADEA (`hierarchical-madea`,
`hierarchical-madea-cycles`), Greedy-RR, FaaS-MAGCAA, FaaS-MADiG, FaaS-MAPoD and FaaS-MALD take a
`local_optimizer` ([`local_optimizers`](local_optimizers/__init__.py)): an object that answers
for the nodes (what they keep, what more they can serve, what they accept, when they grow).
Without it they use `Linear`, the local problems they always had, with the same results. In the other methods
(Frank-Wolfe, FaaS-MACrO, PLASMA, best response and potential games) the linear capacity is part of the
algorithm itself.

`NodeModel` plans one container per function (concurrency, CPU quota, memory) with the nanoFaaS performance
model instead of a linear capacity. It needs instances with real nodes and its methods are not in the registry:
see [`local_optimizers/node_model/README.md`](local_optimizers/node_model/README.md).

### FaaS-MAGCAA, FaaS-MADiG, FaaS-MAPoD: the capacity that the buyers see

By default a seller advertises its capacity minus its own traffic, without what it has already sold: a buyer can
insist on a full neighbour until `max_iterations`. `"residual_blackboard": true` in `solver_options.gcaa`,
`.diffusion` or `.powerd` advertises what is really left; in the last two also what the seller serves of less
useful requests, which it would replace. It is off by default, so earlier results do not change.

- FaaS-MAGCAA: on the two reference instances the welfare rises by 1% and 0.1-0.2%, in 6-8 rounds instead of 100;
  when some nodes prefer to serve their neighbours it can fall (up to 3%).
- FaaS-MADiG and FaaS-MAPoD: on the same instances it rises by 0.4-0.7% and 0.1%, in half of the rounds. On 96
  random cases each by 0.4% and 0.3% in the mean, from -7% to +8%, in 3 rounds instead of 20-40 when the nodes are
  overloaded. It can fall because the rounds end sooner, and with them the attempts to start replicas elsewhere.

With a `local_optimizer` of the caller FaaS-MADiG and FaaS-MAPoD have it on, FaaS-MAGCAA off.

### MADEA-PG: auction initialization and welfare refinement

Local optimization uses the configured Pyomo solver by default. Enable the
exact local DP backend explicitly with a JSON boolean:

```json
"solver_options": {
  "general": {
    "use_dp": true
  }
}
```

With `use_dp: false` or the option absent, local problems use `solver_name`.
`models/local_sp.py` selects the backend; `models/dp_solver.py` contains the
DP algorithm and solution reconstruction, separate from the Pyomo models.
When enabled, `LSPr_x`
computes rejections and minimum replicas directly; `LSP`, restricted `LSPr`,
`LSP_detailed` and the supported v0, capped, fixed-replica and PG variants use local RAM
dynamic programming (fixed replicas require only per-function calculations).
The backend preserves each model's objective, flow domains, capacity bounds
and committed incoming traffic. Sequential runs and multiprocessing workers
use the same path. The original Pyomo APIs remain available as an oracle and
fallback for other model classes, continuous-flow modes, unsupported parameters,
infeasible inputs and large DP state spaces. Solver options apply to that fallback;
`use_dp` is consumed by the application and never passed to Gurobi or GLPK.
At the Python API level, pass `{"use_dp": True}` to `solve_agent_problem` or the
local-solver runners. Direct model `.solve()` calls still use Pyomo.
The selfish model also applies the option to its `LSP_detailed` local references;
its final global problem always uses the configured external solver.
For `LSP_detailed`, the best outgoing neighbor's reward replaces `delta` and aggregate
offloading is reconstructed as destination-specific `y`, with a maximization
objective. Both Pyomo and DP permit forwarding only where `neighborhood[i,j] = 1`;
missing entries default to zero. An isolated node must process or reject its load.
Keep diagonal entries zero to prohibit self-offloading. The local model does not
impose receiver-capacity constraints. Equal destination rewards
choose the first node. Other ties can produce different optimal `x` or `r` from
an external solver, and hence different selfish local-gain floors.
Nodes use their own parameters plus existing incoming commitments and offload caps.
When DP is enabled, PG proposals pass only the proposing node's parameters and aggregate inbound
commitments to this backend, avoiding a copy of the full network and its flow
dictionary. Unsupported inputs retain the original full-data solver path.

The shared local-solver runners keep one lazily created process pool for the whole
run, including iterations, hierarchical cycles and timesteps. `-j -1` uses the CPUs
available to the process (CPU affinity where supported), capped by the number of
agents in the first parallel batch; `-j N` overrides the worker count and `-j 0`
keeps sequential solving. The pool size stays fixed until the run ends. Each chunk
carries current data, prices, model and solver options; workers never reuse an
earlier batch's inputs. Normal completion closes the pool; errors terminate it.
Direct `solve_subproblem` calls can share a pool inside `parallel_solver_session()`.
This parallelizes independent local solves; PG move acceptance remains sequential.

`benchmark_madea_pg_compact.py` compares compact/full proposals on shared planar
degree-3 instances, separately with DP and node-local Gurobi initialization.
Run `.venv/bin/python benchmark_madea_pg_compact.py --seconds 3600`;
the protocol, inputs, feasibility checks and per-move traces are saved under
`solutions/madea-pg-compact-planar-2026-10-01`. Initialization is replayed only
in this paired experiment; measured wall time includes its actual solve.

Exact local optimization can choose a different allocation among equal-cost
optima. These choices are deterministic, but change later auctions and may
decrease final welfare compared with a MILP solver's tie choices; changing the
instance seed does not guarantee that this effect cancels out.

Two separate methods reuse the best auction incumbent at each timestep:

| Method | Auction phase | Objective column |
| --- | --- | --- |
| `faas-madea-pg` | FaaS-MADeA | `FaaS-MADeA-PG` |
| `hierarchical-madea-level-cycles-pg` | HierarchicalMADeALevelCycles | `HierarchicalMADeALevelCyclesPG` |

After the auction finishes, sequential potential-game proposals reconsider local
processing, replica placement and outgoing requests. They reuse `LSP_pg` (or
`LSP_pg_fixedr` for fixed-replica experiments) and preserve committed inbound
traffic. Each node checks its own load, memory and processing constraints and
accepts a proposal only if its own normalized utility increases. It uses residual
capacity advertised by its neighbors; integer-flow models use integer slots.
Other sources' served traffic stays fixed, so the local utility increase equals
the global welfare increase. There is no global welfare comparison in move
acceptance. Global scoring and feasibility checks run only for measurement and
export after the refinement. The original auction methods do not run refinement.

This is a sequential simulation of decentralized decisions, not a distributed
runtime: shared arrays represent node state, neighbor advertisements and immediate
capacity reservations. The simulation scheduler serializes moves. Monotonicity
assumes current advertisements and atomic reservations; concurrent moves with
stale capacity information would need a reservation/conflict protocol. The auction
phase retains MADEA's existing global incumbent tracking and stopping checks.

`solver_options.madea_pg` controls the refinement, with these defaults:

```json
{"max_sweeps": 5, "epsilon": 0.000001, "time_limit": 5.0}
```

Budgets reset at each timestep. `time_limit` is refinement wall time in seconds,
capped by the remaining cumulative `solver_options.general.TimeLimit` budget.
Alternatively, set `time_limit_per_node` to seconds per network node; when present,
it replaces the fixed `time_limit`. For example, `{"time_limit_per_node": 0.25}`
allocates 2.5 s for 10 nodes, 5 s for 20 and 10 s for 40, still capped by the
remaining cumulative budget. The node count scales the sequential simulation's
budget; it does not change the information used to accept local moves.
Each local solve receives the remaining time. GLPK needs whole-second solve
limits, so no new solve starts with less than one second left. Budget checks
occur between node moves; bookkeeping and solver shutdown can exceed the limit.
Zero sweeps or zero time disable refinement. A pass without an improving proposal
also stops; this is not a certificate of global optimality or Nash equilibrium.

`refinement.csv` records before/after welfare, accepted moves, sweeps, the effective
`time_budget`, runtime and
stopping reason for every timestep. `runtime.csv` includes both phases;
`termination_condition.csv` retains the auction's stopping reason. Standard
`LSPc` artifacts and `obj.csv` contain the final refined solution.

```sh
uv run --locked python madea_pg.py -c config_files/hierarchical_madea_cycles.json \
  -j 0 --disable_plotting
uv run --locked python madea_pg.py -c config_files/hierarchical_madea_cycles.json \
  --variant hierarchical -j 0 --disable_plotting
uv run --locked python run.py -c config_files/hierarchical_madea_cycles.json \
  --methods faas-madea faas-madea-pg hierarchical-madea-level-cycles-pg \
  --reference_method faas-madea --n_experiments 1 --loop_over Nn -j 0
```

The two methods also have distinct batch-resume slots and remote job mappings.

### PLASMA-Welfare: local allocation with marginal-value reservations

Both PLASMA variants honor `solver_options.general.algorithm_time_limit`
on CPU and GPU using the common modelled algorithm clock. `rounds_per_step`
is a maximum. The limit is checked after complete rounds, including the
initial Welfare plans in the budget. At least one round completes: initialization
or the last indivisible round can overshoot the limit. Message rates and round
counts use the rounds actually completed; scheduled events remain for the next
step. An absent/infinite limit preserves the previous decisions. Finite CPU
baselines must be regenerated: historical runs ignored this limit.

`plasma-welfare` is a separate PLASMA-derived method, exported as
`Plasma-Welfare`. It replaces conductance routing and the provisioning Hamiltonian
with marginal-value offers and exact local RAM allocation. It reuses PLASMA's
node parameters, heartbeat transport, round clock, replica knapsack and result
format. The existing `plasma` method keeps its behavior.

At each timestep, nodes first allocate replicas to their own current workload.
A receiver then requests offers from its fresh neighbors. A source offers batches
of rejected requests at `(beta + gamma) / load`, or locally served requests at
`(beta - alpha) / load` when positive. These are the source's actual welfare
gains per accepted request. Offers carry only the function, quantity, marginal
gain, fallback kind and reservation identity; the receiver has no access to the
source's model or other nodes' state. Neighbor messages carry these offers in
addition to the unchanged heartbeat protocol.

The receiver jointly chooses its replicas, own processing and accepted offers
under its own RAM and processing limits. Previously accepted inbound traffic is
mandatory, and a node cannot both send and receive the same function. Sources
lock their offered quantities, all confirmations are checked before committing,
and unused reservations are released. Epochs reject stale confirmations and a
committed reservation cannot be applied twice. Each receiver accepts only if its
own utility change plus the gains advertised by the participating sources exceeds
`epsilon`. A receiver may sacrifice some own utility for a larger gain at a
neighbor: the method optimizes social welfare, not individual rationality at
every node. Global welfare is calculated only by the output observer.

For fixed arrivals within a timestep, truthful offers and atomic commits make
each accepted transaction strictly increase the same welfare reported by MADEA.
Integer allocations give a finite state space. This does not certify a global
optimum or Nash equilibrium: accepted inbound commitments are not evicted, offers
exclude individually harmful source moves, and the round budget can stop early.
Allocations are rebuilt for each new workload snapshot; there is no monotonicity
claim across changing loads.

The implementation simulates rotating node turns, not a deployed asynchronous
protocol. Heartbeat delay/loss is modeled; reservation,
prepare, commit and release RPCs are reliable and atomic within a transaction.
A distributed deployment needs durable transaction recovery before that assumption
can be relaxed. Message counts include request/reply pairs and heartbeats, not
one message per request in a batch. Replica optimization uses integer RAM units
and does not require Gurobi.

`plasma-welfare` supports `-j 0` (sequential), `-j N` (N processes) and `-j -1`
(available logical CPUs, capped at the initially active nodes). One pool stays
alive across rounds and timesteps and closes on completion or failure. Initial
placements run independently. Negotiations run local DPs together only when their
closed neighborhoods are disjoint, preserving the original order of conflicting
turns. Workers receive only the receiver's local state and reserved neighbor
offers; reservation, prepare, commit and release stay in the simulator process.
Singleton negotiation plans run inline to avoid IPC overhead. This schedules
simulation work without selecting allocations globally. The original `plasma`
method remains single-process.

Options are independent of the original PLASMA options:

```json
"plasma_welfare": {
  "W": 1.0, "rounds_per_step": 20, "epsilon": 0.000001,
  "hb_latency_rounds": 1, "hb_loss": 0.0, "staleness_rounds": 3
}
```

Place this block inside `solver_options`. Each round negotiates the same workload
snapshot; `W` scales the requests and capacity of that window. The termination
record says `round budget exhausted`, not `converged`. In addition to standard
`LSPc` artifacts, `plasma_welfare.csv` records accepted transactions and rounds;
`plasma_messages.csv` records communication counts per simulated second.

```sh
uv run --locked python -m plasma.welfare -c config_files/plasma_welfare.json
uv run --locked python run.py -c config_files/plasma_welfare.json \
  --methods plasma-welfare --reference_method plasma-welfare --n_experiments 1 -j 0
```

### Comparing approaches on planar graphs

A ready-to-use configuration file is provided at
[`config_files/planar_comparison.json`](config_files/planar_comparison.json),
which runs all three approaches on randomly-generated planar degree-3 graphs
with Nn ∈ {10, 20, 30, 40, 50} nodes.

> [!NOTE]
> Planar graph generation requires SageMath. Install it first via the
> [conda instructions](#install-with-conda-required-for-planar-graphs-generation)
> and activate the environment before running.

```
conda activate sage_venv
python run.py \
  -c config_files/planar_comparison.json \
  --methods centralized faas-macro hierarchical \
  --n_experiments 3 \
  --loop_over Nn
```

Results are saved under `solutions/planar_comparison/`.

### Run a series of experiments with the two approaches

The [`run.py`](run.py) script allows to automatically generate multiple 
experiment instances, run LMM and/or FaaS-MACrO on a series of experiments, 
and perform results post-processing to compare the two approaches. Experiment 
instances are generated according to the provided parameters and the 
information listed in the 
[configuration file](#sequences-of-multiple-experiments).

Intended usage:

```
usage: run.py [-h] [-c CONFIG] [--n_experiments N_EXPERIMENTS] 
[--run_centralized_only] [--run_faasmacro_only] [--postprocessing_only] 
[--generate_only] [--postprocessing_list] [--fix_r] [-j SP_PARALLELISM] 
[--enable_plotting] [--loop_over LOOP_OVER]

Run LMM and/or FaaS-MACrO on multiple experiments

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
                        Configuration file (default: config_files/config.json)
  --n_experiments N_EXPERIMENTS
                        Number of experiments to run for each 
                        configuration (default: 3)
  --run_centralized_only
  --run_faasmacro_only
  --postprocessing_only
  --generate_only
  --postprocessing_list
                        To be used in conjunction with postprocessing_only. 
                        True if the base_solution_folder includes multiple 
                        subfolders to post-process (default: False)
  --fix_r               True to fix the number of replicas in FaaS-MACrO 
                        according to the optimal centralized solution 
                        (default: False)
  -j SP_PARALLELISM, --sp_parallelism SP_PARALLELISM
                        Number of parallel processes to start 
                        (-1: auto, 0: sequential) (default: -1)
  --enable_plotting
  --loop_over LOOP_OVER
                        Key to loop over (default: Nn)
```

> [!WARNING]
> The `loop_over` key must match the key for which multiple values are 
> provided in the configuration file (e.g., `Nn` or `Nf`).

## Runtime and logging

Every runner, decentralized and centralized, writes `runtime.csv` with the five
columns of `utils/step_time.py`, one row per simulated step:

| column | meaning |
| --- | --- |
| `step` | simulated step |
| `algorithm_s` | modelled time of the step: wall time minus observer code (checks, logging, output), with each parallel phase counted as its longest node task; for the centralized model, the solver call |
| `wall_s` | wall time of the step |
| `parallel_phases` | parallel phases of the step (0 for sequential methods and the centralized model) |
| `workers` | pool workers used (0 without a pool); for the centralized model, the solver threads (an explicit setting, 1 for GLPK, 0 when automatic) |

The shared `general.algorithm_time_limit` (unlimited when omitted)
and the PG refinement budget are compared with modelled algorithm time. BR and
PG use this same budget. Old BR/PG configs that used only `TimeLimit` for their
sweeps must set `algorithm_time_limit` explicitly. `TimeLimit` sets the native solver limit, including
HiGHS; these are separate controls. Limits are checked at algorithm boundaries:
an in-flight local solve or round can finish after the budget. PLASMA deliberately
uses its configured number of rounds, rather than the iterative time budget.

The centralized runner reports the solver call as `algorithm_s`; model construction
remains in `wall_s`. Distributed runners count their decision and coordination
work, with each parallel phase counted as its longest node task. Thus the clock
and exclusions are shared, but centralized solver time is not an end-to-end
latency measurement. The catalog centralized/selfish helper instead uses a wall
budget covering model construction, local gain-floor solves, and the final solve.
Observers (checks, logging, export) never consume the distributed algorithm budget.

Solution and runtime readers preserve physical steps from `runtime.csv`, or infer
them from `config.json` for historical runs; comparisons align on these steps,
including nonzero starts and strides. Results written before this format stay readable: the readers
(`run.py`, `postprocessing.py`, `benchmark_summary.py`,
`remote_experiments/results_reader.py`) prefer `algorithm_s` and fall back to the
historical `tot` column or to the centralized model-name column, also within one
campaign that mixes both.

Logs go through the `dfaas.*` loggers of `utils/run_log.py`: each run attaches one
handler (`out.log` with `log_on_file`, otherwise stdout) with the level of its
`verbose`, and a batch script's own stdout handler is restored after each nested run.
Log calls inside a step run in `step_time.untimed()`.

The lifecycle shared by the runners (folder, `config.json`, log, problem data, step
loop, checkpoints, outputs) lives in `utils/run_frame.py`; a runner supplies the
decision of one step.

## How to configure experiments

Each experiment can be configured by defining an appropriate configuration 
file (in JSON format). The file includes the following fields:
- `base_solution_folder`: path to the folder where experiments data and 
results should be stored (preferably, this should be a subfolder of 
[`solutions`](solutions) or provided as a complete path).
- `verbose`: verbosity level (integer): 0 logs warnings only, 1 adds progress
(INFO), 2 or more adds the per-iteration details (DEBUG); 3 also dumps the bids.
Runners log through `utils/run_log.py`; when executing the
[`run.py` script](#run-a-series-of-experiments-with-the-two-approaches), logs
are saved on a file `<base_solution_folder>/<experiment directory>/out.log`
(see [Runtime and logging](#runtime-and-logging))
- `seed` for random number generation (integer).
- `max_steps`: how many workload samples to generate (integer).
- (optional) `min_run_time`: first workload sample to consider 
(integer, default: 0).
- (optional) `max_run_time`: last workload sample to consider 
(integer, default: `max_steps`).
- `solver_name`: name of the MILP solver.
- (optional) `solver_options`: dictionary of options to be passed as 
parameters to the solver. If provided, it may include:
  - `general`: dictionary of general options considered by all solvers. 
  Examples (for the Gurobi solver; see the solver 
  [documentation](https://docs.gurobi.com/projects/optimizer/en/current/reference/parameters.html) 
  for further details):
    - `TimeLimit`: maximum time limit for the optimization (in seconds).
    - `MIPGap`: relative MIP optimality gap.
    - `FeasibilityTol`: primal feasibility tolerance.
  - `coordinator`: dictionary of specific options for the coordinator solver 
  in FaaS-MACrO. This section should be used to decide whether the coordinator 
  should solve the MILP coordination problem or apply the greedy coordination 
  algorithm. In particular:
    - the default approach is to solve the MILP model. Define the 
    `sorting_rule` option (providing value `product`, `beta` or `omega`) 
    to use the greedy algorithm.
    - an additional parameter `heuristic_only` (True by default) can be 
    set to False to use the greedy algorithm solution as initial solution for 
    the MILP coordinator model.
- (optional) `checkpoint_interval`: how often the current solution should be 
saved for fault tolerance.
- `max_iterations` for FaaS-MACrO.
- (optional) `plot_interval`: how often the current solution should be 
plot to check progress.
- `patience` for FaaS-MACrO convergence.
- `limits`: dictionary of parameters used to generate the problem instances. 
Further details are provided in the following.

> [!NOTE]
> LMM and FaaS-MACrO have been tested considering the 
> [Gurobi](https://www.gurobi.com) and GLPK solvers available in 
> [Pyomo](https://pyomo.readthedocs.io/en/6.8.0/index.html). When providing 
> additional options to the solver, you must follow the corresponding 
> syntax (as an example, the time limit option in Gurobi is provided through 
> a `TimeLimit` parameter, while it is provided as `tmlim` in GLPK).

Example of configuration file to run a single experiment with LMM:

```
{
  "base_solution_folder": "solutions/test_LMM",
  "verbose": 2,
  "seed": 4850,
  "max_steps": 100,
  "min_run_time": 0,
  "max_run_time": 10,
  "solver_name": "gurobi",
  "solver_options": {
    "general": {
      "TimeLimit": 120,
      "MIPGap": 1e-05
    }
  },
  "checkpoint_interval": 1,
  "plot_interval": 1
  "limits": {
    ...
  }
}
```

### Parameters for instance generation

Each problem instance is generated by assigning values to parameters based 
on the ranges defined through the `limits` dictionary. The fields to set 
are:
- `Nn`: the number of nodes.
- `Nf`: the number of functions deployed on each node.
- `demand`: the service time of functions on the different nodes.
- `memory_requirement`: the memory demand of each function.
- `memory_capacity`: the memory capacity of each node.
- `neighborhood`: network topology.
- `max_utilization`: the maximum utilization level.
- `load`: incoming requests rate for each function and node.
- `weights`: objective function weights.

#### Number of nodes and functions

For what concerns the number of nodes and functions in the system, those are 
generated uniformly at random from an interval specified by setting the 
parameters `min` and `max` in the corresponding dictionary field. As an 
example, a network with a random number of nodes selected between 2 and 10 
and exactly 3 functions deployed on each node will be generated if setting:

```
{
  ...,
  "limits": {
    "Nn": {
      "min": 2,
      "max": 10
    },
    "Nf": {
      "min": 3,
      "max": 3
    },
    ...
  }
}
```

#### Average service time

The demand (or average service time) for all functions and nodes can be 
generated according to different rules. The corresponding field in the 
`limits` dictionary can be populated by the following parameters:
- `demand_type`: specifies whether demands are `"homogeneous"` (default) 
or `"heterogeneous"`. In the first case, a different demand value is possibly 
generated for each function, but this is equivalent on all nodes where the 
function is deployed. In the second case, the demand value may be different 
also for the same function if this is deployed on different nodes.
- `values`: if provided, it should contain a list of values with length 
equal to `Nf`, reporting the average service time of each function (which is 
then equal on all nodes).
- in alternative to `values`, two fields `min` and `max` can be provided with 
the same semantic as for the nodes and functions generation: the demand 
values are extracted uniformly at random from the interval `[min,max]`. The 
generation process follows the rule set by `demand_type`.
- optionally, a `speedup_factors` dictionary can be provided to link the 
(heterogeneous) demand values to different classes of nodes. The dictionary 
should store key-value pairs whose key is a memory capacity and whose value 
is a multiplier such that the service demand of functions deployed on nodes 
with the given memory capacity is divided by the provided factor.

As an example, if the following dictionary is provided to configure a system 
with 4 functions and 3 nodes with memory capacity equal to 4Gb, 8Gb and 16Gb, 
respectively:

```
{
  ...,
  "limits": {
    ...,
    "demand": {
      "min": 0.2,
      "max": 0.5,
      "speedup_factors": {
        "4096": 0.5,
        "8192": 1.0,
        "16384": 1.2
      }
    },
    ...
  }
}
```

a demand vector with four random values between 0.2 and 0.5 is initially 
generated (the demand is homogeneous by default, thus the same value is 
applied to each function on all nodes), providing, e.g., 
`[0.3, 0.2, 0.4, 0.2]` for the four functions. Then, when the functions are 
associated with the existing nodes, these values are divided by the 
speedup factor providing:

```
first node (memory: 4Gb) --> [0.15, 0.1, 0.2, 0.1]
second node (memory: 8Gb) --> [0.3, 0.2, 0.4, 0.2]
third node (memory: 16Gb) --> [0.25, 0.167, 0.33, 0.167]
```

#### Functions memory requirement

The memory requirement of each function (in Megabytes) can be generated in 
three different ways:
- a `values` list can be provided associating a specific value to each 
function (as for the demand).
- the values can be extracted uniformly at random from an interval `[min,max]` 
if the corresponding parameters are configured.
- the values can be extracted uniformly at random from a list of given 
alternatives, provided by setting the parameter `values_from` with a list 
of admissible values (e.g., `values_from: [1024, 128, 256, 512]`).

#### Nodes memory capacity

The memory capacity (in Megabytes) of each node can be set:
- according to the same rules as the memory requirement, i.e., by setting the 
`values`, `values_from` or `min`...`max` parameters.
- assigning a given memory value to a given percentage of nodes. 

As an example, if the following dictionary is provided:

```
{
  ...,
  "limits": {
    ...,
    "memory_capacity": {
      "repeated_values": [
        [
          0.5,
          4096
        ],
        [
          0.125,
          8192
        ],
        [
          0.25,
          16384
        ],
        [
          0.125,
          24576
        ]
      ]
    },
    ...
  }
}
```

the 50% of the system nodes will have a memory capacity of 4Gb, the 12.5% 
will have a memory capacity of 8Gb, the 25% will have a memory capacity of 
16Gb, and the remaining 12.5% will have a memory capacity of 24Gb.

#### Network topology

The network topology can be generated in three different ways, setting in the 
`neighborhood` dictionary:
- a parameter `p` that represents the probability of creating a link between 
two nodes. If `p` is set to 1.0, the network is fully-connected.
- a parameter `k` that represent the degree of each node. In this case, the 
network is generated by providing `k` as parameter `d` to the 
[`random_regular_graph`](https://networkx.org/documentation/stable/reference/generated/networkx.generators.random_graphs.random_regular_graph.html) 
function of NetworkX.
- a planar degree-3 (cubic) graph, by setting `"type": "planar"` and 
`"degree": 3`. The graph is generated using a circular ladder structure 
(`Nn` must be even and ≥ 6):

```json
"neighborhood": { "type": "planar", "degree": 3 }
```

> [!WARNING] 
> When setting a value `p < 1.0`, there is no guarantee that the resulting 
> graph is connected: there may exist subsets of nodes that are not linked to 
> one another.

#### Maximum utilization

The maximum utilization level is extracted uniformly at random from the 
interval `[min,max]` obtained by setting the corresponding parameters.

#### Incoming load

The `load` dictionary in the configuration file is used to generate the 
limits to be provided to a LoadGenerator object that defines the actual 
requests traces. It should include a `trace_type` field, with possible values:
- `load_existing` to reuse existing traces. In this case, an additional 
`path` field should be included providing the path to the existing trace 
files.
- `fixed_sum` if the sum of incoming load to all nodes for each function 
remains fixed across the whole trace.
- `clipped` if the generated trace should be clipped to specific minimum and 
maximum values.
- `sinusoidal` if the generated trace should follow a sinusoidal curve.

If the trace type is anything but `load_existing`, a dictionary of load limits 
is generated according to the provided parameters. In particular:
- A random dictionary of minimum and maximum values can be generated for 
each node and function if the `min` and `max` parameters are provided in 
association with the `clipped` or `sinusoidal` trace type. In this case, 
both the `min` and `max` field should further include `min` and `max` values 
as in the example below. 
- The `values` parameter should be provided in association with the 
`fixed_sum` trace type, to set the value that the total load arriving to all 
nodes should have for each function. In particular, the `values` field should 
be a list with:
  - the same length as the number of functions, or
  - a single element equal to `"auto"`. In this second case, the value of 
  total load arriving to the network for each function is automatically 
  computed to keep the nodes on the verge of saturation.

As an example, if the `load` dictionary is set to:

```
{
  ...,
  "limits": {
    ...,
    "load": {
      "trace_type": "sinusoidal",
      "values": {
        "min": {
          "min": 1,
          "max": 10
        },
        "max": {
          "min": 100,
          "max": 150
        }
      }
    }
  }
}
```

sinusoidal requests traces are generated considering, for each node and 
function, a minimum load extracted uniformly at random from the interval 
$[1,10] req/s$, and a maximum load extracted uniformly at random from the 
interval $[100,150] req/s$.

#### Objective function weights

The objective function weights can be generated following two different 
approaches. The first and simplest one requires to set ranges to randomly 
generate the value of each parameter as follows:
- the `alpha` values are extracted uniformly at random from a `[min,max]` 
interval.
- the values of the parameters `beta` are generated multiplying `alpha` by a 
`beta_multiplier`, extracted uniformly at random from a `[min,max]` interval.
- `beta[i,i,f]` is zero and `delta[i,f]` is the mean of `beta[i,j,f]` over
all N nodes, including the zero self-entry (the paper's 25.11.22 convention).
Legacy `delta_multiplier` draws are retained only to preserve the random-number
stream; their values no longer scale delta.
- the `gamma` values are extracted uniformly at random from a `[min,max]` 
interval.

Alternatively, parameters can be generated to reflect the initialization time 
of function replicas, and the communication overhead among Edge nodes and 
between Edge nodes and the Cloud. In particular, after setting, as an example:

```
{
  ...,
  "limits": {
    ...,
    "weights": {
      "initialization_time": {
        "min": 0.25,
        "max": 0.6
      },
      "input_data": {
        "avg": 0.0009765625,
        "std": 0.0009765625,
        "min": 9.765625e-05,
        "max": 5
      },
      "edge_network_latency": {
        "min": 0.005,
        "max": 0.005
      },
      "cloud_network_latency": {
        "values_from": [
          0.05,
          0.1,
          0.2
        ]
      },
      "edge_bandwidth": {
        "min": 100,
        "max": 100
      },
      "cloud_bandwidth": {
        "min": 10,
        "max": 10
      }
    }
  }
}
```

- `alpha` values are generated by extracting uniformly at random values of 
`initialization_time` from the `[min,max]` interval, normalized between 
0 and 1.
- `beta` values are generated by summing to the corresponding `alpha` a 
parameter encoding the network transfer time, computed as 
`edge_network_latency + input_data / edge_bandwidth`. Those are randomly 
generated in a `[min,max]` interval (for `edge_network_latency` and 
`edge_bandwidth`), and from a truncated normal distribution with the 
provided mean and standard deviation (for `input_data`). The resulting value 
is normalized between 0 and 1.
- `delta` is the average of `beta` over all N nodes, including the zero self-entry.
Both weight-generation modes use `generators.generate_data.offload_gain_mean`.
Any code that changes beta afterwards (for example a latency-based catalogue
variant) must call this function again before saving the instance.
Newly generated materialized instances carry `weight_generation: paper-delta-mean-v1`
in their generation metadata so that old cached instances are not reused silently.
- `gamma` is generated as 
`cloud_network_latency + input_data / cloud_bandwidth`.

### Sequences of multiple experiments

The `run.py` script can be used to run a 
[sequence of experiments](#run-a-series-of-experiments-with-the-two-approaches) 
considering, e.g., a variable network size `Nn` or number of functions `Nf`. 

To do so, the configuration file should include, for the `loop_over` 
parameter, a list of candidate values to consider. This can be provided either 
by setting a list of `values` or by providing a `[min,max]` interval 
associated with a `step` (by default, 1).

As an example, starting `run.py` with option `--loop_over Nn` and having 

```
{
  ...,
  "limits": {
    "Nn": {
      "values": [5, 10, 100]
    },
    ...
  }
}
```

entails that three experiments are executed, with `Nn` equal to 5, 10 and 100, 
respectively. Similarly, setting:

```
{
  ...,
  "limits": {
    "Nn": {
      "min": 5,
      "max": 10
    },
    ...
  }
}
```

corresponds to starting six experiments, with values of `Nn` ranging from 5 
to 10 (with step 1).

## Compare results

Intended usage:

```
usage: compare_results.py [-h] 
-i POSTPROCESSING_FOLDERS [POSTPROCESSING_FOLDERS ...] 
[--run {compare_results,compare_across_folders,compare_single_model}] 
[-o COMMON_OUTPUT_FOLDER] [--loop_over LOOP_OVER] 
[--loop_over_label LOOP_OVER_LABEL] [--models [MODELS ...]] 
[--filter_by FILTER_BY] [--keep_only KEEP_ONLY] [--drop_value DROP_VALUE] 
[--folder_parse_format FOLDER_PARSE_FORMAT] 
[--single_model_baseline SINGLE_MODEL_BASELINE]

Compare results

options:
  -h, --help            show this help message and exit
  -i POSTPROCESSING_FOLDERS [POSTPROCESSING_FOLDERS ...], 
  --postprocessing_folders POSTPROCESSING_FOLDERS [POSTPROCESSING_FOLDERS ...]
                        Results folder (or list of result folders) 
                        (default: None)
  --run {compare_results,compare_across_folders,compare_single_model}
                        What to do (default: compare_results)
  -o COMMON_OUTPUT_FOLDER, --common_output_folder COMMON_OUTPUT_FOLDER
                        Path to a folder where to save plots (default: None)
  --loop_over LOOP_OVER
                        Key to loop over (default: Nn)
  --loop_over_label LOOP_OVER_LABEL
                        Label to be attached to the loop-over key 
                        (default: Number of agents)
  --models [MODELS ...]
                        List of model names 
                        (default: ['LoadManagementModel', 'FaaS-MACrO'])
  --filter_by FILTER_BY
                        Key to filter (default: None)
  --keep_only KEEP_ONLY
                        Unique value to keep (default: None)
  --drop_value DROP_VALUE
                        Unique value to drop (default: None)
  --folder_parse_format FOLDER_PARSE_FORMAT
                        Format to parse the folder name (default: None)
  --single_model_baseline SINGLE_MODEL_BASELINE
                        Baseline for time comparison (default: None)
```

Examples (with the three `run` modes):

- `compare_results`: to be used when results obtained with different 
values of the `loop_over` parameter are provided in a unique 
`postprocessing_folders`.

```
uv run compare_results.py -i solutions/varyingN/light_load/3classes-0_10-greedy \
                          --run compare_results \
                          --loop_over Nn \
                          --loop_over_label "Number of agents"
```

- `compare_across_folders`: to be used when results obtained with different 
values of the `loop_over` parameter are provided in different subfolders 
of `postprocessing_folders`.

```
uv run compare_results.py -i solutions/varyingK \
                          -o solutions/varyingK/postprocessing_by_k \
                          --run compare_across_folders \
                          --loop_over k \
                          --loop_over_label "Node degree k" \
                          --folder_parse_format 3classes-0_10-{}_{}-greedy`
```

- `compare_single_model`: to be used to compare results obtained with a 
single model in variable conditions (identified by the `loop_over` parameter).

```
uv run compare_results.py -i solutions/centralized \
                          -o solutions/centralized/postprocessing_by_TL \
                          --run compare_single_model \
                          --loop_over TL \
                          --loop_over_label "Time limit [s]" \
                          --folder_parse_format 3classes-0_10-centralized-{}_{}` \
                          --single_model_baseline 5
```

### Flow units and model domains

All common solution CSVs contain request **rates**. PLASMA internally routes integer
arrivals in a window of `W` seconds, then divides accepted local/forwarded counts
by `W` for export. It floors input counts (`rate * W`) and records the fractional
remainder as rejection, preserving the original traffic and replica capacity.

The flow domains are deliberate algorithm differences: centralized, MADEA, FW,
and standalone PG use integer flows, while diffusion, dual, and BR permit
continuous forwarding. On fractional-capacity inputs their feasible sets can
differ; equal timing and output units do not make their mathematical models
identical. Integer `fixed_sum` traces conserve the total rounded once to the
nearest request; real-valued traces conserve it to the nearest thousandth.

### Optional CUDA backend for local DP batches

CPU is the default. Install the optional GPU group on the execution host (Python
3.10; the locked environment was validated on Linux aarch64, NumPy 2.2.6,
NVIDIA GB10 SM 12.1, driver 580.178.04 and CUDA toolkit 13.0):

```bash
uv sync --locked --no-default-groups --group dev --group gpu
```

This does not install the RL/Torch group. A working NVIDIA driver and CUDA toolkit
are prerequisites; no GPU provisioning or driver installation is performed.
Enable GPU batches in the existing runner configuration:

```json
{"solver_options": {"general": {"use_dp": true, "dp_device": "cuda"}}}
```

Campaign YAML already supports the same option:

```yaml
experiments:
  overrides:
    solver_options:
      general:
        use_dp: true
        dp_device: cuda
```

`dp_device` accepts only `cpu` and `cuda`; CUDA requires boolean `use_dp: true`.
It is never forwarded to the external MILP solver. Remove `dp_device` (or set it
to `cpu`) to restore CPU dispatch. The CPU path imports no CUDA module. Device 0
is used; select a physical device with `CUDA_VISIBLE_DEVICES`.

Coverage is limited to the independent local groups in `solve_subproblem` and
`compute_social_welfare`. This includes callers such as MADEA and faas-macro;
it does not add GPU execution to PLASMA/PLASMA-Welfare or sequential potential
game moves. Single local calls, fixed-x/fixed-r direct solutions, unsupported
models, fewer than two eligible DPs, and problems exceeding the int32/64 MiB
buffer limits stay on CPU. Logs report these reasons. Unsupported or infeasible
DPs keep the configured Pyomo solver policy, including failure with
`missing_solver` in DP-only campaigns. Missing GPU packages, unavailable drivers,
compilation errors, OOM and CUDA errors propagate when eligible GPU work exists.

`parallelism` still controls CPU workers. GPU batches run in the calling process,
even with `parallelism=0`; no worker initializes CUDA. Each problem keeps its own
RAM constraint. Float64 arithmetic, GCD scaling, strict tie comparisons, replica
choices, and the existing flow reconstruction are shared with the CPU reference.

GPU phases return only after synchronization and host reconstruction. Preparation,
allocations, copies, kernel execution, decoding, CPU residuals, and the first
context/JIT compilation count toward the experiment limit. The shared GPU phase
is charged **once**, without division by node count. Stops occur at existing
checks after the phase; kernels are not preempted. `runtime.csv` keeps its schema;
`algorithm_s` includes shared GPU service latency and `workers` still counts CPU
workers. Batch results carry equal `runtime` values and
`runtime_kind="batch_latency"`; their legacy mean is the complete batch latency.
Logs identify `timing_basis=gpu_batch_wall`.

Correctness checks on a real GPU (the environment flag explicitly opts into
hardware tests; skips are not hardware verification):

```bash
DFAAS_TEST_CUDA=1 .venv/bin/python -m pytest \
  tests/test_gpu_dp_config.py tests/test_gpu_dp.py tests/test_gpu_local_sp.py -q
```

Reproducible benchmark, including original CPU DP, a persistent warm CPU pool,
CUDA kernels at 64/128/256 threads (production remains 128), full local batches,
and complete MADEA/faas-macro steps:

```bash
.venv/bin/python experiments/gpu_dp/benchmark.py \
  --instance <materialized-instance-directory> --nodes 1 32 128 500 1000 \
  --repeats 10 --output <new-directory>
```

The destination must not exist. Samples and median/p95 summaries include actual
backend/GPU share, first calls and warm calls, packing/copy/kernel times, buffer
bytes, hardware, versions, and revisions. Pool startup/warmup is declared
separately. `jit_cold` identifies the first actual CUDA call; subsequent first
calls reuse the compiled kernel. Repetition beyond the source instance size is
explicitly a **synthetic batch**, not a measured network of that size. A singleton
full batch uses CPU although the numeric kernel is also measured with one DP.
Step artifacts must match at nonbinding limits; the separate 30 ms budget runs
report achieved welfare, which may change with available iterations. Physical
occupancy requires profiler permissions and is not inferred from CUDA core count.

### Shared numerical GPU (opt in)

`solver_options.general.compute_device` accepts `"cpu"` (default) or `"cuda"`.
It is independent of `dp_device` and is never forwarded to a mathematical solver.
Opening a compute session does not import CUDA. CUDA work runs in the owning
main process; CPU workers keep their original code paths.

```json
{
  "solver_options": {
    "general": {
      "use_dp": true,
      "dp_device": "cuda",
      "compute_device": "cuda",
      "algorithm_time_limit": 300
    }
  }
}
```

| dp_device | compute_device | Shared numerical coverage |
| --- | --- | --- |
| cpu | cpu | CPU defaults, including the corrected PLASMA time budget |
| cuda | cpu | Existing DP GPU batches, with host cost preparation |
| cpu | cuda | Eligible shared numerical/node phases; knapsack remains CPU |
| cuda | cuda | Eligible shared numerical/node phases and device local curves feeding the existing DP |

The local curve chain requires at least 30 problems. Direct fixed-x/fixed-r
adapters were checked for exact decisions but remain CPU in production: complete
phase measurements did not show a stable benefit. Residual-capacity dispatch
requires at least 100 nodes, 1000 node/function entries and at most 64 MiB of
device arrays. These gates are fixed, never tuned during a run. Float64 source
reductions reproduce NumPy 2.2.6's pairwise order. The curve chain retains the
2,000,000 CPU state/level limit, int32 checks and the 64 MiB padded chunk limit,
including its new buffers. Only selected alternatives are downloaded.

A GPU phase counts its complete synchronized latency exactly once, including
host preparation, first-use JIT, copies, decoding and CPU residues. CPU phases
retain their logical parallel accounting. Explicit CUDA failures propagate;
unsupported/small cases stay CPU with a coverage reason. Runs requesting compute
CUDA write separate `compute_coverage.json` artifacts, including zero coverage;
`runtime.csv` and the solution formats are unchanged.

Install the existing optional group locally with
`uv sync --locked --no-default-groups --group dev --group gpu`. CPU-only
installations need no CUDA package. Measurements and the remaining roadmap
coverage are recorded in the parent workspace under
`docs/superpowers/reports/2026-10-15-shared-gpu-compute/`.

Node operations additionally dispatch eligible dense pair scores, independent
seller replica policies, diffusion vendor evaluation, memory request masks,
buyer confirmations, and large overlapping hierarchy aggregations. Production
gates require float64 numerical inputs and at most 64 MiB per operation;
thresholds and exact coverage are recorded in the parent report's
`phase-inventory.md`. These are partial GPU paths: ordered auction/GCAA commits,
Power-of-d sampling, request/message reconstruction, custom callbacks, and
small or unsupported domains retain CPU execution. Raw prototypes that lost
complete-phase benchmarks are not selected in production.

Comparison benchmarks on heterogeneous CPUs can pin the whole process and its
workers to a homogeneous set, for example on the measured GB10 machine:

```bash
taskset -c 5-8 .venv/bin/python experiments/gpu_compute/benchmark.py \
  --config <config.json> --methods MADEA faas-diffuse faas-dual \
  --parallelism 4 --repeats 10 --output <new-directory>
```

Affinity is a benchmark setting, not an application pool policy.
`compute_coverage.json` covers the new compute operators; legacy DP GPU usage
is reported separately in the run log and merged by the benchmark harness.
A zero compute coverage flag therefore does not imply zero legacy DP work.

Frank–Wolfe shares an opt-in resident relaxation across FaaS-MAFW, FaaS-MAFW-b
and hierarchical-MAFW. Its measured production domain requires at least500
nodes,5functions,10configured iterations, finite canonical float64 arrays,
positive demand/utilization and a64MiB buffer bound. It needs compute_device
CUDA independently of use_dp; local knapsack selection still follows dp_device.
Gap reductions preserve NumPy2.2.6 buffered pairwise order; no fastmath or
unordered atomics. Setup, every synchronized iteration and final reconstruction
are fully charged phases. The last advertised price retains its original
pre-update meaning. Gains, random rounding and greedy repair remain CPU:
complete scoring measurements lost, and repair preparation did not establish
a stable complete-step benefit. Raw prototypes do not imply production coverage.
See the parent report's `frankwolfe/` directory for cold/warm phase and whole-step
measurements and all numerical/coverage limits.

### PLASMA GPU and common time budget

Exact-SB PLASMA and independent PLASMA-Welfare plans can use the existing CUDA
DP only with **both** device options set to `"cuda"` and `use_dp: true`.
`dp_device: cuda` alone keeps their original CPU path. Production batches need
at least2 supported integer-memory jobs, at least5000 estimated DP recurrence
candidates total and at least200 per eligible job on average. Expected small,
fractional-memory and device/index-limit domains stay CPU with coverage reasons;
CUDA failures propagate. Curves, hysteresis, random commit, reservations and
ordered acceptance remain host operations. Welfare uses only initial alive
nodes and pending jobs in existing conflict-free groups, including with
parallelism0; all-GPU initial jobs avoid creating a CPU pool.

PLASMA and Welfare now honor `algorithm_time_limit` on CPU and GPU using the
same step clock. `rounds_per_step` is a maximum; at least one complete round
runs, stopping between rounds. Initial Welfare plans and all synchronized GPU
preparation/JIT/transfers/reconstruction consume the budget once, without node
or core division. A full round is indivisible, so measured time may exceed the
limit by that round (plus initialization when the first round is mandatory).
Metrics use the rounds actually completed times W; future events are retained.
CPU parallel phases keep their original logical accounting.

Routing, heartbeat construction/delivery and window-state updates remain CPU.
Exact raw CUDA routing/window prototypes lost complete-phase measurements and
are not enabled in production. Stochastic SB and all routing RNG remain CPU.
Native PLASMA may retain idle replicas for margin/hysteresis, as before this
roadmap: its physical constraints differ from the centralized model's additional
minimal-replica lower bound. Benchmarks report physical feasibility and strict
centralized compatibility separately; no centralized model/validator was
changed. See `plasma/feasibility-diagnostic.json` in the parent report.
