# Nodes that decide with the nanoFaaS node model

`NodeModel` is a local optimizer (see [`local_optimizers`](../__init__.py)): it answers for the nodes while an
algorithm of the project decides, for every node and function, how many requests stay local, how many go to each
neighbour and how many to the cloud. The algorithm does not change:

| Method | Algorithm | With its linear local optimizer |
|---|---|---|
| `MADEA-one-shot-node-model` | `decentralized_auction.py` | `MADEA-one-shot-detailed` |
| `MADEA2-one-shot-node-model`, `MADEA2-b-one-shot-node-model` | `madea2.py` | `FaaS-MADeA(1s)` with the rules of MADEA2 |
| `Greedy-RR-node-model` | `decentralized_greedy_rr.py` | `Greedy-RR` |
| `hierarchical-one-shot-node-model` | `hierarchical_auction/runner.py` | `hierarchical-one-shot-detailed` |
| `FaaS-MAGCAA-node-model` | `decentralized_gcaa.py` | `FaaS-MAGCAA` |
| `MADEA-node-model` | `run_faasmadea.py` | `MADEA-detailed` |
| `MADEA2-node-model`, `MADEA2-b-node-model` | `madea2.py` | `FaaS-MADeA` with the rules of MADEA2 |
| `hierarchical-madea-node-model` | `hierarchical_auction/madea_level_cycles_runner.py` | `hierarchical-madea-detailed` |
| `hierarchical-madea-cycles-node-model` | `hierarchical_auction/madea_cycles_runner.py` | `hierarchical-madea-cycles-detailed` |
| `FaaS-MADiG-node-model` (diffusion) | `decentralized_diffusion.py` | `FaaS-MADiG` |
| `FaaS-MAPoD-node-model` (power of d) | `decentralized_powerd.py` | `FaaS-MAPoD` |
| `FaaS-MALD-node-model` (dual) | `decentralized_dual.py` | `FaaS-MALD` |
| `hierarchical-madea-legacy-node-model` | `hierarchical_auction/madea_runner.py` | `HierarchicalMADeA` |
| `FaaS-MABR-S-node-model`, `-R-`, `-O-` (best response) | `decentralized_bestresponse.py` | `FaaS-MABR-S`, `-R`, `-O` |
| `FaaS-MAPG-S-node-model`, `-R-` (potential games) | `decentralized_potentialgame.py` | `FaaS-MAPG-S`, `-R` |
| `FaaS-MAFW-node-model`, `Hierarchical-MAFW-node-model` (Frank-Wolfe) | `decentralized_frankwolfe.py`, `hierarchical_frankwolfe.py` | `FaaS-MAFW`, `Hierarchical-MAFW` |
| `FaaS-MACrO-node-model` | `run_faasmacro.py` | `FaaS-MACrO` |
| `Plasma-node-model`, `Plasma-Welfare-node-model` | `plasma/answering.py` | `Plasma`, `Plasma-Welfare` |
| `MADEA-pg-node-model`, `MADEA-one-shot-pg-node-model`, `MADEA2-one-shot-pg-node-model`, `MADEA2-b-one-shot-pg-node-model`, `hierarchical-one-shot-pg-node-model`, `hierarchical-madea-pg-node-model`, `MAFW-PG-node-model`, `Hierarchical-MAFW-PG-node-model` | the algorithm, then `madea_pg.py` | the same methods with `-PG` |

The centralized methods and COORDINATED are not here: one solver decides for all the nodes together, with the
formula of the replicas inside its constraints, and no node answers.

What changes is the answer of each node:

| | `Linear` | `NodeModel` |
|---|---|---|
| A function on a node | Replicas, each with a fixed capacity | One container, with a concurrency, a CPU quota and memory |
| What a node can serve | replicas × `max_utilization` / `demand` | What keeps **all** its functions within their p95 and mean queue, for a performance model of the node |
| "Start more replicas" | More replicas | More requests in parallel, only if they let it serve more |
| Traffic nobody bought | Goes to the cloud | Stays local if it is worth it, otherwise goes to the cloud |

The model is `node-predict` of [nanofaas-simulator-rust](https://github.com/miciav/nanofaas-simulator-rust);
its command `nanofaas-sim node-plan` answers for one node at a time. No part looks at all the nodes together.
Rules of a node:

- quotas are multiples of 0.2 CPU; quotas and memory take at most 80% of the node;
- a node chooses the concurrency first. The smallest quota follows from it (all the requests in parallel
  must end within the longest p95) and grows only if the traffic needs it;
- what a node decided on its own can grow during the rounds, never shrink: neighbours get what is left.

## Run the example

```sh
# in nanofaas-simulator-rust
cargo build --release --locked

# here; solver_options.node_model.command in the configuration is the path of nanofaas-sim (default: from PATH)
PATH="$PATH:/path/to/nanofaas-simulator-rust/target/release" \
  uv run python -m local_optimizers.node_model.runner \
    -c local_optimizers/node_model/example/config.json    # --algorithm for the others: --help lists them
```

Three nodes and two functions, for two time steps. In the first step the first node is asked for more than
twice the CPU it may assign: it keeps all of `matrix` and little of `memory`, sells most of the rest and sends
what is left to the cloud.

## Input: `nodes.json`

`NodeModel` needs an instance with real nodes: `"instance_type": "materialized"` and, in the folder `path`,
`nodes.json` beside the usual files.

- `functions`: for each one the measured profile (`cost_s` CPU-seconds of a request, `overhead_s`, `handoff_s`,
  `shared_core_slowdown`, `memory`), its limits (`p95_max_s`, `queued_max` = mean requests in the queue) and the
  value of a request: `alpha` served locally, `beta` served by a neighbour, `gamma` cost of the cloud, `lost`
  cost of a lost one.
- `nodes`: CPUs, physical cores, speed, places in the queue, longest wait, memory, `neighbours` (positions of
  other nodes in this list, from 0), and `load` for each time step in multiples of `flow_step` (0.1 requests
  per second: 140 is 14 requests per second).
- `settings` (blocks of CPU, shares, `flow_step`, `max_concurrency`) and `check` (duration and seed of the
  final simulation) may be left out: the example has the default values.

After changing `nodes.json`, write the other files again, so that every method solves the same instance:

```sh
uv run python -m local_optimizers.node_model.instance local_optimizers/node_model/example/three_nodes
```

For the linear methods a replica is a container with one request at a time, of the largest memory it uses.

## Output

The same files as the other methods; `replicas` is the concurrency. In addition `node_model.json`, by time step:

- `nodes`: for each node and function concurrency, quota, memory, requests per second kept, bought, sold to each
  neighbour and sent to the cloud, what the model expects (`predicted`) and what the simulator of the node
  measures with that plan (`simulated`): latency, queue, CPU, memory, part of the requests lost;
  an open container without requests has only its memory;
- `value`: value of the plan, expected and simulated. For each node and function it divides by the load, then
  takes the mean, as the objective of the project does: a function almost without requests counts as much as an overloaded one;
- `value_per_request`: the same value divided by all the requests; `traffic`: shares by destination; `rounds`;
- `over_limit`: functions beyond one of their limits in the simulation, even by little.

`obj.csv` has the objective of the other methods, which does not count lost requests.

## What neighbours are worth

`benefit.py`: five nodes from 1 to 8 CPUs, 20 random cases per row, p95 within 1 s and mean queue within 2. All
the values are measured by the simulator of the node; 1 is every request served locally. The first value of each
pair is `value`, the second `value_per_request`.

`MADEA-one-shot-node-model`:

| Cases | Alone | With neighbours | Requests lost | Functions over a limit | Longest p95 |
|---|---:|---:|---:|---:|---:|
| 5 functions, random loads | 0.66 / 0.66 | 0.75 / 0.73 | 0% | 4% | 1.3 s |
| 10 functions, random loads | 0.50 / 0.58 | 0.63 / 0.68 | 0% | 4% | 1.4 s |
| 5 functions, two nodes overloaded | 0.67 / 0.41 | 0.76 / 0.51 | 0% | 3% | 1.3 s |
| 10 functions, two nodes overloaded | 0.51 / 0.33 | 0.65 / 0.41 | 0% | 3% | 1.4 s |

`Greedy-RR-node-model`, on the same cases:

| Cases | Alone | With neighbours | Requests lost | Functions over a limit | Longest p95 |
|---|---:|---:|---:|---:|---:|
| 5 functions, random loads | 0.66 / 0.66 | 0.75 / 0.73 | 0% | 3% | 1.3 s |
| 10 functions, random loads | 0.50 / 0.58 | 0.61 / 0.67 | 0.01% | 4% | 1.6 s |
| 5 functions, two nodes overloaded | 0.67 / 0.41 | 0.76 / 0.50 | 0% | 3% | 1.3 s |
| 10 functions, two nodes overloaded | 0.51 / 0.33 | 0.63 / 0.41 | 0% | 2% | 1.5 s |

The auction is a little better in six of the eight values and needs 10-12 rounds instead of 3.

`hierarchical-one-shot-node-model` has the values of `MADEA-one-shot-node-model` (the means differ by less than
0.001, a single case by 0.02 at most, for better or for worse). Its higher levels sell something in about half of
the cases, but to the same direct neighbours that the first level reaches.

`FaaS-MAGCAA-node-model`, on the same cases and with at most 100 rounds:

| Cases | Alone | With neighbours | Requests lost | Functions over a limit | Longest p95 |
|---|---:|---:|---:|---:|---:|
| 5 functions, random loads | 0.66 / 0.66 | 0.73 / 0.71 | 0% | 3% | 1.3 s |
| 10 functions, random loads | 0.50 / 0.58 | 0.60 / 0.64 | 0% | 3% | 1.5 s |
| 5 functions, two nodes overloaded | 0.67 / 0.41 | 0.75 / 0.47 | 0% | 1% | 1.3 s |
| 10 functions, two nodes overloaded | 0.51 / 0.33 | 0.63 / 0.38 | 0% | 2% | 1.4 s |

It sells less than the auction, for reasons that are in the algorithm and not in the nodes:

- a node never opens new places for its neighbours: it only sells what its own containers have left;
- a buyer asks for one request (a `flow_step`) per function in each round, always from its best neighbour, and
  the capacity it sees also counts what that neighbour has already sold. When the neighbour is full it is
  refused until the rounds end, and never asks another one. With `"residual_blackboard": true` in
  `solver_options.gcaa` it sees the capacity really left: 0.75 / 0.72, 0.61 / 0.65, 0.75 / 0.47 and 0.64 / 0.39,
  in 27-38 rounds.

The other algorithms, on the same cases:

| Cases | Alone | `MADEA` | `MADEA2`, `MADEA2-b` | `FaaS-MADiG` | `FaaS-MAPoD` | `FaaS-MALD` |
|---|---:|---:|---:|---:|---:|---:|
| 5 functions, random loads | 0.66 / 0.66 | 0.76 / 0.73 | 0.76 / 0.73 | 0.75 / 0.73 | 0.75 / 0.73 | 0.75 / 0.73 |
| 10 functions, random loads | 0.50 / 0.58 | 0.64 / 0.68 | 0.64 / 0.68 | 0.62 / 0.68 | 0.62 / 0.68 | 0.62 / 0.68 |
| 5 functions, two nodes overloaded | 0.67 / 0.41 | 0.76 / 0.51 | 0.76 / 0.51 | 0.76 / 0.51 | 0.76 / 0.51 | 0.76 / 0.51 |
| 10 functions, two nodes overloaded | 0.51 / 0.33 | 0.66 / 0.41 | 0.66 / 0.41 | 0.63 / 0.41 | 0.63 / 0.41 | 0.65 / 0.41 |

- They lose at most 0.01% of the requests; 2-4% of the functions are over a limit; the longest p95 is 1.4 s for MADEA
  and 1.6 s for the last three. They end in 12-17 rounds in the mean, the dual in 3; but in each round of the dual buyers and
  sellers exchange prices up to 50 times: 68 exchanges per case in the mean, 151 at most (24 cases).
- MADEA is the best of these in `value`, by up to 0.01 over the one-shot auction: a better offer can take the place of
  a worse one. `value_per_request` rises by less than 0.004.
- MADEA2 has the values of MADEA (the means differ by at most 0.002). Its buyers say what their requests are worth
  and `node-plan` gives the free memory to the best ones for each byte, but the places that a seller opens while it
  answers to its bids follow the order of the bids, not that rule. Here every request is worth the same; also in 20
  cases with functions worth from 0.2 to 2 the means of MADEA and MADEA2 are equal, and so are those of the two
  one-shot auctions: that rule opens less than one place per case, and without it `value` is the same (0.766). `MADEA2-one-shot-node-model` and its variant b have the values of `MADEA-one-shot-node-model`
  (the means differ by at most 0.001).
- `hierarchical-madea-node-model` and `hierarchical-madea-cycles-node-model` have the values of `MADEA-node-model`
  (the means differ by at most 0.001) in 23-28 rounds instead of 12-14: MADEA already sells what can be sold, and in 24
  of these cases the higher levels sold nothing. They reach only the same direct neighbours.
- In diffusion and power of d a buyer sees what it can really obtain: the capacity left and what the neighbour serves
  of less useful requests. In the original methods it also sees what is already sold, as in FaaS-MAGCAA: with
  `"residual_blackboard": false` 0.3% of the load stays without a neighbour although one still has room (24 of these
  cases), and with 10 functions `value` is lower by 0.01.

The rest of the algorithms, on the same cases (MACrO with at most 30 iterations):

| Cases | Best response, potential games | `frank-wolfe` | `macro`, greedy | `macro`, MILP | `plasma` | `plasma-welfare` |
|---|---:|---:|---:|---:|---:|---:|
| 5 functions, random loads | 0.75 / 0.73 | 0.75 / 0.74 | 0.75 / 0.73 | 0.77 / 0.74 | 0.74 / 0.72 | 0.77 / 0.72 |
| 10 functions, random loads | 0.62 / 0.68 | 0.62 / 0.69 | 0.62 / 0.67 | 0.66 / 0.69 | 0.58 / 0.65 | 0.64 / 0.66 |
| 5 functions, two nodes overloaded | 0.76 / 0.51 | 0.76 / 0.54 | 0.75 / 0.49 | 0.78 / 0.51 | 0.74 / 0.51 | 0.78 / 0.48 |
| 10 functions, two nodes overloaded | 0.64 / 0.41 | 0.64 / 0.43 | 0.63 / 0.40 | 0.68 / 0.42 | 0.59 / 0.40 | 0.67 / 0.39 |

- MACrO with the MILP has the best `value` of all, and `frank-wolfe` the best `value_per_request`. The first counts
  every function of a node the same, so it rewards who serves many small functions; the second counts the requests.
  For this reason `plasma-welfare` is second in `value` and below the others per request.
- They lose at most 0.01% of the requests; 2-4% of the functions are over a limit; the longest p95 is 1.7 s.
- Best response and potential games end in 3 rounds, Frank-Wolfe in 5, in 0.3 s; PLASMA always takes its 20 rounds,
  1.5 s; MACrO takes 25 iterations in the mean, 7 s with the greedy rule and 9 s with the MILP (Gurobi).
- The variants of best response and potential games differ by at most 0.02 in every row, those of Frank-Wolfe by 0.002.
- The `-pg` variants have the values of the algorithms they refine (the means are equal, a single case differs by 0.003
  at most): here a request is worth the same with every neighbour, so there is no better place to move it to.

With all of them, neighbours never made one of these cases worse. "Over a limit" is by more than 10%: the model is
wrong by a few percent.

The plans of `MADEA-one-shot-detailed` on the same cases, with its replicas as places of one container:

| Cases | Value | Requests lost | Functions over a limit | Longest p95 |
|---|---:|---:|---:|---:|
| 5 functions, random loads | 0.93 / 0.88 | 6% | 34% | 3.6 s |
| 10 functions, random loads | 0.94 / 0.91 | 4% | 34% | 4.8 s |
| 5 functions, two nodes overloaded | 0.67 / 0.23 | 38% | 37% | 5.0 s |
| 10 functions, two nodes overloaded | 0.69 / 0.20 | 40% | 37% | 5.7 s |

It counts the memory but not the CPU, so it keeps almost everything. With random loads its value is higher than
above: it respects neither the limits of the functions nor the 80% of the CPUs, and the value has no term for a
slow answer. With two overloaded nodes it loses about 40% of the requests and each request is worth half; `value`
hides it, because most of its pairs are on the three idle nodes.

The first three methods take about 0.2 s with 5 functions and 0.5-0.6 s with 10, if the nodes work in parallel
(Apple M3 Pro, without the final check), and so do the dual and the one-shot of MADEA2. MADEA, MADEA2, diffusion and
power of d take up to four times as long, because they ask the nodes something in every round, and the hierarchical
MADEA almost twice as long as MADEA. `FaaS-MAGCAA-node-model` takes 1-3 s, because of its 100 rounds.

## What some algorithms do with these nodes

- **Best response, potential games.** A node keeps what its plan says and chooses again only where to send the rest. It
  asks the sellers for what is new; what they refuse stays where it was. A seller whose buyer leaves gets the room
  back, but never a smaller quota.
- **Frank-Wolfe.** All the functions of a node share its room: a request of a function takes one part of what the node
  could serve of that function alone. The rounded flows are then proposed to the nodes, that have the last word.
- **FaaS-MACrO.** There are no offers: each node says how many requests it wants to forward, and the coordinator assigns
  them. The prices of the functions change at each iteration, the nodes plan again with them, and the best iteration
  counts. The coordinator is the one of the project, with the room announced by the nodes in place of replicas and
  memory: the MILP, or the greedy one if `solver_options.coordinator` has a `sorting_rule`, as in the example, that so
  needs no solver. What a node refuses is assigned again to the others.
- **PLASMA.** Each window exchanges all the traffic again, and what a node keeps is not part of it. Instead of choosing
  its replicas again (and taking some away), a node opens places for what its neighbours still forward (`k_sb` rounds
  apart, 0 = never). It needs windows with `W` = 1.
- **PLASMA-Welfare.** Only what nobody serves is for sale: the original can also move work a node already serves.
- **`-PG`.** The moves start from the last agreements of the nodes, because they cannot go back to those of the best
  round; the better of the two solutions is returned.

## When the rounds end

Many algorithms go on as long as somebody opens new places. A node closes the places that nobody uses and can open
them again at the next round: if it is asked the same in the same state, `grow` does not count them as new.
In `MADEA2-b` what the buyers say changes at each round, and 2 of the 80 cases still take 100 rounds, with the values of
the others.

A node also has almost always some memory left, even if it is useless, and its neighbours would ask for it forever. So
with a `local_optimizer` of the caller diffusion and power of d also end when the best solution has not improved for
`patience` + 1 rounds, almost as the auctions do. Without it they end as before.

## Limits

- The places that the nodes open are closed as soon as any seller is asked for something. Where the nodes move in turn
  (best response, potential games) the last ones can find them closed already: seen in one of the 80 cases, with a
  `value` lower by 0.003.
- With quotas of 0.2 and 0.4 CPUs the simulator was compared with real nodes one function at a time only: mean error
  on the p95 of 9% on Intel, 11% on AMD and 5% on ARM. Several functions together were measured from 0.5 up.
- What a node sells is bounded by the limits of its functions, not by the requests it may lose: with a `p95_max_s`
  longer than `deadline_s` a neighbour can make things worse.
- There is no network time: a far neighbour can only be made less convenient with `latency_weight`.
- One time step at a time, with a constant load: queues and warm containers do not pass to the next step.
- No GPU (`dp_device` and `compute_device` change nothing here) and no `communication_metrics`.
- These methods run on their own and are not in `methods.py`: the tests of that list run every method on
  instances without `nodes.json`.

## Files and tests

`optimizer.py` has what the nodes decide, `node_plan.py` the call to the simulator, `runner.py` the run and the
report, `instance.py` the instances, `benefit.py` the comparison above. In Python:

```python
from local_optimizers.node_model import runner
runner.run(config, 0, algorithm=decentralized_greedy_rr.run)  # any algorithm with a local_optimizer
```

`tests/test_local_optimizers.py` checks that with nodes that answer with the linear formula each algorithm takes
the decisions it takes with `Linear`. The tests with the real nodes need `NANOFAAS_SIM=/path/to/nanofaas-sim`.
