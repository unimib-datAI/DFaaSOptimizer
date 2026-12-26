# Original hierarchical auction · Section IV.B

Run from the root of the DFaaSOptimizer checkout that includes this directory.
This distribution was tested with commit `5bb859f` on
`feat/uv-migration-and-extended-tests`. It includes the hierarchy, the outer
loops for each method, a separate registry, a command-line runner and tests.
It uses the checkout's first-level solvers, local optimizers, experiment
utilities and Python environment. Communication metrics require the three
manuscript names registered in `utils/communication.py`.

## Run the experiment

From the repository root, list the distinct methods and run the included
one-step example on 30 nodes and 5 functions. The example uses the CPU
dynamic-programming solver and the repository's harmonization data.

```sh
uv run --locked python hierarchical-original/run.py --list
uv run --locked python hierarchical-original/run.py --all
```

Run selected methods on an existing configuration with an explicit output directory.

```sh
uv run --locked python hierarchical-original/run.py \
  --methods hierarchical-original-madea hierarchical-original-one-shot hierarchical-original-MAFW \
  --config hierarchical-original/example.json --output solutions/paper-check
```

The example writes to `solutions/hierarchical-original/<method>/<timestamp>/`.
Each run stores `config.json`, `obj.csv`, `runtime.csv`, `termination_condition.csv`
and the solution CSVs. The runner prints the output path for each method.
Custom configurations use their own `base_solution_folder`. Relative paths in
custom files are interpreted from the working directory. Use `-j 2` for two
workers and `--plot` for figures.

The runner always uses the Section IV.B auction. The saved fields
`hierarchy_method` and `hierarchy_policy` identify the canonical method and
the manuscript implementation. Input configurations remain unchanged.

## CUDA aggregation

Set `solver_options.general.compute_device` to `"cuda"` and run with
`uv run --locked --group gpu`. The `dp_device` option controls the local
dynamic programming solver independently.

All twelve methods use the same CUDA kernel for residual demand and free
tokens. Each round recomputes the token totals in `int64`. Pricing uses
these totals directly, with no second token sum on the CPU. The repository
dispatches each reduction to CUDA for at least 500 structures, 250,000
node memberships and 5 functions, with a working set of at most 64 MiB
and `int64` or `float64` inputs. Other cases, including the 30-node
example, use CPU aggregation.

## Methods

Manuscript names start with `hierarchical-original`. They are distinct from
the historical identifiers in the top-level `methods.py`. Use the names below
for the CLI, registry and analysis. The solver uses the same identifier in
result paths, configurations, the obj.csv header and communication metrics.

| Name | First-level coordination | Rounds at each higher level | Local plan or final refinement |
| --- | --- | --- | --- |
| `hierarchical-original` | One-shot | Single | LSP |
| `hierarchical-original-one-shot` | One-shot | Repeated | LSP |
| `hierarchical-original-one-shot-detailed` | One-shot | Repeated | LSP_detailed |
| `hierarchical-original-one-shot-pg` | One-shot | Repeated | PG |
| `hierarchical-original-madea-legacy` | Interleaved MADeA | Single | LSP |
| `hierarchical-original-madea-cycles` | Complete MADeA cycles | Single | LSP |
| `hierarchical-original-madea-cycles-detailed` | Complete MADeA cycles | Single | LSP_detailed |
| `hierarchical-original-madea` | Complete MADeA cycles | Repeated | LSP |
| `hierarchical-original-madea-detailed` | Complete MADeA cycles | Repeated | LSP_detailed |
| `hierarchical-original-madea-pg` | Complete MADeA cycles | Repeated | PG |
| `hierarchical-original-MAFW` | Frank-Wolfe | Repeated | LSP |
| `hierarchical-original-MAFW-PG` | Frank-Wolfe | Repeated | PG |

The `legacy` suffix identifies the interleaved MADeA loop. It uses the same
paper auction as the other methods. PG is a final potential-game refinement.
The CLI accepts four additional names and runs each distinct method once.

| Alias | Method |
| --- | --- |
| `hierarchical-original-madea-level-cycles` | `hierarchical-original-madea` |
| `hierarchical-original-madea-level-cycles-pg` | `hierarchical-original-madea-pg` |
| `hierarchical-original-frank-wolfe` | `hierarchical-original-MAFW` |
| `hierarchical-original-frank-wolfe-pg` | `hierarchical-original-MAFW-PG` |

## Implementation choices

- `hierarchical_original/structures.py` constructs one-hop neighborhoods,
  forms larger sets from adjacent structures and computes structure prices.
  Level 2 trades on the one-hop sets. `max_hierarchy_depth` includes the
  initial flat auction. A depth of 1 disables higher-level trading.
- `engine.py` computes a structure price from the mean node price and
  congestion. `hierarchy_eta` overrides the congestion coefficient for the
  hierarchy alone. The example sets it to 0.3 and keeps the initial auction's
  coefficient at zero. If omitted, the hierarchy uses the scalar or schedule
  in `solver_options.auction.eta`. Only positive bid margins compete.
- Each physical buyer uses the highest bid available through its memberships.
  Equal margins favor the buyer with fewer eligible physical sellers, then
  node and function IDs. Physical flows always stay on one-hop edges.
- Each seller may request extra replicas once per hierarchy pass, when
  eligible bids require more capacity. Its local optimizer manages shared RAM.
- `market.py` tracks node-owned tokens. A strictly higher margin can displace
  an earlier grant on the same seller and function during the same hierarchy
  pass. The previous buyer recovers its demand. Flows already agreed on entry
  stay fixed. These tie and preemption rules resolve choices left open in IV.B.
- `one_shot.py`, `madea.py`, `cycles.py` and `frank_wolfe.py` implement
  the four outer loops. `methods.py` binds the variants and aliases.

## Other entry points

With DFaaSOptimizer and `hierarchical-original` on the Python import path,
call `hierarchical_original.run(name, config, parallelism=0)` or use the
`hierarchical_original.METHODS` mapping. Both return the result directory.

For nanoFaaS, install `nanofaas-sim` on the executable path or set
`solver_options.node_model.command` in a node-model configuration.

```sh
uv run --locked python hierarchical-original/run.py --all --node-model \
  -c local_optimizers/node_model/example/config.json --output solutions/paper-nodes
```

This runs nine methods. The three detailed variants already supply their
local plan through LSP_detailed. The existing communication metrics are
available for those three detailed methods.

## Tests

```sh
uv run --locked python -m pytest -q hierarchical-original/tests
```

The tests cover all twelve methods, the CLI, overlap, role constraints,
replica growth, time limits, and displacement of earlier reservations.
The 19-node appendix case checks both orderings of the competing buyers.

To compare token sums and structure prices with the CPU on an NVIDIA GPU,
run the following test. For a simulation, replace `DFAAS_TEST_CUDA=1`
with `NUMBA_ENABLE_CUDASIM=1`.

```sh
DFAAS_TEST_CUDA=1 uv run --locked --group gpu python -m pytest -q \
  hierarchical-original/tests/test_original_token_aggregation.py
```
