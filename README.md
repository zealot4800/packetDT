# PacketDT

PacketDT jointly optimizes decision trees and compact flow state for programmable
data planes. SpliDT, LLSY/IIsy, NetBeacon, AdaFlow, and LEO are comparison baselines.

## Repository layout

- `src/packetdt/`: Python package and command-line entry point
- `configs/`: dataset and hardware-target configurations
- `p4/`: BMv2, Tofino, and Xilinx implementations
- `papers/`: LaTeX paper source and bibliography

Generated datasets, models, result files, P4 build output, and LaTeX build
artifacts are intentionally excluded from version control.

## Setup

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

Place each prepared dataset below `dataset/` using the directory and file names
declared in the corresponding file under `configs/datasets/`.

## Run experiments

Run one model with a dataset configuration:

```bash
./run.sh packetdt configs/datasets/cic_ids_2017.yaml
```

Other supported commands are `splidt`, `llsy`, `iisy`, `netbeacon`, `adaflow`,
`leo`, `all`, `degradation`, `all-flows`. Outputs are written to
`results/<dataset>/<model>/`.

The pipeline is training data → joint tree--state MILP → compact state encoding →
resource estimation → deployment artifact. PacketDT first trains a reference tree,
then solves exactly over a bounded neighborhood consisting of subtree pruning and
route-equivalent predicate substitutions. Macro-F1 preservation is a hard constraint.
The lexicographic objective minimizes feature-state bits, active nodes, distinct
thresholds, and depth in that order. This guarantees the optimum in the configured
neighborhood, not over all possible decision trees.

Predicate substitutions preserve branch decisions on fitting and validation samples.
The MILP jointly chooses active nodes, pruning points, predicates, retained thresholds,
and compact feature-state modes. Exact macro-F1 is enforced by evaluating each MILP
solution and adding a no-good cut for any infeasible pruning vector. Pruning may also
change at most an epsilon fraction of each reference prediction class. If the model
is infeasible, PacketDT compiles the reference unchanged; it never relaxes the budget.

`max_accuracy_loss` is epsilon in absolute macro-F1 units, default **0.001** (0.1
percentage points). A deterministic stratified 20% training holdout provides
validation data; singleton classes remain in fitting data. Test data is reserved
for final evaluation, so the validation constraint is not a test-performance guarantee.

Max features use `ceil(log2(k + 1))` bits for `k` distinct thresholds; counters and
sums use capped integers with their existing non-negative update semantics.
Compilation must reproduce the final optimized tree's predicates and paths exactly,
independently of the model-optimization budget.

The `packetdt:` section contains depth and candidate-feature limits, the
F1-loss budget, deployment metadata widths, and optional `search_candidates`
(default `0`, preserving the original single-start experiment). Weighted penalties are removed.
Each run emits only `model.pkl`, `packetdt_report.json`, and `metrics.csv`.
The model artifact contains both the trained tree and the compiler payload needed
by the P4 generator. The report compares reference and optimized performance, state,
thresholds, nodes, and depth. `reference_compact_state_bits` separates the reference
tree’s encoding savings from additional optimization savings. The report includes
resource estimates and exact-equivalence
checks. `target_feasible` includes the existing P4 backend's width limits;
`backend_limitations` explains unsupported caps without clipping the model. The compiled layout contains selected feature fields, a 16-bit fingerprint,
one initiator-direction bit, and one valid bit. Flow-scaling experiments use the
training majority class for allocation failures.

## Build P4 targets

After generating a PacketDT `model.pkl` file, use the targets documented in
[`p4/README.md`](p4/README.md). For example:

```bash
make -C p4 generate MODEL=../results/CIC-IDS-2017/packetdt/model.pkl
make -C p4 bmv2 MODEL=../results/CIC-IDS-2017/packetdt/model.pkl
```

## Build the paper

The paper requires a TeX Live installation with `latexmk`, `IEEEtran`, and the
standard AMS packages:

```bash
make -C papers
```

This creates `papers/main.pdf`. Missing experiment figures are rendered as
labeled placeholders so the draft remains buildable.

## Research status

PacketDT is an active research prototype. Logical state estimates should not be
interpreted as measured hardware savings until confirmed by the applicable
target compiler report. After changing the optimizer, regenerate all experiment
reports and paper figures before attributing saved numerical results to the MILP.

## Accuracy-constrained Pareto selection

Optional `search_candidates` controls the multi-start sweep; zero still evaluates
the MILP-optimized reference through the same final selector.

Every raw start, its MILP-optimized form, and the MILP-optimized reference
has a `candidate_id`, validation `macro_f1`, `feature_state_bits`, `tree_nodes`,
`depth`, and `num_thresholds`. Optimized forms append `:optimized` to the raw ID.
The original reference is reserved as fallback with ID `reference`.

Final selection:

1. Retain candidates with validation macro-F1 at least reference F1 minus
   `max_accuracy_loss`.
2. Remove candidates dominated on F1 (maximize), state bits (minimize), and nodes
   (minimize), with at least one strict improvement.
3. Find the best validation F1 on the Pareto frontier and retain only models within
   `max_accuracy_loss` of it. Within this accuracy band, select by fewest nodes,
   then fewest feature-state bits, then depth, then highest validation F1.
   Candidate ID breaks otherwise exact ties deterministically.
4. If none is accuracy-feasible, select the actual original reference tree.

There is no trade-off score. Bounded hierarchical coefficients implement the stated
lexicographic MILP objective exactly. Fitting quality and reference-prediction preservation
remain internal optimization constraints, but are not final selection
gates for independently trained starts. Hardware resources and target feasibility
are still estimated and reported, not used to override this selection rule.
Selected compact execution is checked exactly on the selection observations;
held-out evaluation occurs only after the model is selected.

`packetdt_report.json` includes top-level `reference_f1`, `selected_f1`, `f1_loss`
(reference minus selected, possibly negative), candidate counts, selected resource
metrics, and `selected_candidate_id`. These F1 fields refer to validation; held-out
F1 remains under `evaluation`. `search.candidates` contains all metrics and IDs,
and feasible/frontier ID lists make the decision auditable. Counts include raw and
optimized forms and the MILP-optimized reference, but exclude the fallback.
`model.pkl` also stores the selected ID alongside the exact model.

Run without replacing the paper's saved baseline:

```bash
env -u LD_LIBRARY_PATH PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python3 - <<'PYCODE'
from pathlib import Path
from packetdt.config import load_experiment_config
from packetdt.packetdt import PacketDT
config = load_experiment_config('configs/experiments/cic_ids_2017_multistart.yaml')
PacketDT(config).run(Path('results/CIC-IDS-2017/packetdt_pareto'))
PYCODE
```

Plot that exact run (98 candidates plus reference and selected PacketDT):

```bash
env -u LD_LIBRARY_PATH MPLCONFIGDIR=/tmp/packetdt-mpl python3 papers/plot_packetdt_state_scatter.py --model-dir results/CIC-IDS-2017/packetdt_pareto
```

The plot reads selection metrics directly from the report and checks the selected
ID and model coordinates against `model.pkl`. It always includes the selected row;
random sampling affects only gray background points. The displayed CSV retains the
same `candidate_id`. Without `--model-dir`, a modern default PacketDT report is used
automatically; old reports retain the legacy sweep path. Historical saved reports
are not rewritten to imply that they used the new selection policy.

### Memory-bounded Pareto runs

The selector stores all candidate metric records but retains full models only for
currently feasible Pareto alternatives. Equivalent F1/state/node triples retain
only the depth/ID tie-break winner. This preserves the final selection and report
counts while avoiding memory growth proportional to all generated trees. The
report records `search.peak_retained_models`; progress is printed every 25 starts.

For the paper experiment, run:

```bash
env -u LD_LIBRARY_PATH python3 papers/run_packetdt_pareto.py
```

This Linux runner defaults to 100 starting trees, uses one compute thread, and
applies a 4 GiB process address-space limit. Use `--starts 1000` for the full sweep.
The limit includes library mappings as well as resident allocations. If it is
exceeded, the run fails instead of increasing its allocation without bound. The
limit does not cap memory used by other applications or promise a particular RSS.
After completion, plot the same saved selection without retraining:

```bash
env -u LD_LIBRARY_PATH MPLCONFIGDIR=/tmp/packetdt-mpl python3 papers/plot_packetdt_state_scatter.py --model-dir results/CIC-IDS-2017/packetdt_pareto
```

Completed MILP optimizations are cached under `results/plots/packetdt_search_cache`.
Cache identity includes the optimizer source, fitting/validation observations,
epsilon, ordered feature list, candidate ID, and starting tree. Atomic cache writes
avoid reusing partially written results after interruption. Selection is recomputed
from all metrics on every run; the cache never substitutes a previously selected
winner. The cache contains locally generated pickle files and should not be replaced
with files from untrusted sources. No cache is used by default outside this runner.
