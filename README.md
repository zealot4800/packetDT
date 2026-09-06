# PacketDT

PacketDT evaluates stateful decision-tree designs for programmable data planes.
It includes the StateDT decision-sufficient state synthesizer, comparison model
runners, P4 implementations, experiment configurations, and the paper source.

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
./run.sh statedt configs/datasets/cic_ids_2017.yaml
```

Other supported commands are `splidt`, `llsy`, `iisy`, `netbeacon`, `adaflow`,
`leo`, `all`, `degradation`, `all-flows`, and `example`. Outputs are written to
`results/<dataset>/<model>/`.

StateDT supports explicitly registered monotonic `max`, non-negative `counter`,
and non-negative `sum` feature semantics. It preserves exact predicate,
prediction, and decision-path agreement for the unchanged decision tree; it
does not perform epsilon-loss or capacity-aware model selection.

Each StateDT run emits `compiler.json`, `state_report.json`, and
`state_report.txt` alongside `model.pkl` and `metrics.csv`. The compiled state
layout contains synthesized feature fields, a 16-bit fingerprint, one
initiator-direction bit, and one valid bit. Allocation failures use the
configured explicit fallback instead of another flow's occupied state.

## Build P4 targets

After generating a StateDT `compiler.json` file, use the targets documented in
[`p4/README.md`](p4/README.md). For example:

```bash
make -C p4 generate MODEL=../results/CIC-IDS-2017/statedt/compiler.json
make -C p4 bmv2 MODEL=../results/CIC-IDS-2017/statedt/compiler.json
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
target compiler report.
