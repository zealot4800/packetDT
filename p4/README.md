# StateDT P4 targets

The generator converts a StateDT `compiler.json` artifact into the shared P4
entry layout under `p4/common/`. Override `MODEL` when the artifact is not at
the default path.

```bash
make -C p4 generate MODEL=../results/CIC-IDS-2017/statedt/compiler.json
make -C p4 bmv2 MODEL=../results/CIC-IDS-2017/statedt/compiler.json
make -C p4 xilinx MODEL=../results/CIC-IDS-2017/statedt/compiler.json
make -C p4 tofino MODEL=../results/CIC-IDS-2017/statedt/compiler.json \
  BF_P4C=/path/to/p4c-barefoot
```

The P4 programs report `MATCH`, `ALLOCATED`, or `FALLBACK_COLLISION`.
`state_valid` remains clear for fallback results. Allocation, fingerprint
mismatch, collision, and fallback counters are available through each target's
control plane.
