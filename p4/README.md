# PacketDT P4 targets

## Vitis Networking P4 on Alveo U55C

The FPGA path uses the packet parser in `p4/xilinx/packetdt.p4` and an RTL
`UserExtern` for atomic bidirectional flow lookup, six feature updates, and
tree inference. The P4 and RTL integration came from the adjacent
`machineLearningP4` project. The generated RTL tree here uses this repository's
CIC-IDS-2018 `model_p4.pkl`: 73 nodes, 37 leaves, ten classes, and a 52-bit
flow entry. The generator rejects a model whose state layout does not match
the RTL. The older CIC-IDS-2017 RTL tree is not used.

On a machine with Vivado 2024.2, Vitis Networking P4 2.2, a valid P4 compiler
license, the U55C platform, and the adjacent `machineLearningP4` framework:

```bash
make -C p4 xilinx
./p4/tools/xilinx/build.sh project-only
```

`make` writes compiler metadata to `p4/build/xilinx/packetdt.json`. The
project command verifies IP generation and RTL integration. Set
`P4FPGA_FRAMEWORK_DIR` if the framework is installed elsewhere. This P4 design
exposes 512-bit AXI4-Stream ingress and egress. A full board build from the
reference topology fails IO placement because those streams are exposed as
physical pins; they need a shell connection. The reference repository's
packet-stream P4 project has the same limitation.

The generator reads the compiler payload stored in the PacketDT P4 variant and
writes shared P4 includes under `p4/common/`. For CIC-IDS-2018, train the
hardware variant once, then compile both targets:

```bash
./run.sh packetdt-p4 configs/datasets/cic_ids_2018.yaml
make -C p4 bmv2
make -C p4 tofino BF_P4C=../TofinoSwitch/open-p4studio/install/bin/p4c
```

The original ten-feature comparison remains at
`results/CIC-IDS-2018/packetdt/model.pkl`. It uses externally computed
snapshots and cannot run in the current online P4 pipeline. The separate
`model_p4.pkl` uses the six features that this pipeline updates from packets.
Its training uses depth at most 10 and one optimization start. Its own F1 and
resource report are in `packetdt_p4_report.json`; compare that metric with the
ten-feature model's metric rather than treating them as the same classifier.
BMv2 JSON is written to `p4/build/bmv2/packetdt.json`; Tofino compilation
uses `p4/build/tofino/`. Set `MODEL=/absolute/path/to/model_p4.pkl` to select
another compatible model. For Tofino 2 use the `tofino2` make target.

The P4 programs report `MATCH`, `ALLOCATED`, or `FALLBACK_COLLISION`.
`state_valid` remains clear for fallback results. Allocation, fingerprint
mismatch, collision, and fallback counters are available through each target's
control plane.

## Tofino model simulation

Run these commands from the PacketDT repository root. The launcher defaults to
the Open P4 Studio installation at `../TofinoSwitch/open-p4studio`. Set `SDE`
and `SDE_INSTALL` when it is installed elsewhere. Generated P4 includes stay in
`p4/common/`; the compiled program and switch configuration stay in
`p4/build/tofino/` or `p4/build/tofino2/`. The launcher maps `veth0`/`veth1`
to device port 0 on Tofino 1 and device port 8 on Tofino 2, using the port
maps in `p4/tofino/`.

Select Tofino 1 (the default) or Tofino 2 in every terminal, then build the
generated model-specific P4 and its switch configuration:

```bash
export PACKETDT_TOFINO_TARGET=tofino   # or tofino2
./p4/tofino/run_sim.sh build
```

Create the model's veth pair once. This step prompts for sudo because it
creates network interfaces:

```bash
./p4/tofino/run_sim.sh setup
```

Then keep the model and `bf_switchd` running in separate terminals. The SDE
launchers prompt for sudo:

```bash
# Terminal 1
./p4/tofino/run_sim.sh model

# Terminal 2
./p4/tofino/run_sim.sh switchd
```

Useful overrides are `PACKETDT_MODEL`, `PACKETDT_PORTS`,
`PACKETDT_TOFINO_TARGET`, and `PACKETDT_TOFINO_BUILD_DIR`.
The build directory override applies to both compilation and simulation.
Historical compiler resource results for the CIC-IDS-2017 model are in
[`p4/tofino/RESOURCE_REPORT.md`](tofino/RESOURCE_REPORT.md). To regenerate
machine-readable resource logs for either target, pass `BF_P4C_FLAGS=-g` to
the corresponding `make -C p4` target.
