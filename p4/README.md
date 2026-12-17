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

The P4 programs report `MATCH`, `ALLOCATED`, or `FALLBACK_COLLISION` in the
result shim of tagged packets (see below). `state_valid` remains clear for
fallback results. Allocation, fingerprint mismatch, collision, and fallback
counters, and packet and byte counts per class (`class_packets`), are
available through each target's control plane.

## Forwarding

The three programs forward packets the same way; only the control-plane
tables decide where they go. Every table starts empty, so the switch drops all
traffic until routes or MAC entries are installed.

1. **Router MAC.** `rmac` (exact on the destination MAC, action `set_routed`)
   lists the switch's own MAC addresses.
2. **IPv4 routing.** An IPv4 frame sent to a router MAC is looked up in
   `ipv4_lpm` (LPM on the destination address).
   `ipv4_forward(src_mac, next_hop_mac, port)` rewrites both MAC addresses,
   decrements the TTL, recomputes the header checksum, and sends the packet
   to `port`. The packet is dropped when no route matches, when the TTL is 1
   or less, when the header checksum is wrong, or when the header carries
   options (no slow path exists for them).
3. **Bridging.** Every other frame is looked up in `l2_dmac` (exact on the
   destination MAC): `l2_forward(port)`, or on BMv2 and Tofino
   `flood(group)`, which replicates to a multicast group configured in the
   target's packet replication engine. A flooded copy is never sent back out
   of its ingress port. Unknown destinations are dropped.
4. **Class policy.** After classification, `class_policy` (exact on the
   class ID and `state_valid`) selects `forward_untagged` (the default),
   `forward_tagged`, or `drop_class`. Packets leave without the result shim
   unless `forward_tagged` is selected, so ordinary hosts receive unchanged
   frames. A tagged packet carries the shim (EtherType `0x88b5`) between
   Ethernet and IPv4. A switch removes a shim it receives and adds a new one
   only by its own policy.

Target-specific details:

- **BMv2** (`p4/bmv2/packetdt.p4`): all tables are in `PacketDTIngress`.
  The ports are BMv2 port numbers; `flood` uses `mc_mgrp_create`
  multicast groups.
- **Tofino** (`p4/tofino/packetdt.p4`): `rmac`, `ipv4_lpm` and `l2_dmac`
  are in `SwitchIngress`. On Tofino 1 the classification table fills the last
  ingress stage, so the class result is bridged to egress, where
  `SwitchEgress.class_policy` and `SwitchEgress.class_packets` act on it.
  Ports are device ports (`PortId_t`), and `flood` uses PRE multicast groups.
  In the model simulation only device port 0 (Tofino 1) or 8 (Tofino 2)
  exists, so routes and MAC entries point there.
- **Xilinx** (`p4/xilinx/packetdt.p4`): Vitis Networking P4 has no egress
  port, so the chosen port is written to the user metadata field
  `egress_port` and drops set `standard_metadata.drop`. The shell that
  carries the packet streams must send each packet to `egress_port`; the
  current `project-only` topology passes one stream through and does not yet
  read the metadata. A single pipeline cannot replicate packets, so there is
  no `flood`; broadcast MACs need an `l2_dmac` entry. `ipv4_lpm` holds up to
  32 distinct prefix lengths (`num_masks`).

For example, on BMv2 (`simple_switch_CLI`), with router MAC
`00:00:00:00:01:00`, a host network 10.0.2.0/24 behind port 2, and tagging
for class 3:

```text
table_add PacketDTIngress.rmac set_routed 00:00:00:00:01:00 =>
table_add PacketDTIngress.ipv4_lpm ipv4_forward 10.0.2.0/24 => 00:00:00:00:01:00 00:00:00:00:02:02 2
table_add PacketDTIngress.l2_dmac l2_forward 00:00:00:00:02:02 => 2
mc_mgrp_create 1
mc_node_create 0 1 2 3
mc_node_associate 1 0
table_add PacketDTIngress.l2_dmac flood ff:ff:ff:ff:ff:ff => 1
table_add PacketDTIngress.class_policy forward_tagged 3 1 =>
```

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
To write machine-readable resource logs for either target, pass
`BF_P4C_FLAGS=-g` to the corresponding `make -C p4` target.
