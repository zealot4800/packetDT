from __future__ import annotations

import math
from dataclasses import dataclass

from .config import TargetConfig

BITS_PER_MB = 8_000_000


@dataclass(frozen=True)
class TargetProfile:
    name: str
    feature_width: int
    node_id_width: int
    num_ma_units: int
    bookkeeping_stages: int
    iat_bookkeeping_stages: int
    tcam_capacity_mb: float
    state_memory_mb: float
    resubmission_bits_per_pkt: int
    resubmission_bw_gbps: float
    tcam_entry_width_bits: int
    tcam_entries_per_block: int
    tcam_blocks_per_stage: int
    sram_bits_per_stage: int
    register_word_bits: int

    @classmethod
    def from_config(cls, config: TargetConfig) -> "TargetProfile":
        return cls(**config.__dict__)


@dataclass
class ResourceReport:
    tree_nodes: int | None = None
    num_thresholds: int | None = None
    feature_table_entries: int = 0
    tree_table_entries: int = 0
    total_table_entries: int = 0
    tcam_blocks: int = 0
    tcam_stages: int = 0
    tcam_capacity_mb: float = 0.0
    tcam_memory_mb: float = 0.0
    feature_state_bits: int | None = None
    metadata_bits: int | None = None
    logical_entry_bits: int | None = None
    aligned_entry_bits: int | None = None
    register_words_per_flow: int | None = None
    estimated_flow_capacity: int | None = None
    within_tcam_capacity: bool = True
    within_stage_budget: bool = True
    within_backend_limits: bool = True
    target_feasible: bool = True


def allocated_tcam_entries(entries: int, key_width_bits: int, target: TargetProfile) -> int:
    rounded_entries = max(target.tcam_entries_per_block, math.ceil(entries / target.tcam_entries_per_block) * target.tcam_entries_per_block)
    width_blocks = max(1, math.ceil(key_width_bits / target.tcam_entry_width_bits))
    return rounded_entries * width_blocks


def tcam_stage_count(entries: int, key_width_bits: int, target: TargetProfile) -> int:
    allocated = allocated_tcam_entries(entries, key_width_bits, target)
    per_stage = target.tcam_entries_per_block * target.tcam_blocks_per_stage
    return max(1, math.ceil(allocated / per_stage))


def tcam_block_count(entries: int, key_width_bits: int, target: TargetProfile) -> int:
    allocated = allocated_tcam_entries(entries, key_width_bits, target)
    return math.ceil(allocated / target.tcam_entries_per_block)


def tcam_memory_bits(entries: int, key_width_bits: int, target: TargetProfile) -> int:
    return allocated_tcam_entries(entries, key_width_bits, target) * target.tcam_entry_width_bits


def aligned_register_entry_bits(logical_bits: int, word_bits: int = 32) -> int:
    return max(word_bits, math.ceil(logical_bits / word_bits) * word_bits)


def register_words_per_flow(aligned_bits: int, target: TargetProfile) -> int:
    return max(1, math.ceil(aligned_bits / target.register_word_bits))


def estimated_flow_capacity(memory_mb: float, aligned_bits: int) -> int:
    return int((memory_mb * BITS_PER_MB) // aligned_bits)


def state_update_stages(num_stateful_features: int, target: TargetProfile) -> int:
    return max(0, math.ceil(num_stateful_features / 4))


def _tree_report(
    target: TargetProfile,
    num_features: int,
    tree_entries: int,
    feature_entries: int = 0,
    extra_stages: int = 0,
    state_bits: int | None = None,
    metadata_bits: int | None = None,
    key_width_bits: int | None = None,
) -> ResourceReport:
    key_width = key_width_bits or (target.node_id_width + max(1, num_features) * target.feature_width)
    feature_stages = tcam_stage_count(feature_entries, key_width, target) if feature_entries else 0
    tree_stages = tcam_stage_count(max(1, tree_entries), key_width, target)
    stages = feature_stages + tree_stages + extra_stages
    blocks = tcam_block_count(max(1, tree_entries), key_width, target)
    if feature_entries:
        blocks += tcam_block_count(feature_entries, key_width, target)
    tcam_bits = 0
    if feature_entries:
        tcam_bits += tcam_memory_bits(feature_entries, key_width, target)
    tcam_bits += tcam_memory_bits(max(1, tree_entries), key_width, target)
    tcam_memory_mb = tcam_bits / BITS_PER_MB
    within_tcam_capacity = tcam_memory_mb <= target.tcam_capacity_mb
    within_stage_budget = stages <= target.num_ma_units
    logical_bits = None
    aligned_bits = None
    words = None
    capacity = None
    if state_bits is not None:
        logical_bits = state_bits + (metadata_bits or 0)
        aligned_bits = aligned_register_entry_bits(logical_bits, target.register_word_bits)
        words = register_words_per_flow(aligned_bits, target)
        capacity = estimated_flow_capacity(target.state_memory_mb, aligned_bits)
    return ResourceReport(
        feature_table_entries=feature_entries,
        tree_table_entries=tree_entries,
        total_table_entries=feature_entries + tree_entries,
        tcam_blocks=blocks,
        tcam_stages=stages,
        tcam_capacity_mb=target.tcam_capacity_mb,
        tcam_memory_mb=tcam_memory_mb,
        feature_state_bits=state_bits,
        metadata_bits=metadata_bits,
        logical_entry_bits=logical_bits,
        aligned_entry_bits=aligned_bits,
        register_words_per_flow=words,
        estimated_flow_capacity=capacity,
        within_tcam_capacity=within_tcam_capacity,
        within_stage_budget=within_stage_budget,
        target_feasible=within_tcam_capacity and within_stage_budget,
    )


def estimate_splidt_resources(target: TargetProfile, num_features: int, feature_entries: int, tree_entries: int) -> ResourceReport:
    # SpliDT time-shares k feature registers across partitions; metadata carries
    # the active subtree/window bookkeeping needed to reuse those registers.
    feature_state_bits = num_features * target.feature_width
    metadata_bits = target.node_id_width + target.feature_width + (target.iat_bookkeeping_stages * target.feature_width)
    extra_stages = target.bookkeeping_stages + target.iat_bookkeeping_stages + state_update_stages(num_features, target)
    report = _tree_report(
        target,
        num_features,
        tree_entries,
        feature_entries,
        extra_stages=extra_stages,
        state_bits=feature_state_bits,
        metadata_bits=metadata_bits,
    )
    report.within_backend_limits = False
    report.target_feasible = False
    return report


def estimate_llsy_resources(
    target: TargetProfile,
    feature_ranges: tuple[int, ...],
    code_widths: tuple[int, ...],
    classification_rules: int,
    stateful_features: int = 0,
) -> ResourceReport:
    """Lower-bound TCAM cost for IIsy's feature and classification tables.

    A logical feature interval may need several physical TCAM range entries.
    Target feasibility therefore requires a real switch backend.
    """
    if len(feature_ranges) != len(code_widths):
        raise ValueError("feature table and code widths must align")
    feature_blocks = sum(tcam_block_count(count, target.feature_width, target) for count in feature_ranges)
    code_key_width = sum(code_widths)
    classification_blocks = tcam_block_count(classification_rules, code_key_width, target)
    total_blocks = feature_blocks + classification_blocks
    feature_stages = math.ceil(feature_blocks / target.tcam_blocks_per_stage)
    classification_stages = math.ceil(classification_blocks / target.tcam_blocks_per_stage)
    stages = feature_stages + classification_stages
    if stateful_features:
        stages += target.bookkeeping_stages + state_update_stages(stateful_features, target)
    state_bits = stateful_features * target.feature_width
    aligned_bits = aligned_register_entry_bits(state_bits, target.register_word_bits) if state_bits else None
    memory_mb = total_blocks * target.tcam_entries_per_block * target.tcam_entry_width_bits / BITS_PER_MB
    return ResourceReport(
        feature_table_entries=sum(feature_ranges),
        tree_table_entries=classification_rules,
        total_table_entries=sum(feature_ranges) + classification_rules,
        tcam_blocks=total_blocks,
        tcam_stages=stages,
        tcam_capacity_mb=target.tcam_capacity_mb,
        tcam_memory_mb=memory_mb,
        feature_state_bits=state_bits,
        metadata_bits=0,
        logical_entry_bits=state_bits if state_bits else None,
        aligned_entry_bits=aligned_bits,
        register_words_per_flow=register_words_per_flow(aligned_bits, target) if aligned_bits else None,
        estimated_flow_capacity=estimated_flow_capacity(target.state_memory_mb, aligned_bits) if aligned_bits else None,
        within_tcam_capacity=memory_mb <= target.tcam_capacity_mb,
        within_stage_budget=stages <= target.num_ma_units,
        within_backend_limits=False,
        target_feasible=False,
    )


def estimate_netbeacon_resources(
    target: TargetProfile,
    programs: list[object],
    num_flow_features: int,
    num_phases: int,
    num_classes: int,
    max_phase: int,
) -> ResourceReport:
    """Lower-bound storage for phase-qualified range-mark tables and flows."""
    phase_bits = max(1, math.ceil(math.log2(num_phases + 2)))
    feature_entries = sum(program.feature_table_entries for program in programs)
    tree_entries = sum(len(program.rules) for program in programs)
    feature_blocks = sum(
        tcam_block_count(len(thresholds), target.feature_width + phase_bits, target)
        for program in programs for thresholds in program.thresholds if thresholds
    )
    feature_widths: dict[str, int] = {}
    for program in programs:
        for feature, thresholds in zip(program.features, program.thresholds):
            feature_widths[feature] = max(feature_widths.get(feature, 0), len(thresholds))
    mark_width = sum(feature_widths.values())
    tree_blocks = tcam_block_count(max(1, tree_entries), phase_bits + max(1, mark_width), target)
    blocks = feature_blocks + tree_blocks
    tcam_mb = blocks * target.tcam_entries_per_block * target.tcam_entry_width_bits / BITS_PER_MB
    feature_stages = max(1, math.ceil(feature_blocks / target.tcam_blocks_per_stage))
    model_stages = math.ceil(tree_blocks / target.tcam_blocks_per_stage)
    stages = feature_stages + model_stages + state_update_stages(num_flow_features, target)
    # IPv4 five-tuple, last-seen time, phase counter, class, and determined bit.
    # Feature accumulators may need more registers than one word per feature.
    counter_bits = max(1, max_phase.bit_length())
    metadata_bits = 104 + 32 + counter_bits + max(1, math.ceil(math.log2(max(2, num_classes)))) + 1
    state_bits = num_flow_features * target.feature_width
    aligned_bits = aligned_register_entry_bits(state_bits + metadata_bits, target.register_word_bits)
    within_memory = tcam_mb <= target.tcam_capacity_mb
    within_stages = stages <= target.num_ma_units and tree_blocks <= target.tcam_blocks_per_stage
    return ResourceReport(
        feature_table_entries=feature_entries,
        tree_table_entries=tree_entries,
        total_table_entries=feature_entries + tree_entries,
        tcam_blocks=blocks,
        tcam_stages=stages,
        tcam_capacity_mb=target.tcam_capacity_mb,
        tcam_memory_mb=tcam_mb,
        feature_state_bits=state_bits,
        metadata_bits=metadata_bits,
        logical_entry_bits=state_bits + metadata_bits,
        aligned_entry_bits=aligned_bits,
        register_words_per_flow=register_words_per_flow(aligned_bits, target),
        estimated_flow_capacity=estimated_flow_capacity(target.state_memory_mb, aligned_bits),
        within_tcam_capacity=within_memory,
        within_stage_budget=within_stages,
        within_backend_limits=False,
        target_feasible=False,
    )


def estimate_adaflow_resources(
    target: TargetProfile,
    num_features: int,
    num_flow_features: int,
    tree_entries: int,
    max_phase: int,
) -> ResourceReport:
    # Packet-level fields are read from packet headers; only selected flow-level
    # features consume per-flow feature registers. Metadata is a lower bound:
    # the full paper design also stores flow IDs and timeout timestamps.
    counter_bits = max(1, math.ceil(math.log2(max_phase + 1)))
    state_bits = num_flow_features * target.feature_width + counter_bits
    metadata_bits = 1  # PrioritySketch's per-flow priority flag.
    extra_stages = target.bookkeeping_stages + state_update_stages(num_flow_features, target)
    report = _tree_report(
        target, num_features, tree_entries, extra_stages=extra_stages,
        state_bits=state_bits, metadata_bits=metadata_bits,
    )
    report.within_backend_limits = False
    report.target_feasible = False
    return report


def plan_leo_layout(max_depth: int, max_leaves: int, subtree_nodes: int) -> list[dict[str, int]]:
    """Plan the paper's flattened (D, L, F) tree layers with a leaf table.

    Each execution layer budgets ALUs across up to L tree states. A switch
    compiler would also need SetLeaf and NoOp actions for shorter paths.
    """
    if max_depth < 1 or not 2 <= max_leaves <= 1 << max_depth:
        raise ValueError("invalid LEO (depth, leaves) class")
    if subtree_nodes not in (1, 3):
        raise ValueError("LEO subtree_nodes must be 1 or 3")
    layers: list[dict[str, int]] = []
    states = 1
    remaining = max_depth
    while remaining:
        levels = min(remaining, 2 if subtree_nodes == 3 else 1)
        nodes = (1 << levels) - 1
        layers.append({
            "layer": len(layers) + 1,
            "tree_states": states,
            "alu_tables_per_bank": nodes,
            "entries_per_bank": nodes * states,
        })
        states = min(max_leaves, states * (nodes + 1))
        remaining -= levels
    layers.append({
        "layer": len(layers) + 1,
        "tree_states": states,
        "alu_tables_per_bank": 0,
        "entries_per_bank": states,
    })
    return layers


def estimate_leo_resources(
    target: TargetProfile, num_features: int, max_depth: int,
    max_leaves: int, subtree_nodes: int = 3,
) -> ResourceReport:
    """Class-wide lower-level table estimate, including two update banks.

    This is a layout estimate, not a successful P4 compilation or a proof of
    target feasibility. Per-table TCAM block rounding is included.
    """
    layers = plan_leo_layout(max_depth, max_leaves, subtree_nodes)
    key_width = target.node_id_width + subtree_nodes
    blocks = 0
    stages = 0
    entries = 0
    layers_fit = True
    for layer in layers:
        table_count = layer["alu_tables_per_bank"] or 1
        table_entries = layer["tree_states"]
        layer_blocks = 2 * table_count * tcam_block_count(table_entries, key_width, target)
        blocks += layer_blocks
        stages += 1
        layers_fit = layers_fit and layer_blocks <= target.tcam_blocks_per_stage
        entries += 2 * layer["entries_per_bank"]
    tcam_mb = blocks * target.tcam_entries_per_block * target.tcam_entry_width_bits / BITS_PER_MB
    # The paper places flow registers in ingress and tree lookups in egress.
    flow_stages = target.bookkeeping_stages + state_update_stages(num_features, target)
    stages = max(stages, flow_stages)
    state_bits = num_features * target.feature_width
    # The active bank is one global register bit; subtree ID is packet metadata.
    # Neither is repeated in each flow's feature-register entry.
    metadata_bits = 0
    aligned_bits = aligned_register_entry_bits(state_bits + metadata_bits, target.register_word_bits)
    capacity = estimated_flow_capacity(target.state_memory_mb, aligned_bits)
    within_memory = tcam_mb <= target.tcam_capacity_mb
    within_stages = layers_fit and stages <= target.num_ma_units
    return ResourceReport(
        tree_table_entries=entries,
        total_table_entries=entries,
        tcam_blocks=blocks,
        tcam_stages=stages,
        tcam_capacity_mb=target.tcam_capacity_mb,
        tcam_memory_mb=tcam_mb,
        feature_state_bits=state_bits,
        metadata_bits=metadata_bits,
        logical_entry_bits=state_bits + metadata_bits,
        aligned_entry_bits=aligned_bits,
        register_words_per_flow=register_words_per_flow(aligned_bits, target),
        estimated_flow_capacity=capacity,
        within_tcam_capacity=within_memory,
        within_stage_budget=within_stages,
        within_backend_limits=False,
        target_feasible=False,
    )


def estimate_packetdt_resources(
    target: TargetProfile,
    tree_entries: int,
    feature_state_bits: int,
    num_features: int,
    *,
    fingerprint_bits: int,
    direction_bits: int,
    valid_bits: int,
    tree_nodes: int,
    num_thresholds: int,
    within_backend_limits: bool = True,
) -> ResourceReport:
    """Estimate the exact canonical PacketDT entry, excluding global counters."""
    metadata_bits = fingerprint_bits + direction_bits + valid_bits
    report = _tree_report(
        target,
        num_features,
        tree_entries,
        extra_stages=state_update_stages(num_features, target),
        state_bits=feature_state_bits,
        metadata_bits=metadata_bits,
        # The preserved P4 backend has six 16-bit range keys, including unused
        # fields fixed to zero. Compact register widths do not shrink these keys.
        key_width_bits=6 * 16,
    )
    report.tree_nodes = tree_nodes
    report.num_thresholds = num_thresholds
    report.within_backend_limits = within_backend_limits
    report.target_feasible = report.target_feasible and within_backend_limits
    return report
