"""Typed experiment configuration loaded from configs/datasets/*.yaml."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

SECTIONS = ("dataset", "experiment", "scaling", "splidt", "llsy", "netbeacon",
            "adaflow", "leo", "packetdt")


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    root: str
    label_column: str
    flow_id_column: str
    window_column: str
    phase_column: str
    packet_column: str
    full_flow_file: str
    partition_file_pattern: str
    phase_file: str
    packet_file: str

    @property
    def directory(self) -> Path:
        return Path(self.root) / self.name

    @property
    def metadata_columns(self) -> tuple[str, ...]:
        """Identifier columns that are never model features."""
        return (self.flow_id_column, self.window_column, self.phase_column,
                self.packet_column, "Packet ID")

    def partition_file(self, num_partitions: int) -> str:
        return self.partition_file_pattern.format(num_partitions=num_partitions)


@dataclass(frozen=True)
class TargetConfig:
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
    tcam_entry_width_bits: int = 44
    tcam_entries_per_block: int = 512
    tcam_blocks_per_stage: int = 24
    register_word_bits: int = 32


@dataclass(frozen=True)
class ScalingConfig:
    requested_flows: tuple[int, ...]


@dataclass(frozen=True)
class SpliDTConfig:
    hypermapper: dict[str, Any]
    partition_counts: tuple[int, ...]


@dataclass(frozen=True)
class BasicTreeConfig:
    max_depth: int
    max_features: int


@dataclass(frozen=True)
class LLSYConfig:
    max_depth: int
    packet_index: int


@dataclass(frozen=True)
class NetBeaconConfig(BasicTreeConfig):
    phases: tuple[int, ...]
    determination_thresholds: tuple[float, ...]
    long_flow_cutoff: int
    stateless_features: tuple[str, ...]


@dataclass(frozen=True)
class AdaFlowConfig:
    max_depth: int
    trigger_packet: int
    phase_delta: int
    num_dense_phases: int
    determination_threshold: float

    @property
    def dense_phases(self) -> set[int]:
        return {self.trigger_packet + index * self.phase_delta
                for index in range(self.num_dense_phases)}


@dataclass(frozen=True)
class LeoConfig(BasicTreeConfig):
    max_leaves: int
    subtree_nodes: int


@dataclass(frozen=True)
class PacketDTConfig(BasicTreeConfig):
    max_accuracy_loss: float = 0.001
    total_time_limit_seconds: float = 7200.0
    fingerprint_bits: int = 16
    direction_bits: int = 1
    valid_bits: int = 1
    reference_depths: tuple[int, ...] = ()
    min_samples_leaf_values: tuple[int, ...] = (1,)
    max_leaf_nodes_values: tuple[int, ...] = (1024,)
    class_weight_powers: tuple[float, ...] = (1.0,)
    ccp_alpha_values: tuple[float, ...] = (0.0,)
    class_costs: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("reference_depths", "min_samples_leaf_values", "max_leaf_nodes_values"):
            values = getattr(self, name)
            if (not isinstance(values, tuple) or (name != "reference_depths" and not values)
                    or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in values)
                    or len(set(values)) != len(values)):
                raise ValueError(f"packetdt.{name} must contain unique positive integers")
        if any(depth > self.max_depth for depth in self.reference_depths):
            raise ValueError("packetdt.reference_depths must not exceed max_depth")
        if any(limit < 2 for limit in self.max_leaf_nodes_values):
            raise ValueError("packetdt.max_leaf_nodes_values must be at least two")
        for name in ("class_weight_powers", "ccp_alpha_values"):
            values = getattr(self, name)
            if (not isinstance(values, tuple) or not values
                    or any(not _is_finite_number(v) or v < 0 for v in values)
                    or len(set(values)) != len(values)):
                raise ValueError(f"packetdt.{name} must contain unique finite non-negative numbers")
        if any(power > 1 for power in self.class_weight_powers):
            raise ValueError("packetdt.class_weight_powers must be between zero and one")
        if (not isinstance(self.class_costs, dict)
                or any(not isinstance(label, str) or not label
                       or not _is_finite_number(cost) or cost <= 0
                       for label, cost in self.class_costs.items())):
            raise ValueError("packetdt.class_costs must map class names to finite positive costs")


@dataclass(frozen=True)
class ExperimentConfig:
    path: Path
    dataset: DatasetConfig
    target: TargetConfig
    seed: int
    scaling: ScalingConfig
    splidt: SpliDTConfig
    llsy: LLSYConfig
    netbeacon: NetBeaconConfig
    adaflow: AdaFlowConfig
    leo: LeoConfig
    packetdt: PacketDTConfig


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML file must contain a mapping: {path}")
    return data


def _is_finite_number(value: Any) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value))


def _positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_float(value: Any, name: str) -> float:
    if not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return float(value)


def _positive_int_tuple(values: Any, name: str) -> tuple[int, ...]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{name} must be a non-empty list")
    return tuple(_positive_int(item, name) for item in values)


def _strictly_increasing(values: tuple[int, ...]) -> bool:
    return tuple(sorted(set(values))) == values


def _dataset(raw: dict[str, Any]) -> DatasetConfig:
    names = [item.name for item in fields(DatasetConfig)]
    missing = [name for name in names if name not in raw]
    if missing:
        raise ValueError(f"dataset section missing: {', '.join(missing)}")
    dataset = DatasetConfig(**{name: str(raw[name]) for name in names})
    for filename in (dataset.full_flow_file, dataset.phase_file, dataset.packet_file,
                     dataset.partition_file(1)):
        if Path(filename).name != filename or not filename.endswith(".pkl"):
            raise ValueError(f"dataset file name must be a local .pkl file: {filename}")
    return dataset


def load_target_config(path: str | Path, target_name: str) -> TargetConfig:
    raw = _read_yaml(path)
    if target_name not in raw:
        raise ValueError(f"target '{target_name}' not found in {path}")
    target = raw[target_name] or {}
    integers = ("feature_width", "node_id_width", "num_ma_units", "bookkeeping_stages",
                "iat_bookkeeping_stages", "resubmission_bits_per_pkt")
    numbers = ("tcam_capacity_mb", "state_memory_mb", "resubmission_bw_gbps")
    return TargetConfig(
        name=target_name,
        **{name: _positive_int(target.get(name), name) for name in integers},
        **{name: _positive_float(target.get(name), name) for name in numbers},
    )


def _scaling(raw: dict[str, Any]) -> ScalingConfig:
    flows = _positive_int_tuple(raw.get("requested_flows"), "scaling.requested_flows")
    if not _strictly_increasing(flows):
        raise ValueError("scaling.requested_flows must be unique and strictly increasing")
    return ScalingConfig(requested_flows=flows)


def _splidt(raw: Any) -> SpliDTConfig:
    if not isinstance(raw, dict) or set(raw) != {"hypermapper", "partition_counts"}:
        raise ValueError("splidt must contain partition_counts and hypermapper.scenario settings inline")
    counts = _positive_int_tuple(raw["partition_counts"], "splidt.partition_counts")
    if (not _strictly_increasing(counts)
            or any(isinstance(n, bool) or not 2 <= n <= 7 for n in counts)):
        raise ValueError("splidt.partition_counts must be unique increasing counts between 2 and 7")
    hypermapper = raw["hypermapper"]
    if not isinstance(hypermapper, dict) or set(hypermapper) != {"scenario"}:
        raise ValueError("splidt.hypermapper must contain scenario")
    scenario = hypermapper["scenario"]
    if not isinstance(scenario, dict):
        raise ValueError("splidt.hypermapper.scenario must be a mapping")
    prefix = "splidt.hypermapper.scenario"
    for name in ("optimization_iterations", "evaluations_per_optimization_iteration"):
        value = scenario.get(name)
        if isinstance(value, bool):
            raise ValueError(f"{prefix}.{name} must be a positive integer")
        _positive_int(value, f"{prefix}.{name}")
    doe = scenario.get("design_of_experiment")
    if not isinstance(doe, dict):
        raise ValueError(f"{prefix}.design_of_experiment must be a mapping")
    samples = doe.get("number_of_samples")
    if isinstance(samples, bool):
        raise ValueError("SpliDT initial number_of_samples must be a positive integer")
    _positive_int(samples, f"{prefix}.design_of_experiment.number_of_samples")
    return SpliDTConfig(hypermapper=hypermapper, partition_counts=counts)


def _llsy(raw: dict[str, Any]) -> LLSYConfig:
    return LLSYConfig(
        max_depth=_positive_int(raw.get("max_depth"), "llsy.max_depth"),
        packet_index=_positive_int(raw.get("packet_index"), "llsy.packet_index"),
    )


def _netbeacon(raw: dict[str, Any]) -> NetBeaconConfig:
    phases = _positive_int_tuple(raw.get("phases"), "netbeacon.phases")
    if any(phase & (phase - 1) for phase in phases):
        raise ValueError("netbeacon.phases must contain powers of two")
    if not _strictly_increasing(phases):
        raise ValueError("netbeacon.phases must be unique and strictly increasing")
    thresholds_raw = raw.get("determination_thresholds", [0.8] * len(phases))
    if not isinstance(thresholds_raw, (list, tuple)) or len(thresholds_raw) != len(phases):
        raise ValueError("netbeacon.determination_thresholds must match netbeacon.phases")
    thresholds = tuple(float(value) for value in thresholds_raw)
    if any(not math.isfinite(value) or not 0 < value <= 1 for value in thresholds):
        raise ValueError("netbeacon.determination_thresholds must be in (0, 1]")
    stateless = raw.get("stateless_features", ["Dst Port"])
    if (not isinstance(stateless, (list, tuple)) or not stateless
            or any(not isinstance(value, str) or not value for value in stateless)):
        raise ValueError("netbeacon.stateless_features must be a nonempty list of names")
    if len(set(stateless)) != len(stateless):
        raise ValueError("netbeacon.stateless_features must be unique")
    return NetBeaconConfig(
        max_depth=_positive_int(raw.get("max_depth"), "netbeacon.max_depth"),
        max_features=_positive_int(raw.get("max_features"), "netbeacon.max_features"),
        phases=phases,
        determination_thresholds=thresholds,
        long_flow_cutoff=_positive_int(raw.get("long_flow_cutoff", max(phases)), "netbeacon.long_flow_cutoff"),
        stateless_features=tuple(stateless),
    )


def _adaflow(raw: dict[str, Any]) -> AdaFlowConfig:
    threshold = float(raw.get("determination_threshold", 0.8))
    if not 0 < threshold <= 1:
        raise ValueError("adaflow.determination_threshold must be in (0, 1]")
    integers = ("max_depth", "trigger_packet", "phase_delta", "num_dense_phases")
    return AdaFlowConfig(
        **{name: _positive_int(raw.get(name), f"adaflow.{name}") for name in integers},
        determination_threshold=threshold,
    )


def _leo(raw: dict[str, Any]) -> LeoConfig:
    max_depth = _positive_int(raw.get("max_depth"), "leo.max_depth")
    max_features = _positive_int(raw.get("max_features"), "leo.max_features")
    max_leaves = _positive_int(raw.get("max_leaves", min(1 << max_depth, 1024)), "leo.max_leaves")
    if max_leaves < 2 or max_leaves > 1 << max_depth:
        raise ValueError("leo.max_leaves must be between 2 and 2**leo.max_depth")
    subtree_nodes = _positive_int(raw.get("subtree_nodes", 3), "leo.subtree_nodes")
    if subtree_nodes not in (1, 3):
        raise ValueError("leo.subtree_nodes must be 1 or 3")
    return LeoConfig(max_depth, max_features, max_leaves, subtree_nodes)


def _packetdt(raw: dict[str, Any]) -> PacketDTConfig:
    defaults = {item.name: item.default for item in fields(PacketDTConfig)}
    unknown = set(raw) - set(defaults)
    if unknown:
        raise ValueError(f"unknown packetdt parameters: {sorted(unknown)}")
    loss = raw.get("max_accuracy_loss", defaults["max_accuracy_loss"])
    if not _is_finite_number(loss) or loss < 0:
        raise ValueError("packetdt.max_accuracy_loss must be finite and non-negative")
    if loss > 1:
        raise ValueError("packetdt.max_accuracy_loss must be in [0, 1]")
    limit = raw.get("total_time_limit_seconds", defaults["total_time_limit_seconds"])
    if not _is_finite_number(limit) or limit <= 0:
        raise ValueError("packetdt.total_time_limit_seconds must be finite and positive")
    options: dict[str, Any] = {"max_accuracy_loss": float(loss),
                               "total_time_limit_seconds": float(limit)}
    for name in ("reference_depths", "min_samples_leaf_values", "max_leaf_nodes_values",
                 "class_weight_powers", "ccp_alpha_values"):
        values = raw.get(name, defaults[name])
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"packetdt.{name} must be a list")
        options[name] = tuple(values)
    options["class_costs"] = raw.get("class_costs", {})
    # The P4 targets fix the metadata layout of a flow-state entry.
    for name in ("fingerprint_bits", "direction_bits", "valid_bits"):
        if raw.get(name, defaults[name]) != defaults[name]:
            raise ValueError(f"packetdt.{name} must be {defaults[name]} for the P4 targets")
    return PacketDTConfig(
        max_depth=_positive_int(raw.get("max_depth"), "packetdt.max_depth"),
        max_features=_positive_int(raw.get("max_features"), "packetdt.max_features"),
        **options,
    )


def load_experiment_config(path: str) -> ExperimentConfig:
    config_path = Path(path)
    raw = _read_yaml(config_path)
    for section in SECTIONS:
        if section not in raw:
            raise ValueError(f"config missing required section: {section}")

    experiment = raw["experiment"] or {}
    target_path = Path(str(experiment.get("target_config", "../targets/tofino.yaml")))
    if not target_path.is_absolute():
        target_path = config_path.parent / target_path
    return ExperimentConfig(
        path=config_path,
        dataset=_dataset(raw["dataset"]),
        target=load_target_config(target_path, str(experiment.get("target", ""))),
        seed=_positive_int(experiment.get("seed"), "experiment.seed"),
        scaling=_scaling(raw["scaling"] or {}),
        splidt=_splidt(raw["splidt"] or {}),
        llsy=_llsy(raw["llsy"] or {}),
        netbeacon=_netbeacon(raw["netbeacon"] or {}),
        adaflow=_adaflow(raw["adaflow"] or {}),
        leo=_leo(raw["leo"] or {}),
        packetdt=_packetdt(raw["packetdt"] or {}),
    )
