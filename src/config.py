from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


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
    sram_bits_per_stage: int = 32 * 1024 * 1024
    register_word_bits: int = 32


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
        for name in ('reference_depths', 'min_samples_leaf_values', 'max_leaf_nodes_values'):
            values = getattr(self, name)
            if (not isinstance(values, tuple) or (name != 'reference_depths' and not values)
                    or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in values)
                    or len(set(values)) != len(values)):
                raise ValueError(f'packetdt.{name} must contain unique positive integers')
        if any(depth > self.max_depth for depth in self.reference_depths):
            raise ValueError('packetdt.reference_depths must not exceed max_depth')
        if any(limit < 2 for limit in self.max_leaf_nodes_values):
            raise ValueError('packetdt.max_leaf_nodes_values must be at least two')
        for name in ('class_weight_powers', 'ccp_alpha_values'):
            values = getattr(self, name)
            if (not isinstance(values, tuple) or not values
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(v) or v < 0 for v in values)
                    or len(set(values)) != len(values)):
                raise ValueError(f'packetdt.{name} must contain unique finite non-negative numbers')
        if any(power > 1 for power in self.class_weight_powers):
            raise ValueError('packetdt.class_weight_powers must be between zero and one')
        if (not isinstance(self.class_costs, dict)
                or any(not isinstance(label, str) or not label
                       or isinstance(cost, bool) or not isinstance(cost, (int, float))
                       or not math.isfinite(cost) or cost <= 0
                       for label, cost in self.class_costs.items())):
            raise ValueError('packetdt.class_costs must map class names to finite positive costs')


@dataclass(frozen=True)
class ScalingConfig:
    requested_flows: tuple[int, ...]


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


def _dataset_config(raw: dict[str, Any]) -> DatasetConfig:
    required = [
        "name",
        "root",
        "label_column",
        "flow_id_column",
        "window_column",
        "phase_column",
        "packet_column",
        "full_flow_file",
        "partition_file_pattern",
        "phase_file",
        "packet_file",
    ]
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"dataset section missing: {', '.join(missing)}")
    filenames = [
        raw["full_flow_file"],
        raw["phase_file"],
        raw["packet_file"],
        raw["partition_file_pattern"].format(num_partitions=1),
    ]
    for filename in filenames:
        if Path(filename).name != filename or not filename.endswith(".pkl"):
            raise ValueError(f"dataset file name must be a local .pkl file: {filename}")
    return DatasetConfig(**{key: str(raw[key]) for key in required})


def load_target_config(path: str | Path, target_name: str) -> TargetConfig:
    raw = _read_yaml(path)
    if target_name not in raw:
        raise ValueError(f"target '{target_name}' not found in {path}")
    target = raw[target_name] or {}
    return TargetConfig(
        name=target_name,
        feature_width=_positive_int(target.get("feature_width"), "feature_width"),
        node_id_width=_positive_int(target.get("node_id_width"), "node_id_width"),
        num_ma_units=_positive_int(target.get("num_ma_units"), "num_ma_units"),
        bookkeeping_stages=_positive_int(target.get("bookkeeping_stages"), "bookkeeping_stages"),
        iat_bookkeeping_stages=_positive_int(target.get("iat_bookkeeping_stages"), "iat_bookkeeping_stages"),
        tcam_capacity_mb=_positive_float(target.get("tcam_capacity_mb"), "tcam_capacity_mb"),
        state_memory_mb=_positive_float(target.get("state_memory_mb"), "state_memory_mb"),
        resubmission_bits_per_pkt=_positive_int(target.get("resubmission_bits_per_pkt"), "resubmission_bits_per_pkt"),
        resubmission_bw_gbps=_positive_float(
            target.get("resubmission_bw_gbps", target.get("resubmission_bw_Gbps")),
            "resubmission_bw_gbps",
        ),
    )


def _basic(raw: dict[str, Any], section: str) -> BasicTreeConfig:
    return BasicTreeConfig(
        max_depth=_positive_int(raw.get("max_depth"), f"{section}.max_depth"),
        max_features=_positive_int(raw.get("max_features"), f"{section}.max_features"),
    )


def _leo_config(raw: dict[str, Any]) -> LeoConfig:
    basic = _basic(raw, "leo")
    max_leaves = _positive_int(raw.get("max_leaves", min(1 << basic.max_depth, 1024)), "leo.max_leaves")
    if max_leaves < 2 or max_leaves > 1 << basic.max_depth:
        raise ValueError("leo.max_leaves must be between 2 and 2**leo.max_depth")
    subtree_nodes = _positive_int(raw.get("subtree_nodes", 3), "leo.subtree_nodes")
    if subtree_nodes not in (1, 3):
        raise ValueError("leo.subtree_nodes must be 1 or 3")
    return LeoConfig(basic.max_depth, basic.max_features, max_leaves, subtree_nodes)


def load_experiment_config(path: str) -> ExperimentConfig:
    config_path = Path(path)
    raw = _read_yaml(config_path)
    for section in ["dataset", "experiment", "scaling", "splidt", "llsy", "netbeacon", "adaflow", "leo", "packetdt"]:
        if section not in raw:
            raise ValueError(f"config missing required section: {section}")

    if "shared_features_file" in raw["dataset"]:
        raise ValueError("shared feature manifests are no longer supported; use architecture-specific training")
    dataset = _dataset_config(raw["dataset"])
    experiment = raw["experiment"] or {}
    seed = _positive_int(experiment.get("seed"), "experiment.seed")
    target_name = str(experiment.get("target", ""))
    target_path = Path(str(experiment.get("target_config", "../targets/tofino.yaml")))
    if not target_path.is_absolute():
        target_path = config_path.parent / target_path
    target = load_target_config(target_path, target_name)

    scaling_raw = raw["scaling"] or {}
    scaling = ScalingConfig(
        requested_flows=_positive_int_tuple(scaling_raw.get("requested_flows"), "scaling.requested_flows"),
    )
    if tuple(sorted(set(scaling.requested_flows))) != scaling.requested_flows:
        raise ValueError("scaling.requested_flows must be unique and strictly increasing")

    splidt_raw = raw["splidt"] or {}
    if not isinstance(splidt_raw, dict) or set(splidt_raw) != {"hypermapper", "partition_counts"}:
        raise ValueError("splidt must contain partition_counts and hypermapper.scenario settings inline")
    partition_counts = _positive_int_tuple(splidt_raw["partition_counts"], "splidt.partition_counts")
    if (not partition_counts or tuple(sorted(set(partition_counts))) != partition_counts
            or any(isinstance(n, bool) or not 2 <= n <= 7 for n in partition_counts)):
        raise ValueError("splidt.partition_counts must be unique increasing counts between 2 and 7")
    hypermapper = splidt_raw["hypermapper"]
    if not isinstance(hypermapper, dict) or set(hypermapper) != {"scenario"}:
        raise ValueError("splidt.hypermapper must contain scenario")
    scenario = hypermapper["scenario"]
    if not isinstance(scenario, dict):
        raise ValueError("splidt.hypermapper.scenario must be a mapping")
    for name in ("optimization_iterations", "evaluations_per_optimization_iteration"):
        value = scenario.get(name)
        if isinstance(value, bool):
            raise ValueError(f"splidt.hypermapper.scenario.{name} must be a positive integer")
        _positive_int(value, f"splidt.hypermapper.scenario.{name}")
    doe = scenario.get("design_of_experiment")
    if not isinstance(doe, dict):
        raise ValueError("splidt.hypermapper.scenario.design_of_experiment must be a mapping")
    samples = doe.get("number_of_samples")
    if isinstance(samples, bool):
        raise ValueError("SpliDT initial number_of_samples must be a positive integer")
    _positive_int(samples, "splidt.hypermapper.scenario.design_of_experiment.number_of_samples")
    splidt = SpliDTConfig(hypermapper=hypermapper, partition_counts=partition_counts)

    llsy_raw = raw["llsy"] or {}
    llsy = LLSYConfig(
        max_depth=_positive_int(llsy_raw.get("max_depth"), "llsy.max_depth"),
        packet_index=_positive_int(llsy_raw.get("packet_index"), "llsy.packet_index"),
    )

    netbeacon_raw = raw["netbeacon"] or {}
    phases = _positive_int_tuple(netbeacon_raw.get("phases"), "netbeacon.phases")
    if any(phase & (phase - 1) for phase in phases):
        raise ValueError("netbeacon.phases must contain powers of two")
    if tuple(sorted(set(phases))) != phases:
        raise ValueError("netbeacon.phases must be unique and strictly increasing")
    thresholds_raw = netbeacon_raw.get("determination_thresholds", [0.8] * len(phases))
    if not isinstance(thresholds_raw, (list, tuple)) or len(thresholds_raw) != len(phases):
        raise ValueError("netbeacon.determination_thresholds must match netbeacon.phases")
    thresholds = tuple(float(value) for value in thresholds_raw)
    if any(not math.isfinite(value) or not 0 < value <= 1 for value in thresholds):
        raise ValueError("netbeacon.determination_thresholds must be in (0, 1]")
    stateless_raw = netbeacon_raw.get("stateless_features", ["Dst Port"])
    if not isinstance(stateless_raw, (list, tuple)) or not stateless_raw or any(not isinstance(value, str) or not value for value in stateless_raw):
        raise ValueError("netbeacon.stateless_features must be a nonempty list of names")
    stateless_features = tuple(stateless_raw)
    if len(set(stateless_features)) != len(stateless_features):
        raise ValueError("netbeacon.stateless_features must be unique")
    netbeacon = NetBeaconConfig(
        max_depth=_positive_int(netbeacon_raw.get("max_depth"), "netbeacon.max_depth"),
        max_features=_positive_int(netbeacon_raw.get("max_features"), "netbeacon.max_features"),
        phases=phases,
        determination_thresholds=thresholds,
        long_flow_cutoff=_positive_int(netbeacon_raw.get("long_flow_cutoff", max(phases)), "netbeacon.long_flow_cutoff"),
        stateless_features=stateless_features,
    )

    adaflow_raw = raw["adaflow"] or {}
    determination_threshold = float(adaflow_raw.get("determination_threshold", 0.8))
    if not 0 < determination_threshold <= 1:
        raise ValueError("adaflow.determination_threshold must be in (0, 1]")
    adaflow = AdaFlowConfig(
        max_depth=_positive_int(adaflow_raw.get("max_depth"), "adaflow.max_depth"),
        trigger_packet=_positive_int(adaflow_raw.get("trigger_packet"), "adaflow.trigger_packet"),
        phase_delta=_positive_int(adaflow_raw.get("phase_delta"), "adaflow.phase_delta"),
        num_dense_phases=_positive_int(adaflow_raw.get("num_dense_phases"), "adaflow.num_dense_phases"),
        determination_threshold=determination_threshold,
    )

    packetdt_raw = raw["packetdt"] or {}
    allowed = set(PacketDTConfig.__dataclass_fields__)
    unknown = set(packetdt_raw) - allowed
    if unknown:
        raise ValueError(f"unknown packetdt parameters: {sorted(unknown)}")
    options = {}
    for name in ("max_accuracy_loss",):
        value = packetdt_raw.get(name, PacketDTConfig.__dataclass_fields__[name].default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"packetdt.{name} must be finite and non-negative")
        options[name] = float(value)
    if options["max_accuracy_loss"] > 1:
        raise ValueError("packetdt.max_accuracy_loss must be in [0, 1]")
    limit = packetdt_raw.get("total_time_limit_seconds", 7200.0)
    if (isinstance(limit, bool) or not isinstance(limit, (int, float))
            or not math.isfinite(limit) or limit <= 0):
        raise ValueError("packetdt.total_time_limit_seconds must be finite and positive")
    options["total_time_limit_seconds"] = float(limit)
    for name in ('reference_depths', 'min_samples_leaf_values', 'max_leaf_nodes_values',
                 'class_weight_powers', 'ccp_alpha_values'):
        values = packetdt_raw.get(name, PacketDTConfig.__dataclass_fields__[name].default)
        if not isinstance(values, (list, tuple)):
            raise ValueError(f'packetdt.{name} must be a list')
        options[name] = tuple(values)
    options['class_costs'] = packetdt_raw.get('class_costs', {})
    for name, width in (("fingerprint_bits", 16), ("direction_bits", 1), ("valid_bits", 1)):
        if packetdt_raw.get(name, width) != width:
            raise ValueError(f"packetdt.{name} must be {width} for the P4 targets")
    packetdt = PacketDTConfig(
        max_depth=_positive_int(packetdt_raw.get("max_depth"), "packetdt.max_depth"),
        max_features=_positive_int(packetdt_raw.get("max_features"), "packetdt.max_features"),
        **options,
    )

    return ExperimentConfig(
        path=config_path,
        dataset=dataset,
        target=target,
        seed=seed,
        scaling=scaling,
        splidt=splidt,
        llsy=llsy,
        netbeacon=netbeacon,
        adaflow=adaflow,
        leo=_leo_config(raw["leo"] or {}),
        packetdt=packetdt,
    )
