"""PacketDT compact-state specifications, encoding and serialized layout.

Training and optimization live in packetdt.py. This module defines the
state semantics used by both compilation and equivalence validation.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .regions import compile_regions


# These six features have packet-by-packet updates in the current P4 targets.
P4_SUPPORTED_FEATURES = (
    "Packet Length Max",
    "PSH Flag Count",
    "Total Length of Fwd Packet",
    "FIN Flag Count",
    "Fwd Packet Length Max",
    "Total Bwd packets",
)

# Software training can use up to twenty packet-derived stateful features.
# Minima start above all threshold regions and update with min; maxima start
# at region zero and update with max. Counts and sums start at zero.
STATEFUL_FEATURES = P4_SUPPORTED_FEATURES + (
    "Total Fwd Packet",
    "Total Length of Bwd Packet",
    "Bwd Packet Length Max",
    "SYN Flag Count",
    "RST Flag Count",
    "ACK Flag Count",
    "CWR Flag Count",
    "ECE Flag Count",
    "Fwd Act Data Pkts",
    "Fwd Header Length",
    "Bwd Header Length",
    "Packet Length Min",
    "Fwd Packet Length Min",
    "Bwd Packet Length Min",
)

FEATURE_SEMANTICS = {
    "Packet Length Max": "max",
    "PSH Flag Count": "counter",
    "Total Length of Fwd Packet": "sum",
    "FIN Flag Count": "counter",
    "Fwd Packet Length Max": "max",
    "Total Bwd packets": "counter",
    "Total Fwd Packet": "counter",
    "Total Length of Bwd Packet": "sum",
    "Bwd Packet Length Max": "max",
    "SYN Flag Count": "counter",
    "RST Flag Count": "counter",
    "ACK Flag Count": "counter",
    "CWR Flag Count": "counter",
    "ECE Flag Count": "counter",
    "Fwd Act Data Pkts": "counter",
    "Fwd Header Length": "sum",
    "Bwd Header Length": "sum",
    "Packet Length Min": "min",
    "Fwd Packet Length Min": "min",
    "Bwd Packet Length Min": "min",
}

SEMANTICS_VERSION = 2
ORIGINAL_FEATURE_STATE_BITS = 16
STATE_LAYOUT_VERSION = 2

DEFAULT_FINGERPRINT_BITS = 16
VALID_BITS = 1
DIRECTION_BITS = 1
STATE_STATUS_CODES = {
    "MATCH": 0,
    "ALLOCATED": 1,
    "FALLBACK_COLLISION": 2,
    "NOT_PROCESSED": 3,
}
STATE_COUNTER_NAMES = (
    "allocations",
    "fingerprint_mismatches",
    "collisions",
    "fallbacks",
)


@dataclass(frozen=True)
class FeatureStateSpec:
    feature: str
    semantics: str
    representation: str
    thresholds: tuple[float, ...]
    logical_bits: int
    state_count: int
    cap: int | None


@dataclass
class CompiledPacketDT:
    feature_specs: dict[str, FeatureStateSpec]
    tree: dict[str, Any]
    fingerprint_bits: int = DEFAULT_FINGERPRINT_BITS
    direction_bits: int = DIRECTION_BITS
    valid_bits: int = VALID_BITS
    snapshot_comparison: bool = False

    @property
    def feature_state_bits(self) -> int:
        return sum(spec.logical_bits for spec in self.feature_specs.values())

    @property
    def metadata_bits(self) -> int:
        return self.fingerprint_bits + self.direction_bits + self.valid_bits

    @property
    def entry_bits(self) -> int:
        return self.feature_state_bits + self.metadata_bits

    def state_layout(self) -> dict[str, Any]:
        offset = 0
        fields: list[dict[str, Any]] = []
        for feature, spec in self.feature_specs.items():
            width = spec.logical_bits
            fields.append({
                "name": feature,
                "role": "feature_state",
                "feature": feature,
                "representation": spec.representation,
                "offset": offset,
                "lsb": offset,
                "msb": offset + width - 1 if width else None,
                "width": width,
                "state_count": spec.state_count,
                "initial_state": spec.state_count - 1 if spec.semantics == "min" else 0,
            })
            offset += width

        for name, role, width in (
            ("flow_fingerprint", "fingerprint", self.fingerprint_bits),
            ("direction", "direction", self.direction_bits),
            ("valid", "valid", self.valid_bits),
        ):
            field = {
                "name": name,
                "role": role,
                "offset": offset,
                "lsb": offset,
                "msb": offset + width - 1,
                "width": width,
                "initial_state": 0,
            }
            if role == "direction":
                field["semantics"] = "first_packet_low_to_high"
            fields.append(field)
            offset += width
        assert offset == self.entry_bits
        return {
            "version": STATE_LAYOUT_VERSION,
            "bit_order": "lsb0",
            "feature_state_bits": self.feature_state_bits,
            "metadata_bits": self.metadata_bits,
            "entry_bits": self.entry_bits,
            "fingerprint_bits": self.fingerprint_bits,
            "direction_bits": self.direction_bits,
            "valid_bits": self.valid_bits,
            "status_codes": dict(STATE_STATUS_CODES),
            "counters": list(STATE_COUNTER_NAMES),
            "collision_policy": "explicit_fallback_no_state",
            "fields": fields,
        }

    def backend_limitations(self) -> list[str]:
        reasons = (["controlled snapshot comparison has no online feature extraction backend"]
                   if self.snapshot_comparison else [])
        for feature, spec in self.feature_specs.items():
            if feature not in P4_SUPPORTED_FEATURES:
                reasons.append(f"{feature}: online update is not implemented in the current P4 targets")
            if spec.semantics == "snapshot":
                reasons.append(f"{feature}: externally computed snapshot; online feature state is not implemented")
            if spec.cap is not None and spec.cap > 65535:
                reasons.append(f"{feature}: cap {spec.cap} exceeds the P4 backend's 16-bit limit")
            if spec.semantics == "max" and any(t < 0 or t >= 65535 for t in spec.thresholds):
                reasons.append(f"{feature}: threshold outside the P4 packet-length domain")
        if len(self.tree.get("classes", [])) > 256:
            reasons.append("class count exceeds the P4 backend's 8-bit class IDs")
        return reasons

    def to_dict(self) -> dict[str, Any]:
        classes = self.tree.get("classes", [])
        specs = {feature: asdict(spec) for feature, spec in self.feature_specs.items()}
        return {
            "model": "PacketDT",
            "compiler": "packetdt-snapshot-comparison" if self.snapshot_comparison else "packetdt-compact-state",
            "semantics_version": SEMANTICS_VERSION,
            "feature_state_bits": self.feature_state_bits,
            "state_layout": self.state_layout(),
            "backend_limitations": self.backend_limitations(),
            "features": list(self.feature_specs),
            "thresholds": {f: list(spec.thresholds) for f, spec in self.feature_specs.items()},
            "class_ids": {label: index for index, label in enumerate(classes)},
            "feature_specs": specs,
            "tree": self.tree,
            "classification_regions": compile_regions(self.tree, specs, specs),
        }


def logical_bits_for_states(state_count: int) -> int:
    if state_count <= 0:
        raise ValueError("state_count must be positive")
    return 0 if state_count == 1 else math.ceil(math.log2(state_count))


def threshold_region(value: float, thresholds: tuple[float, ...]) -> int:
    value32 = float(np.float32(value))
    return int(np.searchsorted(np.asarray(thresholds), value32, side="left"))


def synthesize_feature_spec(feature: str, thresholds: Iterable[float], *, snapshot: bool = False) -> FeatureStateSpec:
    if not snapshot and feature not in FEATURE_SEMANTICS:
        raise ValueError(
            f"unsupported PacketDT stateful feature {feature!r}; define its online update semantics first"
        )
    ordered = tuple(sorted(set(float(value) for value in thresholds)))
    if not ordered:
        raise ValueError(f"cannot synthesize PacketDT state for {feature!r} without tree thresholds")
    semantics = "snapshot" if snapshot else FEATURE_SEMANTICS[feature]
    if semantics in {"max", "min", "snapshot"}:
        state_count = len(ordered) + 1
        return FeatureStateSpec(
            feature, semantics, "threshold_region", ordered,
            logical_bits_for_states(state_count), state_count, None,
        )
    cap = math.floor(max(ordered)) + 1
    if cap < 0:
        raise ValueError(f"{semantics} feature {feature!r} has an invalid negative cap {cap}")
    state_count = cap + 1
    return FeatureStateSpec(
        feature, semantics, "capped_integer", ordered,
        logical_bits_for_states(state_count), state_count, cap,
    )


def encode_concrete_value(value: float, spec: FeatureStateSpec) -> int:
    value32 = float(np.float32(value))
    if spec.representation == "threshold_region":
        return threshold_region(value32, spec.thresholds)
    _validate_nonnegative_integer(value32, spec.feature)
    assert spec.cap is not None
    return min(spec.cap, int(value32))


def predicate_from_abstract(spec: FeatureStateSpec, state: int, threshold: float) -> bool:
    if spec.representation == "threshold_region":
        try:
            threshold_index = spec.thresholds.index(float(threshold))
        except ValueError as exc:
            raise ValueError(f"threshold {threshold} is not compiled for {spec.feature!r}") from exc
        return state <= threshold_index
    return state <= threshold


def _validate_nonnegative_integer(value: float, feature: str) -> None:
    if not math.isfinite(float(value)) or float(value) < 0:
        raise ValueError(f"PacketDT {feature!r} must contain finite non-negative values")
    if not float(value).is_integer():
        raise ValueError(f"PacketDT {feature!r} must contain integer values")


def _validate_feature_domain(frame: pd.DataFrame, features: Iterable[str], *, snapshot: bool = False) -> None:
    for feature in features:
        if snapshot:
            if not np.isfinite(frame[feature].to_numpy(dtype=np.float32)).all():
                raise ValueError(f"PacketDT snapshot {feature!r} must fit finite float32 values")
            continue
        if feature not in FEATURE_SEMANTICS:
            raise ValueError(
                f"unsupported PacketDT stateful feature {feature!r}; define its online update semantics first"
            )
        values = frame[feature].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"PacketDT {feature!r} must contain finite non-negative values")
        if FEATURE_SEMANTICS[feature] in {"counter", "sum"} and not np.equal(values, np.floor(values)).all():
            raise ValueError(f"PacketDT {feature!r} must contain integer values")



