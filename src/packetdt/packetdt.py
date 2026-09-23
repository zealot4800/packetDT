from __future__ import annotations

import math
import hashlib
import pickle
import random
import shutil
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable
from types import SimpleNamespace

from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data import load_full_flow_dataset
from .milp import optimize_tree_milp
from .resources import (
    ResourceReport,
    TargetProfile,
    estimate_packetdt_resources,
)
from .tree import (
    ModelResult,
    calculate_macro_f1,
    extract_thresholds_by_feature,
    fit_tree,
    predict_with_path,
    save_model_artifacts,
    select_top_k_features,
    serialize_tree,
    write_json,
)


STATEFUL_FEATURES = (
    "Packet Length Max",
    "PSH Flag Count",
    "Total Length of Fwd Packet",
    "FIN Flag Count",
    "Fwd Packet Length Max",
    "Total Bwd packets",
)

FEATURE_SEMANTICS = {
    "Packet Length Max": "max",
    "PSH Flag Count": "counter",
    "Total Length of Fwd Packet": "sum",
    "FIN Flag Count": "counter",
    "Fwd Packet Length Max": "max",
    "Total Bwd packets": "counter",
}

SEMANTICS_VERSION = 1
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
                "initial_state": 0,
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
        reasons = []
        for feature, spec in self.feature_specs.items():
            if spec.cap is not None and spec.cap > 65535:
                reasons.append(f"{feature}: cap {spec.cap} exceeds the P4 backend's 16-bit limit")
            if spec.semantics == "max" and any(t < 0 or t >= 65535 for t in spec.thresholds):
                reasons.append(f"{feature}: threshold outside the P4 packet-length domain")
        if len(self.tree.get("classes", [])) > 256:
            reasons.append("class count exceeds the P4 backend's 8-bit class IDs")
        return reasons

    def to_dict(self) -> dict[str, Any]:
        classes = self.tree.get("classes", [])
        return {
            "model": "PacketDT",
            "compiler": "packetdt-compact-state",
            "semantics_version": SEMANTICS_VERSION,
            "feature_state_bits": self.feature_state_bits,
            "state_layout": self.state_layout(),
            "backend_limitations": self.backend_limitations(),
            "features": list(self.feature_specs),
            "thresholds": {f: list(spec.thresholds) for f, spec in self.feature_specs.items()},
            "class_ids": {label: index for index, label in enumerate(classes)},
            "feature_specs": {
                feature: asdict(spec) for feature, spec in self.feature_specs.items()
            },
            "tree": self.tree,
        }


@dataclass
class TrainedPacketDT:
    model: Any
    features: list[str]
    compiled: CompiledPacketDT
    reference: Any
    reference_validation_f1: float
    optimized_validation_f1: float
    reference_features: list[str] | None = None
    search_audit: dict[str, Any] = field(default_factory=dict)
    candidate_id: str = "reference_milp_optimization"


def select_pareto_candidate(rows: list[dict[str, Any]], reference_f1: float,
                            epsilon: float) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """Filter by reference accuracy, then exact three-objective Pareto dominance.

    Only models within epsilon of the best feasible validation F1 may trade a
    negligible score difference for lower resource use. IDs break otherwise
    identical priority ties.
    An empty feasible set signals that the caller must use the reference tree.
    """
    if len({row["candidate_id"] for row in rows}) != len(rows):
        raise ValueError("candidate IDs must be unique")
    feasible = [r for r in rows if r["macro_f1"] >= reference_f1 - epsilon]
    def dominates(b, a):
        return (b["macro_f1"] >= a["macro_f1"]
                and b["feature_state_bits"] <= a["feature_state_bits"]
                and b["tree_nodes"] <= a["tree_nodes"]
                and (b["macro_f1"] > a["macro_f1"]
                     or b["feature_state_bits"] < a["feature_state_bits"]
                     or b["tree_nodes"] < a["tree_nodes"]))
    frontier = [a for a in feasible if not any(dominates(b, a) for b in feasible)]
    best_f1 = max((r["macro_f1"] for r in frontier), default=-math.inf)
    accuracy_band = [r for r in frontier if r["macro_f1"] >= best_f1 - epsilon]
    selected = min(accuracy_band, key=lambda r: (r["tree_nodes"],
                   r["feature_state_bits"], r["depth"], -r["macro_f1"],
                   r["candidate_id"]), default=None)
    return selected, sorted(r["candidate_id"] for r in feasible), sorted(r["candidate_id"] for r in frontier)


@dataclass(frozen=True)
class EquivalenceReport:
    samples: int
    predicates: int
    predicate_checks: int
    predicate_mismatches: int
    prediction_agreement: float
    path_agreement: float
    exact: bool


@dataclass
class EvaluatedPacketDT:
    trained: TrainedPacketDT
    predictions: np.ndarray
    macro_f1: float
    resources: ResourceReport
    equivalence: EquivalenceReport
    reference_macro_f1: float


def logical_bits_for_states(state_count: int) -> int:
    if state_count <= 0:
        raise ValueError("state_count must be positive")
    return 0 if state_count == 1 else math.ceil(math.log2(state_count))


def threshold_region(value: float, thresholds: tuple[float, ...]) -> int:
    value32 = float(np.float32(value))
    return int(np.searchsorted(np.asarray(thresholds), value32, side="left"))


def synthesize_feature_spec(feature: str, thresholds: Iterable[float]) -> FeatureStateSpec:
    if feature not in FEATURE_SEMANTICS:
        raise ValueError(
            f"unsupported PacketDT stateful feature {feature!r}; define its online update semantics first"
        )
    ordered = tuple(sorted(set(float(value) for value in thresholds)))
    if not ordered:
        raise ValueError(f"cannot synthesize PacketDT state for {feature!r} without tree thresholds")
    semantics = FEATURE_SEMANTICS[feature]
    if semantics == "max":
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


def update_abstract_state(spec: FeatureStateSpec, state: int, packet_value: float) -> int:
    if state < 0 or state >= spec.state_count:
        raise ValueError(f"abstract state for {spec.feature!r} is outside its representation")
    if spec.representation == "threshold_region":
        return max(state, threshold_region(packet_value, spec.thresholds))
    _validate_nonnegative_integer(packet_value, f"{spec.feature} increment")
    assert spec.cap is not None
    return min(spec.cap, state + int(packet_value))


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


def _validate_feature_domain(frame: pd.DataFrame, features: Iterable[str]) -> None:
    for feature in features:
        if feature not in FEATURE_SEMANTICS:
            raise ValueError(
                f"unsupported PacketDT stateful feature {feature!r}; define its online update semantics first"
            )
        values = frame[feature].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"PacketDT {feature!r} must contain finite non-negative values")
        if FEATURE_SEMANTICS[feature] in {"counter", "sum"} and not np.equal(values, np.floor(values)).all():
            raise ValueError(f"PacketDT {feature!r} must contain integer values")


@dataclass
class _PacketTree:
    """Small mutable tree with the interface used by the shared tree helpers."""

    nodes: list[dict[str, Any]]
    classes_: np.ndarray

    @property
    def tree_(self) -> Any:
        return SimpleNamespace(
            node_count=len(self.nodes),
            feature=np.array([n['feature'] for n in self.nodes]),
            threshold=np.array([n['threshold'] for n in self.nodes]),
            children_left=np.array([n['left'] for n in self.nodes]),
            children_right=np.array([n['right'] for n in self.nodes]),
            value=np.array([[n['counts']] for n in self.nodes]),
        )

    def _paths(self, X: pd.DataFrame) -> list[list[int]]:
        paths = []
        for row in X.to_numpy(dtype=np.float32):
            path = [0]
            while self.nodes[path[-1]]['feature'] >= 0:
                node = self.nodes[path[-1]]
                path.append(node['left'] if float(row[node['feature']]) <= node['threshold'] else node['right'])
            paths.append(path)
        return paths

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        values = X.to_numpy(dtype=np.float32).astype(float)
        predictions = np.empty(len(X), dtype=self.classes_.dtype)
        pending = [(0, np.arange(len(X)))]
        while pending:
            node_id, rows = pending.pop()
            node = self.nodes[node_id]
            if node['feature'] < 0:
                predictions[rows] = self.classes_[np.argmax(node['counts'])]
            elif len(rows):
                left = values[rows, node['feature']] <= node['threshold']
                pending.append((node['right'], rows[~left]))
                pending.append((node['left'], rows[left]))
        return predictions

    def decision_path(self, X: pd.DataFrame) -> Any:
        paths = self._paths(X)
        indices = [index for path in paths for index in path]
        return csr_matrix((np.ones(len(indices)), indices, np.cumsum([0] + [len(p) for p in paths])),
                          shape=(len(paths), len(self.nodes)))

    def get_depth(self) -> int:
        def depth(i: int) -> int:
            n = self.nodes[i]
            return 0 if n['feature'] < 0 else 1 + max(depth(n['left']), depth(n['right']))
        return depth(0)

    def compact(self) -> None:
        old, self.nodes = self.nodes, []
        def visit(i: int, bounds: dict[int, tuple[float, float]]) -> int:
            n = dict(old[i])
            feature = n['feature']
            if feature >= 0:
                low, high = bounds.get(feature, (-math.inf, math.inf))
                if n['threshold'] <= low:
                    return visit(n['right'], bounds)
                if n['threshold'] >= high:
                    return visit(n['left'], bounds)
            new = len(self.nodes)
            self.nodes.append(n)
            if feature >= 0:
                n['left'] = visit(n['left'], {**bounds, feature: (low, n['threshold'])})
                n['right'] = visit(n['right'], {**bounds, feature: (n['threshold'], high)})
            return new
        visit(0, {})


def _copy_reference(reference: Any) -> _PacketTree:
    tree = reference.tree_
    return _PacketTree([
        dict(feature=int(tree.feature[i]), threshold=float(tree.threshold[i]),
             left=int(tree.children_left[i]), right=int(tree.children_right[i]),
             counts=tree.value[i][0].copy())
        for i in range(tree.node_count)
    ], reference.classes_.copy())


def _tree_cost(model: Any, features: list[str]) -> tuple[int, int, int, int]:
    thresholds = extract_thresholds_by_feature(model, features)
    return (sum(synthesize_feature_spec(f, ts).logical_bits for f, ts in thresholds.items()),
            model.tree_.node_count, model.get_depth(), sum(map(len, thresholds.values())))


class PacketDT:
    """Joint tree/state optimization followed by exact compact-state compilation."""

    def __init__(self, config: ExperimentConfig | None = None, *, search_cache_dir: Path | None = None):
        self.config = config
        self.search_cache_dir = search_cache_dir

    def compile(self, model: Any, features: list[str]) -> CompiledPacketDT:
        thresholds = extract_thresholds_by_feature(model, features)
        specs = {
            feature: synthesize_feature_spec(feature, thresholds[feature])
            for feature in features
            if feature in thresholds
        }
        fingerprint_bits = (
            self.config.packetdt.fingerprint_bits if self.config else DEFAULT_FINGERPRINT_BITS
        )
        direction_bits = self.config.packetdt.direction_bits if self.config else DIRECTION_BITS
        valid_bits = self.config.packetdt.valid_bits if self.config else VALID_BITS
        return CompiledPacketDT(
            specs,
            serialize_tree(model, features),
            fingerprint_bits=fingerprint_bits,
            direction_bits=direction_bits,
            valid_bits=valid_bits,
        )

    def predict_compiled(self, compiled: CompiledPacketDT, sample: pd.Series) -> tuple[str, list[int]]:
        states = {
            feature: encode_concrete_value(float(sample[feature]), spec)
            for feature, spec in compiled.feature_specs.items()
        }
        nodes = {node["node_id"]: node for node in compiled.tree["nodes"]}
        node_id = 0
        path: list[int] = []
        while True:
            node = nodes[node_id]
            path.append(node_id)
            if node["is_leaf"]:
                return str(node["prediction"]), path
            spec = compiled.feature_specs[node["feature"]]
            go_left = predicate_from_abstract(spec, states[node["feature"]], node["threshold"])
            node_id = node["left_child"] if go_left else node["right_child"]

    def train(self, split: Any) -> TrainedPacketDT:
        if self.config is None:
            raise ValueError("PacketDT training requires an experiment configuration")
        options = self.config.packetdt
        candidates = [f for f in STATEFUL_FEATURES if f in split.X_train.columns]
        if not candidates:
            raise ValueError("PacketDT has no supported stateful candidate features")
        _validate_feature_domain(split.X_train, candidates)
        # A fixed stratified holdout comes only from training data. Test labels are
        # never used for feature selection, optimization, or loss-budget decisions.
        counts = split.y_train.value_counts()
        common = split.y_train.map(counts).to_numpy() >= 2
        common_rows = np.flatnonzero(common)
        rare_rows = np.flatnonzero(~common)
        if len(common_rows) < 2:
            raise ValueError("PacketDT validation requires a class with at least two training rows")
        validation_size = max(int((counts >= 2).sum()), math.ceil(0.2 * len(common_rows)))
        fit_rows, validation_rows = train_test_split(
            common_rows, test_size=validation_size, random_state=self.config.seed,
            stratify=split.y_train.iloc[common_rows],
        )
        # Singleton classes remain in fitting data rather than making stratification
        # fail or discarding the only available example of a class.
        fit_rows = np.concatenate([fit_rows, rare_rows])
        X_fit, y_fit = split.X_train.iloc[fit_rows], split.y_train.iloc[fit_rows]
        X_val, y_val = split.X_train.iloc[validation_rows], split.y_train.iloc[validation_rows]
        limit = min(options.max_features, len(candidates))
        selected = candidates if limit == len(candidates) else select_top_k_features(
            X_fit, y_fit, limit, self.config.seed, candidates
        )
        reference = fit_tree(X_fit[selected], y_fit, options.max_depth, self.config.seed)
        reference_f1 = calculate_macro_f1(y_val, reference.predict(X_val[selected]))
        reference_fit_f1 = calculate_macro_f1(y_fit, reference.predict(X_fit[selected]))
        model, reference_milp_report = optimize_tree_milp(
            _copy_reference(reference),
            selected,
            FEATURE_SEMANTICS,
            X_fit,
            y_fit,
            X_val,
            y_val,
            reference_fit_f1 - options.max_accuracy_loss,
            reference_f1 - options.max_accuracy_loss,
            options.max_accuracy_loss,
        )
        trained = TrainedPacketDT(model, selected, self.compile(model, selected), reference, reference_f1,
                                  calculate_macro_f1(y_val, model.predict(X_val[selected])),
                                  reference_features=list(selected),
                                  search_audit={"reference_milp": asdict(reference_milp_report)})
        if options.search_candidates:
            # Candidate generation uses fitting data only and a fixed, score-independent order.
            ranked = select_top_k_features(X_fit, y_fit, len(candidates), self.config.seed, candidates)
            subsets = [(f"top{k}", candidates if k == len(candidates) else ranked[:k])
                       for k in range(1, limit + 1)]
            seen = {frozenset(fs) for _, fs in subsets}
            for k in range(1, limit + 1):
                for fs in combinations(candidates, k):
                    if frozenset(fs) not in seen:
                        subsets.append(("subset_" + "_".join(str(candidates.index(f)) for f in fs), list(fs)))
                        seen.add(frozenset(fs))
            configurations = [(name, fs, depth, seed) for name, fs in subsets
                              for depth in range(min(3, options.max_depth), options.max_depth + 1)
                              for seed in (self.config.seed, self.config.seed + 1)]
            random.Random(self.config.seed).shuffle(configurations)
            configurations = configurations[:options.search_candidates]
            def starts():
                for name, fs, depth, seed in configurations:
                    yield f"{name}_depth{depth}_seed{seed}", fit_tree(X_fit[fs], y_fit, depth, seed), fs
            generated = starts()
        else:
            generated = ()
        return self.select_starting_trees(trained, generated, X_fit, y_fit, X_val, y_val)

    def select_starting_trees(self, incumbent, candidates, X_fit, y_fit, X_val, y_val):
        """Select raw and MILP-optimized starts by validation quality and Pareto cost.

        The MILP enforces fitting-quality and per-class prediction-change safeguards.
        Final selection does not use those safeguards or hardware feasibility as
        substitutes for validation accuracy. Deployment resources remain reported.
        """
        if self.config is None:
            raise ValueError("candidate selection requires a configuration")
        epsilon = self.config.packetdt.max_accuracy_loss
        ref_features = incumbent.reference_features or incumbent.features
        cache = None
        if self.search_cache_dir is not None:
            signature = hashlib.sha256(Path(__file__).read_bytes())
            signature.update(Path(optimize_tree_milp.__code__.co_filename).read_bytes())
            signature.update(str(epsilon).encode())
            for data in (X_fit, y_fit, X_val, y_val):
                signature.update(pd.util.hash_pandas_object(data, index=True).values.tobytes())
                signature.update(str(getattr(data, "columns", data.name if isinstance(data, pd.Series) else None)).encode())
            cache = Path(self.search_cache_dir) / signature.hexdigest()
            cache.mkdir(parents=True, exist_ok=True)
        rows, models, live_rows, seen_ids = [], {}, {}, set()
        optimization_reports: dict[str, dict[str, Any]] = {}
        peak_retained_models = 0

        def record(candidate_id, model, features):
            nonlocal peak_retained_models
            if candidate_id in seen_ids or candidate_id == "reference":
                raise ValueError(f"duplicate or reserved candidate ID: {candidate_id}")
            seen_ids.add(candidate_id)
            compiled = self.compile(model, features)
            row = dict(candidate_id=candidate_id,
                       macro_f1=calculate_macro_f1(y_val, model.predict(X_val[features])),
                       feature_state_bits=compiled.feature_state_bits,
                       tree_nodes=int(model.tree_.node_count), depth=int(model.get_depth()),
                       num_thresholds=sum(len(s.thresholds) for s in compiled.feature_specs.values()))
            rows.append(row)
            # Metrics stay available for the complete report. Only current frontier
            # models can ever win: future candidates cannot undo a domination.
            if row["macro_f1"] >= incumbent.reference_validation_f1 - epsilon:
                _, _, live_ids = select_pareto_candidate(
                    [*live_rows.values(), row], incumbent.reference_validation_f1, epsilon)
                keep = set(live_ids)
                for old_id in list(models):
                    if old_id not in keep:
                        del models[old_id]
                        del live_rows[old_id]
                if candidate_id in keep:
                    # Equal objective triples are Pareto ties; keep only the best
                    # depth/ID representative in memory (all rows remain reported).
                    twins = [r for r in live_rows.values() if
                             (r["macro_f1"], r["feature_state_bits"], r["tree_nodes"]) ==
                             (row["macro_f1"], row["feature_state_bits"], row["tree_nodes"])]
                    if not twins or (row["depth"], candidate_id) < min(
                            (r["depth"], r["candidate_id"]) for r in twins):
                        for twin in twins:
                            del models[twin["candidate_id"]]
                            del live_rows[twin["candidate_id"]]
                        models[candidate_id] = (model, list(features), compiled)
                        live_rows[candidate_id] = row
                peak_retained_models = max(peak_retained_models, len(models))
            return row

        record("reference_milp_optimization", incumbent.model, incumbent.features)
        for index, (name, start, features) in enumerate(candidates, 1):
            raw = record(name, start, features)
            # Cache only completed MILP optimization; selection is always recomputed.
            cache_key = hashlib.sha256(pickle.dumps((name, features, start))).hexdigest()
            cache_path = cache / (cache_key + ".pkl") if cache is not None else None
            if cache_path is not None and cache_path.exists():
                with cache_path.open("rb") as handle:
                    cached = pickle.load(handle)
                if isinstance(cached, tuple):
                    model, optimization_report = cached
                else:
                    model, optimization_report = cached, None
            else:
                start_tree = _copy_reference(start)
                fit_floor = calculate_macro_f1(
                    y_fit, start.predict(X_fit[features])
                ) - epsilon
                model, optimization_report = optimize_tree_milp(
                    start_tree,
                    features,
                    FEATURE_SEMANTICS,
                    X_fit,
                    y_fit,
                    X_val,
                    y_val,
                    fit_floor,
                    incumbent.reference_validation_f1 - epsilon,
                    epsilon,
                )
                if cache_path is not None:
                    temporary = cache_path.with_suffix(".tmp")
                    with temporary.open("wb") as handle:
                        pickle.dump((model, optimization_report), handle)
                    temporary.replace(cache_path)
            if optimization_report is not None:
                optimization_reports[name] = asdict(optimization_report)
            # Keep both forms: MILP resource reduction can trade away accuracy and
            # cannot justify discarding an otherwise Pareto-optimal raw candidate.
            record(name + ":optimized", model, features)
            if index % 25 == 0:
                print(f"PacketDT search: {index} starts; {len(models)} models retained", flush=True)

        chosen, feasible, frontier = select_pareto_candidate(
            rows, incumbent.reference_validation_f1, epsilon)
        if chosen is None:
            model, features = incumbent.reference, list(ref_features)
            compiled = self.compile(model, features)
            candidate_id, f1 = "reference", incumbent.reference_validation_f1
        else:
            candidate_id, f1 = chosen["candidate_id"], chosen["macro_f1"]
            model, features, compiled = models[candidate_id]
        best = TrainedPacketDT(model, features, compiled, incumbent.reference,
                               incumbent.reference_validation_f1, f1,
                               reference_features=list(ref_features), candidate_id=candidate_id)
        audit = dict(policy="accuracy_band_pareto", score_split="validation",
                     selection_priority=["within_epsilon_of_best_macro_f1", "tree_nodes", "feature_state_bits", "depth", "maximum_macro_f1"],
                     epsilon=epsilon, reference_f1=incumbent.reference_validation_f1,
                     selected_f1=f1, f1_loss=incumbent.reference_validation_f1 - f1,
                     generated_candidates=len(rows), accuracy_feasible_candidates=len(feasible),
                     pareto_candidates=len(frontier), selected_candidate_id=candidate_id,
                     accuracy_feasible_candidate_ids=feasible, pareto_candidate_ids=frontier,
                     peak_retained_models=peak_retained_models, candidates=rows)
        if "reference_milp" in incumbent.search_audit:
            audit["reference_milp"] = incumbent.search_audit["reference_milp"]
        audit["milp_optimizations"] = optimization_reports
        # Validate only the final selection, after all candidates have been compared.
        equivalence, _ = self.validate_exact_equivalence(
            best, pd.concat([X_fit, X_val], ignore_index=True))
        audit["selected_equivalence"] = asdict(equivalence)
        best.search_audit = audit
        return best

    def validate_exact_equivalence(
        self, trained: TrainedPacketDT, samples: pd.DataFrame
    ) -> tuple[EquivalenceReport, np.ndarray]:
        """Bound temporary decision-path storage independently of dataset size."""
        reports, predictions = [], []
        for offset in range(0, max(1, len(samples)), 512):
            report, values = self._validate_exact_equivalence_batch(
                trained, samples.iloc[offset:offset + 512])
            reports.append(report)
            predictions.append(values)
        count = sum(r.samples for r in reports)
        combined = EquivalenceReport(
            samples=count, predicates=reports[0].predicates,
            predicate_checks=sum(r.predicate_checks for r in reports),
            predicate_mismatches=sum(r.predicate_mismatches for r in reports),
            prediction_agreement=(sum(r.prediction_agreement * r.samples for r in reports) / count if count else 1.),
            path_agreement=(sum(r.path_agreement * r.samples for r in reports) / count if count else 1.),
            exact=all(r.exact for r in reports))
        return combined, np.concatenate(predictions)

    def _validate_exact_equivalence_batch(
        self, trained: TrainedPacketDT, samples: pd.DataFrame
    ) -> tuple[EquivalenceReport, np.ndarray]:
        selected = trained.features
        _validate_feature_domain(samples, selected)
        compiled = trained.compiled
        original_predictions, original_paths = predict_with_path(
            trained.model, samples[selected]
        )
        predicate_mismatches = 0
        predicate_count = sum(len(spec.thresholds) for spec in compiled.feature_specs.values())
        for _, sample in samples.iterrows():
            for feature, spec in compiled.feature_specs.items():
                concrete = float(np.float32(sample[feature]))
                abstract = encode_concrete_value(concrete, spec)
                for threshold in spec.thresholds:
                    if (concrete <= threshold) != predicate_from_abstract(spec, abstract, threshold):
                        predicate_mismatches += 1

        compiled_predictions: list[str] = []
        compiled_paths: list[list[int]] = []
        for _, sample in samples.iterrows():
            prediction, path = self.predict_compiled(compiled, sample)
            compiled_predictions.append(prediction)
            compiled_paths.append(path)
        original_strings = np.asarray(original_predictions).astype(str)
        compiled_array = np.asarray(compiled_predictions)
        prediction_agreement = float(np.mean(original_strings == compiled_array)) if len(samples) else 1.0
        path_agreement = float(np.mean([a == b for a, b in zip(original_paths, compiled_paths)])) if len(samples) else 1.0
        exact = predicate_mismatches == 0 and prediction_agreement == 1.0 and path_agreement == 1.0
        report = EquivalenceReport(
            samples=len(samples), predicates=predicate_count,
            predicate_checks=len(samples) * predicate_count,
            predicate_mismatches=predicate_mismatches,
            prediction_agreement=prediction_agreement,
            path_agreement=path_agreement, exact=exact,
        )
        if not exact:
            raise ValueError(
                "PacketDT exact-equivalence validation failed: "
                f"predicate_mismatches={predicate_mismatches}, "
                f"prediction_agreement={prediction_agreement:.6f}, "
                f"path_agreement={path_agreement:.6f}"
            )
        return report, compiled_array

    def evaluate(self, split: Any) -> EvaluatedPacketDT:
        if self.config is None:
            raise ValueError("PacketDT evaluation requires an experiment configuration")
        trained = self.train(split)
        equivalence, predictions = self.validate_exact_equivalence(trained, split.X_test)
        resources = estimate_packetdt_resources(
            TargetProfile.from_config(self.config.target), sum(n["is_leaf"] for n in trained.compiled.tree["nodes"]),
            trained.compiled.feature_state_bits,
            len(trained.compiled.feature_specs),
            fingerprint_bits=trained.compiled.fingerprint_bits,
            direction_bits=trained.compiled.direction_bits,
            valid_bits=trained.compiled.valid_bits,
            within_backend_limits=not trained.compiled.backend_limitations(),
            tree_nodes=trained.model.tree_.node_count,
            num_thresholds=sum(len(spec.thresholds) for spec in trained.compiled.feature_specs.values()),
        )
        return EvaluatedPacketDT(
            trained, predictions, calculate_macro_f1(split.y_test, predictions),
            resources, equivalence,
            calculate_macro_f1(split.y_test, trained.reference.predict(split.X_test[trained.reference_features or trained.features])),
        )

    def run(self, output_dir: Path) -> ModelResult:
        if self.config is None:
            raise ValueError("PacketDT run requires an experiment configuration")
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        split = load_full_flow_dataset(self.config.dataset)
        evaluated = self.evaluate(split)
        trained = evaluated.trained
        result = ModelResult.from_resources(
            model="PacketDT", dataset=self.config.dataset.name,
            target=self.config.target.name, seed=self.config.seed,
            macro_f1=evaluated.macro_f1, max_depth=trained.model.get_depth(),
            num_features=len(trained.compiled.feature_specs),
            test_samples=len(split.y_test), resources=evaluated.resources,
        )
        compiler_payload = trained.compiled.to_dict()
        compiler_payload["candidate_id"] = trained.candidate_id
        compiler_payload["optimization"] = {
            **asdict(self.config.packetdt),
            "objective": "accuracy-constrained Pareto selection",
            "resource_priority": ["within_epsilon_of_best_macro_f1", "tree_nodes", "feature_state_bits", "depth", "maximum_macro_f1"],
        }
        save_model_artifacts(
            output_dir,
            result,
            {
                "model": trained.model,
                "features": trained.features,
                "compiler": compiler_payload,
                "candidate_id": trained.candidate_id,
            },
        )
        write_json(output_dir / "packetdt_report.json", self._report(evaluated))
        self._keep_primary_artifacts(output_dir)
        return result

    @staticmethod
    def _keep_primary_artifacts(output_dir: Path) -> None:
        keep = {"model.pkl", "metrics.csv", "packetdt_report.json"}
        for path in output_dir.iterdir():
            if path.name in keep:
                continue
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()

    def _report(self, evaluated: EvaluatedPacketDT) -> dict[str, Any]:
        trained = evaluated.trained
        before = _tree_cost(trained.reference, trained.reference_features or trained.features)
        after = _tree_cost(trained.model, trained.features)
        reference_features = extract_thresholds_by_feature(trained.reference, trained.reference_features or trained.features)
        resources = evaluated.resources
        return {
            "model": "PacketDT",
            "dataset": self.config.dataset.name,
            "target": self.config.target.name,
            "reference_f1": trained.reference_validation_f1,
            "selected_f1": trained.optimized_validation_f1,
            "f1_loss": trained.reference_validation_f1 - trained.optimized_validation_f1,
            "generated_candidates": trained.search_audit.get("generated_candidates", 1),
            "accuracy_feasible_candidates": trained.search_audit.get("accuracy_feasible_candidates", 1),
            "pareto_candidates": trained.search_audit.get("pareto_candidates", 1),
            "selected_feature_state_bits": trained.compiled.feature_state_bits,
            "selected_tree_nodes": int(trained.model.tree_.node_count),
            "selected_depth": int(trained.model.get_depth()),
            "selected_num_thresholds": sum(len(s.thresholds) for s in trained.compiled.feature_specs.values()),
            "selected_candidate_id": trained.candidate_id,
            "evaluation": {
                "reference_macro_f1": evaluated.reference_macro_f1,
                "optimized_macro_f1": evaluated.macro_f1,
                "difference": evaluated.macro_f1 - evaluated.reference_macro_f1,
            },
            "search": trained.search_audit,
            "optimization": {
                "validation_f1_before": trained.reference_validation_f1,
                "validation_f1_after": trained.optimized_validation_f1,
                "max_f1_loss": self.config.packetdt.max_accuracy_loss,
                "constraint_satisfied": trained.optimized_validation_f1 + self.config.packetdt.max_accuracy_loss + 1e-12 >= trained.reference_validation_f1,
                "state_bits_before": len(reference_features) * ORIGINAL_FEATURE_STATE_BITS,
                "state_bits_after": after[0],
                "reference_compact_state_bits": before[0],
                "thresholds_before": before[3],
                "thresholds_after": after[3],
                "nodes_before": before[1],
                "nodes_after": after[1],
                "depth_before": before[2],
                "depth_after": after[2],
            },
            "deployment": {
                "num_features": len(trained.compiled.feature_specs),
                "feature_state_bits": resources.feature_state_bits,
                "metadata_bits": resources.metadata_bits,
                "logical_entry_bits": resources.logical_entry_bits,
                "aligned_entry_bits": resources.aligned_entry_bits,
                "register_words_per_flow": resources.register_words_per_flow,
                "estimated_flow_capacity": resources.estimated_flow_capacity,
                "tree_table_entries": resources.tree_table_entries,
                "tcam_stages": resources.tcam_stages,
                "tcam_memory_mb": resources.tcam_memory_mb,
                "target_feasible": resources.target_feasible,
                "backend_limitations": trained.compiled.backend_limitations(),
            },
            "equivalence": asdict(evaluated.equivalence),
        }


def run_packetdt(config: ExperimentConfig, output_dir: Path) -> ModelResult:
    return PacketDT(config).run(output_dir)
