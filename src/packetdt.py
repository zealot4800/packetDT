from __future__ import annotations

import math
import hashlib
import pickle
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data import load_full_flow_dataset
# Preserve historical imports and pickle lookups while separating state semantics.
from .packetdt_state import (
    STATEFUL_FEATURES, FEATURE_SEMANTICS, SEMANTICS_VERSION,
    ORIGINAL_FEATURE_STATE_BITS, STATE_LAYOUT_VERSION, DEFAULT_FINGERPRINT_BITS,
    VALID_BITS, DIRECTION_BITS, STATE_STATUS_CODES, STATE_COUNTER_NAMES,
    FeatureStateSpec, CompiledPacketDT, logical_bits_for_states, threshold_region,
    synthesize_feature_spec, encode_concrete_value, predicate_from_abstract,
    _validate_nonnegative_integer, _validate_feature_domain,
)
from .packetdt_tree import _PacketTree, _copy_reference  # compatibility exports
from .milp import optimize_tree_milp
from .packetdt_training import train_cost_sensitive_reference
from .regions import validate_region_partition
from .resources import (
    ResourceReport,
    TargetProfile,
    estimate_packetdt_resources,
)
from .tree import (
    ModelResult,
    calculate_macro_f1,
    calculate_weighted_f1,
    extract_thresholds_by_feature,
    predict_with_path,
    save_class_metrics,
    save_model_artifacts,
    select_top_k_features,
    serialize_tree,
    write_json,
)


@dataclass
class TrainedPacketDT:
    model: Any
    features: list[str]
    compiled: CompiledPacketDT
    reference: Any
    reference_validation_f1: float
    optimized_validation_f1: float
    reference_features: list[str] | None = None
    optimizer_report: dict[str, Any] = field(default_factory=dict)
    candidate_id: str = "reference_milp_optimization"
    timings: dict[str, float] = field(default_factory=dict)
    training_report: dict[str, Any] = field(default_factory=dict)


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
    weighted_f1: float
    reference_weighted_f1: float


def _saved_test_signature(split: Any, features: list[str]) -> str:
    """Bind a saved result to the exact prepared evaluation rows."""
    digest = hashlib.sha256()
    for values in (split.X_test[features], split.y_test):
        digest.update(pd.util.hash_pandas_object(values, index=True).values.tobytes())
    digest.update(repr(features).encode("utf-8"))
    return digest.hexdigest()


def _tree_cost(model: Any, features: list[str], *, snapshot: bool = False) -> tuple[int, int, int, int]:
    thresholds = extract_thresholds_by_feature(model, features)
    return (sum(synthesize_feature_spec(f, ts, snapshot=snapshot).logical_bits for f, ts in thresholds.items()),
            model.tree_.node_count, model.get_depth(), sum(map(len, thresholds.values())))


class PacketDT:
    """Joint tree/state optimization followed by exact compact-state compilation."""

    def __init__(
        self, config: ExperimentConfig | None = None, *,
        candidate_features: tuple[str, ...] = STATEFUL_FEATURES,
    ):
        self.config = config
        self.candidate_features = candidate_features

    @property
    def feature_semantics(self) -> dict[str, str]:
        return FEATURE_SEMANTICS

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
        nodes = {node["node_id"]: node for node in compiled.tree["nodes"]}
        return self._predict_compiled_with_nodes(compiled, sample, nodes)

    @staticmethod
    def _predict_compiled_with_nodes(
        compiled: CompiledPacketDT,
        sample: pd.Series,
        nodes: dict[int, dict[str, Any]],
    ) -> tuple[str, list[int]]:
        """Execute with a caller-owned lookup, reusable across a validation batch."""
        states = {
            feature: encode_concrete_value(float(sample[feature]), spec)
            for feature, spec in compiled.feature_specs.items()
        }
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

    def train(self, split: Any, *, deadline: float | None = None) -> TrainedPacketDT:
        if self.config is None:
            raise ValueError("PacketDT training requires an experiment configuration")
        started = time.monotonic()
        options = self.config.packetdt
        if deadline is None:
            deadline = started + options.total_time_limit_seconds
        candidates = [f for f in self.candidate_features if f in split.X_train.columns]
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
        reference, reference_search = train_cost_sensitive_reference(
            X_fit[selected], y_fit, X_val[selected], y_val,
            options=options, seed=self.config.seed, deadline=deadline)
        training_report = dict(
            method='cost_sensitive_supervised_tree_search', selected_reference='supervised_tree',
            reference_search=reference_search,
            selection_metric='validation_macro_f1',
            selection_split='stratified_training_holdout',
            selected_reference_parameters=reference_search['selected_parameters'])
        reference_f1 = calculate_macro_f1(y_val, reference.predict(X_val[selected]))
        reference_fit_f1 = calculate_macro_f1(y_fit, reference.predict(X_fit[selected]))
        reference_finished = time.monotonic()
        model, report = optimize_tree_milp(
            _copy_reference(reference), selected, self.feature_semantics,
            X_fit, y_fit, X_val, y_val,
            reference_fit_f1 - options.max_accuracy_loss,
            reference_f1 - options.max_accuracy_loss,
            options.max_accuracy_loss,
            deadline=deadline,
        )
        print(f"PacketDT MILP: {report.status}; solves={report.solves}", flush=True)
        accepted = not report.returned_reference
        compilation_started = time.monotonic()
        trained = TrainedPacketDT(
            model=model, features=selected, compiled=self.compile(model, selected),
            reference=reference, reference_validation_f1=reference_f1,
            optimized_validation_f1=calculate_macro_f1(y_val, model.predict(X_val[selected])),
            reference_features=list(selected), optimizer_report=asdict(report),
            training_report=training_report,
            candidate_id="reference:optimized" if accepted else "reference",
        )
        equivalence, _ = self.validate_exact_equivalence(
            trained, pd.concat([X_fit, X_val], ignore_index=True))
        trained.optimizer_report["compilation_equivalence"] = asdict(equivalence)
        trained.timings = {
            "reference_training_seconds": reference_finished - started,
            "optimization_seconds": compilation_started - reference_finished,
            "compilation_and_training_equivalence_seconds": time.monotonic() - compilation_started,
        }
        return trained

    def validate_exact_equivalence(
        self, trained: TrainedPacketDT, samples: pd.DataFrame
    ) -> tuple[EquivalenceReport, np.ndarray]:
        """Bound temporary decision-path storage independently of dataset size."""
        compiled = trained.compiled.to_dict()
        regions = compiled["classification_regions"]
        validate_region_partition(regions, compiled["feature_specs"], compiled["features"])
        regions_by_leaf = {region["leaf_id"]: region for region in regions}
        reports, predictions = [], []
        for offset in range(0, max(1, len(samples)), 512):
            report, values = self._validate_exact_equivalence_batch(
                trained, samples.iloc[offset:offset + 512], regions_by_leaf)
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
        self, trained: TrainedPacketDT, samples: pd.DataFrame,
        regions_by_leaf: dict[int, dict[str, Any]] | None = None,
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

        if regions_by_leaf is None:
            regions_by_leaf = {
                region["leaf_id"]: region
                for region in compiled.to_dict()["classification_regions"]
            }
        compiled_predictions: list[str] = []
        compiled_paths: list[list[int]] = []
        nodes = {node["node_id"]: node for node in compiled.tree["nodes"]}
        for _, sample in samples.iterrows():
            prediction, path = self._predict_compiled_with_nodes(compiled, sample, nodes)
            region = regions_by_leaf.get(path[-1])
            if region is None or prediction != region["prediction"] or any(
                not (low <= encode_concrete_value(float(sample[feature]), compiled.feature_specs[feature]) <= high)
                for feature, (low, high) in region["bounds"].items()
            ):
                raise ValueError("PacketDT classification region disagrees with compact execution")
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

    def evaluate(self, split: Any, *, deadline: float | None = None) -> EvaluatedPacketDT:
        if self.config is None:
            raise ValueError("PacketDT evaluation requires an experiment configuration")
        if deadline is None:
            deadline = time.monotonic() + self.config.packetdt.total_time_limit_seconds
        trained = self.train(split, deadline=deadline)
        evaluation_started = time.monotonic()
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
        evaluated = EvaluatedPacketDT(
            trained, predictions, calculate_macro_f1(split.y_test, predictions),
            resources, equivalence,
            calculate_macro_f1(split.y_test, trained.reference.predict(split.X_test[trained.reference_features or trained.features])),
            calculate_weighted_f1(split.y_test, predictions),
            calculate_weighted_f1(split.y_test, trained.reference.predict(split.X_test[trained.reference_features or trained.features])),
        )
        trained.timings["test_evaluation_and_resources_seconds"] = time.monotonic() - evaluation_started
        return evaluated

    def load_saved_model(self, output_dir: Path, split: Any) -> tuple[Any, list[str], CompiledPacketDT]:
        """Load the optimized model without repeating training or MILP."""
        if self.config is None:
            raise ValueError("PacketDT saved-model loading requires an experiment configuration")
        model_path = output_dir / "model.pkl"
        report_path = output_dir / "packetdt_report.json"
        if not model_path.is_file() or not report_path.is_file():
            raise FileNotFoundError(
                f"PacketDT training artifacts are missing from {output_dir}; run packetdt first"
            )
        import json
        with model_path.open("rb") as handle:
            payload = pickle.load(handle)
        expected = {
            "dataset": self.config.dataset.name,
            "target": self.config.target.name,
            "seed": self.config.seed,
            "packetdt": asdict(self.config.packetdt),
            "score_metric": "macro_f1",
        }
        if not isinstance(payload, dict) or payload.get("training_config") != expected:
            raise ValueError(
                f"{model_path} was trained with different or older settings; retrain PacketDT"
            )
        features = payload.get("features")
        if not isinstance(features, list) or not features or any(
            feature not in STATEFUL_FEATURES for feature in features
        ) or len(set(features)) != len(features):
            raise ValueError(f"{model_path} has invalid PacketDT features")
        if payload.get("test_signature") != _saved_test_signature(split, features):
            raise ValueError(f"{model_path} does not match the current prepared test data")
        model = payload.get("model")
        if model is None or not hasattr(model, "predict"):
            raise ValueError(f"{model_path} has no trained model")
        compiled = self.compile(model, features)
        saved_compiler = payload.get("compiler")
        current_compiler = compiled.to_dict()
        if not isinstance(saved_compiler, dict) or any(
            saved_compiler.get(key) != value for key, value in current_compiler.items()
        ):
            raise ValueError(f"{model_path} compiler payload disagrees with the selected tree")
        with report_path.open("r", encoding="utf-8") as handle:
            report = json.load(handle)
        if (report.get("dataset") != self.config.dataset.name
                or report.get("target") != self.config.target.name
                or report.get("selected_candidate_id") != payload.get("candidate_id")):
            raise ValueError(f"{report_path} does not match the selected PacketDT model")
        return model, features, compiled

    def run(self, output_dir: Path) -> ModelResult:
        if self.config is None:
            raise ValueError("PacketDT run requires an experiment configuration")
        started = time.monotonic()
        deadline = started + self.config.packetdt.total_time_limit_seconds
        np.random.seed(self.config.seed)
        split = load_full_flow_dataset(self.config.dataset)
        loaded = time.monotonic()
        evaluated = self.evaluate(split, deadline=deadline)
        trained = evaluated.trained
        trained.timings["data_loading_seconds"] = loaded - started
        artifact_started = time.monotonic()
        result = ModelResult.from_resources(
            model="PacketDT", dataset=self.config.dataset.name,
            target=self.config.target.name, seed=self.config.seed,
            macro_f1=evaluated.macro_f1,
            weighted_f1=evaluated.weighted_f1, max_depth=trained.model.get_depth(),
            num_features=len(trained.compiled.feature_specs),
            test_samples=len(split.y_test), resources=evaluated.resources,
        )
        compiler_payload = trained.compiled.to_dict()
        compiler_payload["candidate_id"] = trained.candidate_id
        compiler_payload["optimization"] = {
            **asdict(self.config.packetdt),
            "objective": "lexicographic joint tree-state MILP",
            "resource_priority": ["feature_state_bits", "tree_nodes", "num_thresholds", "depth"],
        }
        save_class_metrics(output_dir / "class_metrics.csv", split.y_test, evaluated.predictions)
        save_model_artifacts(
            output_dir,
            result,
            {
                "model": trained.model,
                "features": trained.features,
                "compiler": compiler_payload,
                "candidate_id": trained.candidate_id,
                "training": trained.training_report,
                "training_config": {
                    "dataset": self.config.dataset.name,
                    "target": self.config.target.name,
                    "seed": self.config.seed,
                    "packetdt": asdict(self.config.packetdt),
                    "score_metric": "macro_f1",
                },
                "test_signature": _saved_test_signature(split, trained.features),
            },
            config=self.config,
        )
        report = self._report(evaluated)
        report["timing"] = {
            **trained.timings,
            "artifact_preparation_and_writing_seconds": time.monotonic() - artifact_started,
            "elapsed_seconds_at_report": time.monotonic() - started,
            "total_budget_seconds": self.config.packetdt.total_time_limit_seconds,
            "deadline_exceeded_at_report": time.monotonic() > deadline,
            "budget_overrun_seconds_at_report": max(0., time.monotonic() - deadline),
            "deadline_policy": "shared_deadline_with_required_validation_and_artifact_finalization",
        }
        write_json(output_dir / "packetdt_report.json", report)
        return result

    def _report(self, evaluated: EvaluatedPacketDT) -> dict[str, Any]:
        trained = evaluated.trained
        before = _tree_cost(trained.reference, trained.reference_features or trained.features)
        after = _tree_cost(trained.model, trained.features)
        reference_features = extract_thresholds_by_feature(trained.reference, trained.reference_features or trained.features)
        resources = evaluated.resources
        return {
            "model": "PacketDT",
            "dataset": self.config.dataset.name,
            "training_features": trained.features,
            "training": trained.training_report,
            "state_cost_scope": "compact online state",
            "target": self.config.target.name,
            "reference_f1": trained.reference_validation_f1,
            "selected_f1": trained.optimized_validation_f1,
            "f1_loss": trained.reference_validation_f1 - trained.optimized_validation_f1,
            "selected_feature_state_bits": trained.compiled.feature_state_bits,
            "selected_tree_nodes": int(trained.model.tree_.node_count),
            "selected_depth": int(trained.model.get_depth()),
            "selected_num_thresholds": sum(len(s.thresholds) for s in trained.compiled.feature_specs.values()),
            "selected_candidate_id": trained.candidate_id,
            "optimality": {
                "global_optimality_proven": False,
                "neighborhood_optimality_proven": trained.optimizer_report.get("status") == "optimal",
                "certificate_scope": (
                    "reference_subtree_pruning_and_sample_route_equivalent_predicates"
                    if trained.optimizer_report.get("status") == "optimal" else "none"
                ),
            },
            "evaluation": {
                "reference_macro_f1": evaluated.reference_macro_f1,
                "optimized_macro_f1": evaluated.macro_f1,
                "reference_weighted_f1": evaluated.reference_weighted_f1,
                "optimized_weighted_f1": evaluated.weighted_f1,
                "difference": evaluated.macro_f1 - evaluated.reference_macro_f1,
            },
            "optimization": {
                "solver": trained.optimizer_report,
                "objective_priority": ["feature_state_bits", "tree_nodes", "num_thresholds", "depth"],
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
