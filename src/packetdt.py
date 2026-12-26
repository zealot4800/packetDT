"""PacketDT: joint tree/state optimization compiled to compact per-flow state."""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .comparison import model_directory
from .config import ExperimentConfig
from .data import DatasetSplit, load_full_flow_dataset
from .evaluation import Architecture, ModelEvaluation
from .milp import optimize_tree_milp
from .packetdt_state import (
    FEATURE_SEMANTICS,
    ORIGINAL_FEATURE_STATE_BITS,
    PACKETDT_FEATURES,
    CompiledPacketDT,
    state_at_most,
    synthesize_feature_spec,
    validate_feature_domain,
)
from .packetdt_training import train_cost_sensitive_reference
from .packetdt_tree import _copy_reference
from .regions import validate_region_partition
from .resources import ResourceReport, estimate_packetdt_resources
from .tree import (
    calculate_macro_f1,
    calculate_weighted_f1,
    extract_thresholds_by_feature,
    select_top_k_features,
    serialize_tree,
)

RESOURCE_PRIORITY = ["feature_state_bits", "tree_nodes", "num_thresholds", "depth"]


@dataclass
class TrainedPacketDT:
    model: Any
    features: list[str]
    compiled: CompiledPacketDT
    reference: Any
    reference_validation_f1: float
    optimized_validation_f1: float
    optimizer_report: dict[str, Any]
    training_report: dict[str, Any]
    candidate_id: str
    timings: dict[str, float]


@dataclass(frozen=True)
class EquivalenceReport:
    samples: int
    predicates: int
    predicate_checks: int
    predicate_mismatches: int
    prediction_agreement: float
    path_agreement: float
    exact: bool


def _saved_test_signature(split: DatasetSplit, features: list[str]) -> str:
    """Bind a saved result to the exact prepared evaluation rows."""
    digest = hashlib.sha256()
    for values in (split.X_test[features], split.y_test):
        digest.update(pd.util.hash_pandas_object(values, index=True).values.tobytes())
    digest.update(repr(features).encode("utf-8"))
    return digest.hexdigest()


def _tree_cost(model: Any, features: list[str]) -> tuple[int, int, int, int]:
    """(compact state bits, nodes, depth, thresholds) of a tree."""
    thresholds = extract_thresholds_by_feature(model, features)
    return (sum(synthesize_feature_spec(f, ts).logical_bits for f, ts in thresholds.items()),
            model.tree_.node_count, model.get_depth(), sum(map(len, thresholds.values())))


def validate_exact_equivalence(
    model: Any, features: list[str], compiled: CompiledPacketDT, samples: pd.DataFrame,
) -> tuple[EquivalenceReport, np.ndarray]:
    """Check that compact-state execution reproduces the tree on every sample.

    Three things must hold: each compiled predicate agrees with the concrete
    comparison, the compact execution reaches the same leaf (hence the same
    path and label) as the tree, and each sample lies inside the
    classification region exported for its leaf. Returns the report and the
    compact-execution predictions.
    """
    validate_feature_domain(samples, features)
    exported = compiled.to_dict()
    regions = exported["classification_regions"]
    validate_region_partition(regions, exported["feature_specs"], exported["features"])

    states = compiled.encode(samples)
    predicate_count = sum(len(spec.thresholds) for spec in compiled.feature_specs.values())
    predicate_mismatches = 0
    for feature, spec in compiled.feature_specs.items():
        concrete = samples[feature].to_numpy(dtype=np.float32).astype(float)
        for threshold in spec.thresholds:
            predicate_mismatches += int(np.count_nonzero(
                (concrete <= threshold) != state_at_most(spec, states[feature], threshold)))

    leaves = compiled.execute(states, len(samples))
    leaf_labels = np.array([str(node["prediction"]) for node in compiled.tree["nodes"]])
    predictions = leaf_labels[leaves]
    regions_by_leaf = {region["leaf_id"]: region for region in regions}
    for leaf in np.unique(leaves):
        region = regions_by_leaf.get(int(leaf))
        rows = leaves == leaf
        if region is None or region["prediction"] != leaf_labels[leaf] or any(
            ((states[feature][rows] < low) | (states[feature][rows] > high)).any()
            for feature, (low, high) in region["bounds"].items()
        ):
            raise ValueError("PacketDT classification region disagrees with compact execution")

    if len(samples):
        prediction_agreement = float(np.mean(np.asarray(model.predict(samples[features])).astype(str) == predictions))
        path_agreement = float(np.mean(model.apply(samples[features]) == leaves))
    else:
        prediction_agreement = path_agreement = 1.0
    exact = predicate_mismatches == 0 and prediction_agreement == 1.0 and path_agreement == 1.0
    if not exact:
        raise ValueError(
            "PacketDT exact-equivalence validation failed: "
            f"predicate_mismatches={predicate_mismatches}, "
            f"prediction_agreement={prediction_agreement:.6f}, "
            f"path_agreement={path_agreement:.6f}"
        )
    return EquivalenceReport(
        samples=len(samples), predicates=predicate_count,
        predicate_checks=len(samples) * predicate_count,
        predicate_mismatches=predicate_mismatches,
        prediction_agreement=prediction_agreement,
        path_agreement=path_agreement, exact=exact,
    ), predictions


class PacketDT(Architecture):
    """Joint tree/state optimization followed by exact compact-state compilation.

    `PacketDT()` without a configuration can only `compile` an existing tree.
    """

    key = "packetdt"
    label = "PacketDT"

    def __init__(
        self, config: ExperimentConfig | None = None, *,
        candidate_features: tuple[str, ...] = PACKETDT_FEATURES,
    ):
        self.config = config
        self.candidate_features = candidate_features

    def compile(self, model: Any, features: list[str]) -> CompiledPacketDT:
        thresholds = extract_thresholds_by_feature(model, features)
        specs = {
            feature: synthesize_feature_spec(feature, thresholds[feature])
            for feature in features
            if feature in thresholds
        }
        options = self.config.packetdt if self.config else None
        widths = {} if options is None else dict(
            fingerprint_bits=options.fingerprint_bits,
            direction_bits=options.direction_bits,
            valid_bits=options.valid_bits,
        )
        return CompiledPacketDT(specs, serialize_tree(model, features), **widths)

    def train(self, split: DatasetSplit, deadline: float) -> TrainedPacketDT:
        started = time.monotonic()
        options, seed = self.config.packetdt, self.config.seed
        candidates = [f for f in self.candidate_features if f in split.X_train.columns]
        if not candidates:
            raise ValueError("PacketDT has no supported stateful candidate features")
        validate_feature_domain(split.X_train, candidates)
        # A fixed stratified holdout comes only from training data. Test labels are
        # never used for feature selection, optimization, or loss-budget decisions.
        counts = split.y_train.value_counts()
        common = split.y_train.map(counts).to_numpy() >= 2
        common_rows = np.flatnonzero(common)
        if len(common_rows) < 2:
            raise ValueError("PacketDT validation requires a class with at least two training rows")
        validation_size = max(int((counts >= 2).sum()), math.ceil(0.2 * len(common_rows)))
        fit_rows, validation_rows = train_test_split(
            common_rows, test_size=validation_size, random_state=seed,
            stratify=split.y_train.iloc[common_rows],
        )
        # Singleton classes remain in fitting data rather than making stratification
        # fail or discarding the only available example of a class.
        fit_rows = np.concatenate([fit_rows, np.flatnonzero(~common)])
        X_fit, y_fit = split.X_train.iloc[fit_rows], split.y_train.iloc[fit_rows]
        X_val, y_val = split.X_train.iloc[validation_rows], split.y_train.iloc[validation_rows]
        limit = min(options.max_features, len(candidates))
        selected = candidates if limit == len(candidates) else select_top_k_features(
            X_fit, y_fit, limit, seed, candidates
        )
        reference, reference_search = train_cost_sensitive_reference(
            X_fit[selected], y_fit, X_val[selected], y_val,
            options=options, seed=seed, deadline=deadline)
        training_report = dict(
            method="cost_sensitive_supervised_tree_search", selected_reference="supervised_tree",
            reference_search=reference_search,
            selection_metric="validation_macro_f1",
            selection_split="stratified_training_holdout",
            selected_reference_parameters=reference_search["selected_parameters"])
        reference_f1 = calculate_macro_f1(y_val, reference.predict(X_val[selected]))
        reference_fit_f1 = calculate_macro_f1(y_fit, reference.predict(X_fit[selected]))
        reference_finished = time.monotonic()
        model, report = optimize_tree_milp(
            _copy_reference(reference), selected, FEATURE_SEMANTICS,
            X_fit, y_fit, X_val, y_val,
            reference_fit_f1 - options.max_accuracy_loss,
            reference_f1 - options.max_accuracy_loss,
            options.max_accuracy_loss,
            deadline=deadline,
        )
        print(f"PacketDT MILP: {report.status}; solves={report.solves}", flush=True)
        compilation_started = time.monotonic()
        compiled = self.compile(model, selected)
        equivalence, _ = validate_exact_equivalence(
            model, selected, compiled, pd.concat([X_fit, X_val], ignore_index=True))
        return TrainedPacketDT(
            model=model, features=selected, compiled=compiled,
            reference=reference, reference_validation_f1=reference_f1,
            optimized_validation_f1=calculate_macro_f1(y_val, model.predict(X_val[selected])),
            optimizer_report={**asdict(report), "compilation_equivalence": asdict(equivalence)},
            training_report=training_report,
            candidate_id="reference" if report.returned_reference else "reference:optimized",
            timings={
                "reference_training_seconds": reference_finished - started,
                "optimization_seconds": compilation_started - reference_finished,
                "compilation_and_training_equivalence_seconds": time.monotonic() - compilation_started,
            },
        )

    def evaluate(self) -> ModelEvaluation:
        config, options = self.config, self.config.packetdt
        started = time.monotonic()
        deadline = started + options.total_time_limit_seconds
        np.random.seed(config.seed)
        split = load_full_flow_dataset(config.dataset)
        loaded = time.monotonic()
        trained = self.train(split, deadline)

        evaluation_started = time.monotonic()
        equivalence, predictions = validate_exact_equivalence(
            trained.model, trained.features, trained.compiled, split.X_test)
        resources = self._resources(trained.model, trained.compiled)
        reference_predictions = trained.reference.predict(split.X_test[trained.features])
        test_scores = {
            "reference_macro_f1": calculate_macro_f1(split.y_test, reference_predictions),
            "optimized_macro_f1": calculate_macro_f1(split.y_test, predictions),
            "reference_weighted_f1": calculate_weighted_f1(split.y_test, reference_predictions),
            "optimized_weighted_f1": calculate_weighted_f1(split.y_test, predictions),
        }
        trained.timings["test_evaluation_and_resources_seconds"] = time.monotonic() - evaluation_started
        trained.timings["data_loading_seconds"] = loaded - started

        artifact_started = time.monotonic()
        report = self._report(trained, resources, equivalence, test_scores)

        def timed_report() -> dict[str, Any]:
            """Rendered when the report is written, so the timing covers the whole run."""
            now = time.monotonic()
            return {**report, "timing": {
                **trained.timings,
                "artifact_preparation_and_writing_seconds": now - artifact_started,
                "elapsed_seconds_at_report": now - started,
                "total_budget_seconds": options.total_time_limit_seconds,
                "deadline_exceeded_at_report": now > deadline,
                "budget_overrun_seconds_at_report": max(0., now - deadline),
                "deadline_policy": "shared_deadline_with_required_validation_and_artifact_finalization",
            }}

        return self._evaluation(
            split, predictions, resources,
            max_depth=trained.model.get_depth(),
            num_features=len(trained.compiled.feature_specs),
            model_payload={
                "model": trained.model,
                "features": trained.features,
                "compiler": {
                    **trained.compiled.to_dict(),
                    "candidate_id": trained.candidate_id,
                    "optimization": {
                        **asdict(options),
                        "objective": "lexicographic joint tree-state MILP",
                        "resource_priority": RESOURCE_PRIORITY,
                    },
                },
                "candidate_id": trained.candidate_id,
                "training": trained.training_report,
                "training_config": self._training_config(),
                "test_signature": _saved_test_signature(split, trained.features),
            },
            documents={"packetdt_report.json": timed_report},
        )

    def evaluate_saved(self, output_dir: Path | None = None) -> ModelEvaluation:
        """Evaluate the saved optimized model without repeating training or MILP."""
        split = load_full_flow_dataset(self.config.dataset)
        model, features, compiled = self.load_saved_model(
            output_dir or model_directory(self.config, self.key), split)
        return self._evaluation(
            split, model.predict(split.X_test[features]), self._resources(model, compiled),
            max_depth=model.get_depth(), num_features=len(compiled.feature_specs),
        )

    def load_saved_model(self, output_dir: Path, split: DatasetSplit) -> tuple[Any, list[str], CompiledPacketDT]:
        """Load model.pkl after checking it matches this configuration and test data."""
        model_path = output_dir / "model.pkl"
        report_path = output_dir / "packetdt_report.json"
        if not model_path.is_file() or not report_path.is_file():
            raise FileNotFoundError(
                f"PacketDT training artifacts are missing from {output_dir}; run packetdt first"
            )
        with model_path.open("rb") as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, dict) or payload.get("training_config") != self._training_config():
            raise ValueError(
                f"{model_path} was trained with different or older settings; retrain PacketDT"
            )
        features = payload.get("features")
        if (not isinstance(features, list) or not features
                or any(feature not in self.candidate_features for feature in features)
                or len(set(features)) != len(features)):
            raise ValueError(f"{model_path} has invalid PacketDT features")
        missing = set(features) - set(split.X_test.columns)
        if missing:
            raise ValueError(f"Saved PacketDT features are absent from test data: {sorted(missing)}")
        if payload.get("test_signature") != _saved_test_signature(split, features):
            raise ValueError(f"{model_path} does not match the current prepared test data")
        model = payload.get("model")
        if model is None or not hasattr(model, "predict"):
            raise ValueError(f"{model_path} has no trained model")
        compiled = self.compile(model, features)
        saved_compiler = payload.get("compiler")
        if not isinstance(saved_compiler, dict) or any(
            saved_compiler.get(key) != value for key, value in compiled.to_dict().items()
        ):
            raise ValueError(f"{model_path} compiler payload disagrees with the selected tree")
        with report_path.open("r", encoding="utf-8") as handle:
            report = json.load(handle)
        if (report.get("dataset") != self.config.dataset.name
                or report.get("target") != self.config.target.name
                or report.get("selected_candidate_id") != payload.get("candidate_id")):
            raise ValueError(f"{report_path} does not match the selected PacketDT model")
        return model, features, compiled

    def _training_config(self) -> dict[str, Any]:
        """Settings a saved model is bound to."""
        return {
            "dataset": self.config.dataset.name,
            "target": self.config.target.name,
            "seed": self.config.seed,
            "packetdt": asdict(self.config.packetdt),
            "score_metric": "macro_f1",
            "candidate_features": list(self.candidate_features),
        }

    def _resources(self, model: Any, compiled: CompiledPacketDT) -> ResourceReport:
        return estimate_packetdt_resources(
            self.config.target,
            sum(node["is_leaf"] for node in compiled.tree["nodes"]),
            compiled.feature_state_bits,
            len(compiled.feature_specs),
            fingerprint_bits=compiled.fingerprint_bits,
            direction_bits=compiled.direction_bits,
            valid_bits=compiled.valid_bits,
            within_backend_limits=not compiled.backend_limitations(),
            tree_nodes=model.tree_.node_count,
            num_thresholds=sum(len(spec.thresholds) for spec in compiled.feature_specs.values()),
        )

    def _report(self, trained: TrainedPacketDT, resources: ResourceReport,
                equivalence: EquivalenceReport, test_scores: dict[str, float]) -> dict[str, Any]:
        options = self.config.packetdt
        before = _tree_cost(trained.reference, trained.features)
        after = _tree_cost(trained.model, trained.features)
        reference_features = extract_thresholds_by_feature(trained.reference, trained.features)
        optimal = trained.optimizer_report.get("status") == "optimal"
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
            "selected_num_thresholds": after[3],
            "selected_candidate_id": trained.candidate_id,
            "optimality": {
                "global_optimality_proven": False,
                "neighborhood_optimality_proven": optimal,
                "certificate_scope": (
                    "reference_subtree_pruning_and_sample_route_equivalent_predicates"
                    if optimal else "none"
                ),
            },
            "evaluation": {
                **test_scores,
                "difference": test_scores["optimized_macro_f1"] - test_scores["reference_macro_f1"],
            },
            "optimization": {
                "solver": trained.optimizer_report,
                "objective_priority": RESOURCE_PRIORITY,
                "validation_f1_before": trained.reference_validation_f1,
                "validation_f1_after": trained.optimized_validation_f1,
                "max_f1_loss": options.max_accuracy_loss,
                "constraint_satisfied": (trained.optimized_validation_f1 + options.max_accuracy_loss + 1e-12
                                         >= trained.reference_validation_f1),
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
            "equivalence": asdict(equivalence),
        }
