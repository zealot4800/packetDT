from __future__ import annotations

import contextlib
import gc
import hashlib
import io
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .adaflow import AdaFlow
from .leo import LEO
from .llsy import IISy
from .netbeacon import NetBeacon
from .config import ExperimentConfig
from .comparison import results_directory, splidt_results_directory
from .data import load_full_flow_dataset, load_partition_dataset, split_window_dataset
from .resources import (
    ResourceReport,
    TargetProfile,
    estimate_adaflow_resources,
    estimate_packetdt_resources,
    estimate_splidt_resources,
)
from .packetdt import PacketDT
from .tree import calculate_macro_f1, save_class_metrics, write_metrics_rows


# Generic pressure proxy only; this is not an architecture-specific runtime.
@dataclass(frozen=True)
class AllocationResult:
    admitted_mask: np.ndarray
    state_capacity: int
    admitted_flows: int
    unresolved_flows: int


def sample_indices(source_count: int, requested_count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if requested_count <= source_count:
        return rng.choice(source_count, requested_count, replace=False)
    repeats, remainder = divmod(requested_count, source_count)
    indices = np.tile(np.arange(source_count, dtype=np.int64), repeats)
    if remainder:
        indices = np.concatenate([indices, rng.choice(source_count, remainder, replace=False)])
    rng.shuffle(indices)
    return indices


def two_choice_allocation(flow_count: int, capacity: int, seed: int) -> AllocationResult:
    admitted = np.zeros(flow_count, dtype=bool)
    if capacity <= 0:
        return AllocationResult(admitted, 0, 0, flow_count)

    rng = np.random.default_rng(seed)
    primary = rng.integers(0, capacity, size=flow_count, dtype=np.int64)
    secondary = rng.integers(0, capacity, size=flow_count, dtype=np.int64)
    occupied = np.zeros(capacity, dtype=bool)
    for index in range(flow_count):
        first = int(primary[index])
        if not occupied[first]:
            occupied[first] = True
            admitted[index] = True
            continue
        second = int(secondary[index])
        if not occupied[second]:
            occupied[second] = True
            admitted[index] = True

    admitted_flows = int(admitted.sum())
    return AllocationResult(admitted, capacity, admitted_flows, flow_count - admitted_flows)


@dataclass
class ModelEvaluation:
    key: str
    label: str
    y_true: np.ndarray
    predictions: np.ndarray
    train_majority_label: str
    resources: ResourceReport
    max_depth: int
    num_features: int
    num_partitions: int = 1


@dataclass(frozen=True)
class Population:
    y_true: np.ndarray
    predictions: np.ndarray


def run_flow_count_metrics(config: ExperimentConfig, *, allow_capacity_proxy: bool = False) -> list[Path]:
    """Evaluate adapters; synthetic population pressure requires explicit opt-in."""
    if allow_capacity_proxy:
        print("Capacity proxy: generic two-choice admission and majority-class fallback; not a paper-specific runtime.")
    output_paths = _model_metrics_output_paths(config)
    stale_output_path = _stale_dataset_metrics_output_path(config)
    legacy_output_path = _legacy_degradation_output_path(config)
    written_paths = []
    builders = [
        _evaluate_splidt,
        _evaluate_llsy,
        _evaluate_netbeacon,
        _evaluate_adaflow,
        _evaluate_leo,
        _evaluate_packetdt,
    ]
    for builder in builders:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                evaluation = builder(config)
                rows = (_build_flow_metrics_rows(config, [evaluation])[evaluation.key]
                        if allow_capacity_proxy else [])
            output_path = output_paths[evaluation.key]
            save_class_metrics(output_path.parent / "class_metrics.csv", evaluation.y_true, evaluation.predictions)
            write_metrics_rows(
                output_path,
                [_evaluation_metrics_row(config, evaluation)],
                replace_scope="evaluation",
                preserve_other_scopes=bool(rows),
            )
            if rows:
                write_metrics_rows(output_path, rows, replace_scope="flow_scaling")
            written_paths.append(output_path)
            del rows
            del evaluation
        except FileNotFoundError as exc:
            model_name = builder.__name__.removeprefix("_evaluate_")
            print(f"{model_name} skipped: {exc}", file=sys.stderr)
        finally:
            gc.collect()
    _remove_stale_csv(stale_output_path)
    _remove_legacy_degradation_csv(legacy_output_path)
    return written_paths


def run_saved_packetdt_scaling(config: ExperimentConfig) -> Path:
    """Run the generic flow-capacity proxy on the saved selected PacketDT tree."""
    print("Using saved PacketDT model; no candidate search or MILP optimization.")
    print("Capacity proxy: generic two-choice admission and majority-class fallback; not packet replay.")
    evaluation = _evaluate_packetdt_saved(config)
    output_path = _model_metrics_output_paths(config)["packetdt"]
    save_class_metrics(output_path.parent / "class_metrics.csv", evaluation.y_true, evaluation.predictions)
    write_metrics_rows(
        output_path, [_evaluation_metrics_row(config, evaluation)],
        replace_scope="evaluation",
    )
    write_metrics_rows(
        output_path, _build_flow_metrics_rows(config, [evaluation])["packetdt"],
        replace_scope="flow_scaling",
    )
    return output_path


def _model_metrics_output_paths(config: ExperimentConfig) -> dict[str, Path]:
    base = results_directory(config)
    return {
        "splidt": splidt_results_directory(config) / "metrics.csv",
        "llsy": base / "llsy" / "metrics.csv",
        "netbeacon": base / "netbeacon" / "metrics.csv",
        "adaflow": base / "adaflow" / "metrics.csv",
        "leo": base / "leo" / "metrics.csv",
        "packetdt": base / "packetdt" / "metrics.csv",
    }


def _stale_dataset_metrics_output_path(config: ExperimentConfig) -> Path:
    return results_directory(config) / "metrics.csv"


def _legacy_degradation_output_path(config: ExperimentConfig) -> Path:
    return results_directory(config) / "degradation" / "flow_accuracy_degradation.csv"


def _remove_stale_csv(output_path: Path) -> None:
    if output_path.exists():
        output_path.unlink()


def _remove_legacy_degradation_csv(output_path: Path) -> None:
    if output_path.exists():
        output_path.unlink()
    try:
        output_path.parent.rmdir()
    except OSError:
        pass


def _evaluate_splidt(config: ExperimentConfig) -> ModelEvaluation:
    directory = splidt_results_directory(config)
    required = ("manifest.json", "selection.json", "best_model.pkl", "selected_test_predictions.csv")
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Saved SpliDT search artifacts are missing from {directory}: {', '.join(missing)}; "
            "run splidt first"
        )
    with (directory / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if (manifest.get("dataset") != config.dataset.name
            or manifest.get("target") != config.target.name
            or manifest.get("seed") != config.seed):
        raise ValueError(f"{directory} was searched with a different dataset, target, or seed")
    if manifest.get("score_metric") != "macro_f1":
        raise ValueError(f"{directory} used an older score; rerun splidt")
    from .splidt_search import predict_saved, search_signature
    if manifest.get("backend") != "official_splidt":
        raise ValueError(f"{directory} used the previous local optimizer; rerun splidt")
    if manifest.get("search_signature") != search_signature(config):
        raise ValueError(f"{directory} used a different official SpliDT scenario; rerun splidt")
    if manifest.get("status") != "complete":
        raise ValueError(f"{directory} has not completed its HyperMapper search")
    with (directory / "selection.json").open(encoding="utf-8") as handle:
        selected = json.load(handle)
    if selected.get("status") != "complete":
        raise ValueError(f"{directory} has no feasible selected SpliDT model")
    if selected.get("completed_evaluations") != manifest.get("completed_evaluations"):
        raise ValueError(f"{directory} has not completed its configured search budget")
    with (directory / "best_model.pkl").open("rb") as handle:
        model = pickle.load(handle)
    parts = tuple(selected["partition_sizes"])
    if not isinstance(model, dict) or "root" not in model or len(parts) < 2:
        raise ValueError(f"{directory / 'best_model.pkl'} is not a SpliDT search model")
    data = load_partition_dataset(config.dataset, len(parts))
    windows = [split_window_dataset(config.dataset, data, [index + 1]) for index in range(len(parts))]
    truth, predictions = predict_saved(config, model, parts)
    saved = pd.read_csv(directory / "selected_test_predictions.csv")
    if (len(saved) != len(truth)
            or not np.array_equal(saved["label"].astype(str).to_numpy(), _string_array(truth))
            or not np.array_equal(saved["prediction"].astype(str).to_numpy(), _string_array(predictions))):
        raise ValueError("Saved SpliDT predictions disagree with the current prepared test data")
    selected_features = [model["features"]]
    resources = estimate_splidt_resources(
        TargetProfile.from_config(config.target),
        int(selected["feature_limit"]),
        int(selected["reference_feature_entries"]),
        int(selected["tree_entries"]),
    )
    # Use the capacity attached to the selected search candidate, rather than
    # substituting the different generic baseline resource formula.
    resources.estimated_flow_capacity = int(selected["estimated_flow_capacity"])
    return ModelEvaluation(
        key="splidt", label="SpliDT", y_true=_string_array(truth),
        predictions=_string_array(predictions),
        train_majority_label=_majority_label(windows[0].y_train),
        resources=resources, max_depth=int(selected["depth"]),
        num_features=len({feature for group in selected_features for feature in group}),
        num_partitions=len(parts),
    )


def _evaluate_llsy(config: ExperimentConfig) -> ModelEvaluation:
    evaluated = IISy(config).evaluate()
    split = evaluated.split
    return ModelEvaluation(
        key="llsy",
        label="IIsy",
        y_true=_string_array(split.y_test),
        predictions=_string_array(evaluated.predictions),
        train_majority_label=_majority_label(split.y_train),
        resources=evaluated.resources,
        max_depth=evaluated.model.get_depth(),
        num_features=len(evaluated.features),
    )


def _evaluate_netbeacon(config: ExperimentConfig) -> ModelEvaluation:
    evaluated = NetBeacon(config).evaluate()
    split = evaluated.split
    return ModelEvaluation(
        key="netbeacon",
        label="NetBeacon",
        y_true=_string_array(split.y_test),
        predictions=_string_array(evaluated.predictions),
        train_majority_label=_majority_label(split.y_train),
        resources=evaluated.resources,
        max_depth=max(
            [evaluated.stateless_model.get_depth(), evaluated.long_flow_model.get_depth()]
            + [model.get_depth() for model in evaluated.phase_models.values()]
        ),
        num_features=len({
            feature for program in [evaluated.stateless_program, evaluated.long_flow_program, *evaluated.programs.values()]
            for feature in program.features
        }),
    )


def _evaluate_adaflow(config: ExperimentConfig) -> ModelEvaluation:
    evaluated = AdaFlow(config).evaluate()
    split = evaluated.split
    return ModelEvaluation(
        key="adaflow",
        label="AdaFlow",
        y_true=_string_array(split.y_test),
        predictions=_string_array(evaluated.predictions),
        train_majority_label=_majority_label(split.y_train),
        resources=estimate_adaflow_resources(
            TargetProfile.from_config(config.target),
            len(evaluated.features),
            sum(feature.startswith("fl::") for feature in evaluated.features),
            evaluated.model.tree_.node_count,
            max(evaluated.phases),
        ),
        max_depth=evaluated.model.get_depth(),
        num_features=len(evaluated.features),
        num_partitions=1,
    )


def _evaluate_leo(config: ExperimentConfig) -> ModelEvaluation:
    evaluated = LEO(config).evaluate()
    split, model, selected = evaluated.split, evaluated.model, evaluated.features
    return ModelEvaluation(
        key="leo",
        label="LEO",
        y_true=_string_array(split.y_test),
        predictions=_string_array(evaluated.predictions),
        train_majority_label=_majority_label(split.y_train),
        resources=evaluated.resources,
        max_depth=model.get_depth(),
        num_features=len(selected),
    )


def _evaluate_packetdt(config: ExperimentConfig) -> ModelEvaluation:
    split = load_full_flow_dataset(config.dataset)
    packetdt = PacketDT(config)
    evaluated = packetdt.evaluate(split)

    return ModelEvaluation(
        key="packetdt",
        label="PacketDT",
        y_true=_string_array(split.y_test),
        predictions=_string_array(evaluated.predictions),
        train_majority_label=_majority_label(split.y_train),
        resources=evaluated.resources,
        max_depth=evaluated.trained.model.get_depth(),
        num_features=len(evaluated.trained.compiled.feature_specs),
        num_partitions=1,
    )


def _evaluate_packetdt_saved(config: ExperimentConfig) -> ModelEvaluation:
    split = load_full_flow_dataset(config.dataset)
    packetdt = PacketDT(config)
    model, features, compiled = packetdt.load_saved_model(
        results_directory(config) / "packetdt", split,
    )
    missing = set(features) - set(split.X_test.columns)
    if missing:
        raise ValueError(f"Saved PacketDT features are absent from test data: {sorted(missing)}")
    predictions = model.predict(split.X_test[features])
    resources = estimate_packetdt_resources(
        TargetProfile.from_config(config.target),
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
    return ModelEvaluation(
        key="packetdt",
        label="PacketDT",
        y_true=_string_array(split.y_test),
        predictions=_string_array(predictions),
        train_majority_label=_majority_label(split.y_train),
        resources=resources,
        max_depth=model.get_depth(),
        num_features=len(compiled.feature_specs),
    )


def _build_flow_metrics_rows(config: ExperimentConfig, evaluations: list[ModelEvaluation]) -> dict[str, list[dict[str, Any]]]:
    rows_by_model: dict[str, list[dict[str, Any]]] = {}
    for evaluation in evaluations:
        if evaluation.key == "llsy":
            # Prepared packet predictions do not exercise packet-rate limits,
            # queues, losses, or per-flow state. Resampling them cannot measure
            # concurrent-flow scalability.
            rows_by_model[evaluation.key] = []
            continue
        rows: list[dict[str, Any]] = []
        fallback_label = evaluation.train_majority_label
        label_ids = _label_ids(evaluation.y_true, evaluation.predictions, fallback_label)
        encoded_true = _encode_labels(evaluation.y_true, label_ids)
        encoded_predictions = _encode_labels(evaluation.predictions, label_ids)
        fallback_id = label_ids[fallback_label]
        for flow_count in config.scaling.requested_flows:
            population = _population_for_flow_count(evaluation, encoded_true, encoded_predictions, flow_count, config.seed)
            if evaluation.resources.feature_state_bits == 0:
                allocation = AllocationResult(np.ones(flow_count, dtype=bool), flow_count, flow_count, 0)
            else:
                allocation = two_choice_allocation(
                    flow_count,
                    int(evaluation.resources.estimated_flow_capacity or 0),
                    _stable_seed(config.seed, evaluation.key, flow_count, "allocation"),
                )
            rows.append(_row_for_population(config, evaluation, population, fallback_id, allocation))
        rows_by_model[evaluation.key] = rows
    return rows_by_model


def _evaluation_metrics_row(
    config: ExperimentConfig,
    evaluation: ModelEvaluation,
) -> dict[str, Any]:
    return {
        "dataset": config.dataset.name,
        "target": config.target.name,
        "model": evaluation.label,
        "seed": config.seed,
        "scope": "evaluation",
        "flow_count": "",
        "flows_used": "",
        "test_samples": len(evaluation.y_true),
        "macro_f1": calculate_macro_f1(evaluation.y_true, evaluation.predictions),
        "weighted_f1": float(
            f1_score(
                evaluation.y_true,
                evaluation.predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "max_depth": evaluation.max_depth,
        "num_features": evaluation.num_features,
        "num_partitions": evaluation.num_partitions,
        **_resource_columns(evaluation.resources),
    }


def _population_for_flow_count(
    evaluation: ModelEvaluation,
    encoded_true: np.ndarray,
    encoded_predictions: np.ndarray,
    flow_count: int,
    seed: int,
) -> Population:
    indices = sample_indices(
        len(encoded_true),
        flow_count,
        _stable_seed(seed, evaluation.key, flow_count),
    )
    return Population(
        y_true=encoded_true[indices],
        predictions=encoded_predictions[indices],
    )


def _row_for_population(
    config: ExperimentConfig,
    evaluation: ModelEvaluation,
    population: Population,
    fallback_id: int,
    allocation: AllocationResult,
) -> dict[str, Any]:
    y_true = population.y_true
    predictions = population.predictions

    overall_predictions = predictions.copy()
    if allocation.unresolved_flows:
        overall_predictions[~allocation.admitted_mask] = fallback_id

    return {
        "dataset": config.dataset.name,
        "target": config.target.name,
        "model": evaluation.label,
        "seed": config.seed,
        "scope": "flow_scaling",
        "flow_count": len(y_true),
        "flows_used": allocation.admitted_flows,
        "test_samples": len(evaluation.y_true),
        "macro_f1": calculate_macro_f1(y_true, overall_predictions),
        "weighted_f1": _weighted_f1(y_true, overall_predictions),
        "max_depth": evaluation.max_depth,
        "num_features": evaluation.num_features,
        "num_partitions": evaluation.num_partitions,
        **_resource_columns(evaluation.resources),
    }


def _resource_columns(resources: ResourceReport) -> dict[str, Any]:
    return {
        "tree_nodes": _blank_if_none(resources.tree_nodes),
        "num_thresholds": _blank_if_none(resources.num_thresholds),
        "feature_state_bits": _blank_if_none(resources.feature_state_bits),
        "metadata_bits": _blank_if_none(resources.metadata_bits),
        "logical_entry_bits": _blank_if_none(resources.logical_entry_bits),
        "aligned_entry_bits": _blank_if_none(resources.aligned_entry_bits),
        "estimated_flow_capacity": _blank_if_none(resources.estimated_flow_capacity),
        "feature_table_entries": resources.feature_table_entries,
        "tree_table_entries": resources.tree_table_entries,
        "total_table_entries": resources.total_table_entries,
        "tcam_blocks": resources.tcam_blocks,
        "tcam_stages": resources.tcam_stages,
        "tcam_capacity_mb": resources.tcam_capacity_mb,
        "tcam_memory_mb": resources.tcam_memory_mb,
        "register_words_per_flow": _blank_if_none(resources.register_words_per_flow),
        "within_tcam_capacity": resources.within_tcam_capacity,
        "within_stage_budget": resources.within_stage_budget,
        "within_backend_limits": resources.within_backend_limits,
        "target_feasible": resources.target_feasible,
    }


def _weighted_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))


def _label_ids(y_true: np.ndarray, predictions: np.ndarray, fallback_label: str) -> dict[str, int]:
    labels = sorted(set(y_true.tolist()) | set(predictions.tolist()) | {fallback_label})
    return {label: index for index, label in enumerate(labels)}


def _encode_labels(values: np.ndarray, label_ids: dict[str, int]) -> np.ndarray:
    return np.fromiter((label_ids[str(value)] for value in values), dtype=np.int64, count=len(values))


def _stable_seed(seed: int, *parts: object) -> int:
    digest = hashlib.blake2b(digest_size=8)
    digest.update(str(seed).encode("utf-8"))
    for part in parts:
        digest.update(b"|")
        digest.update(str(part).encode("utf-8"))
    return int.from_bytes(digest.digest(), "big") % (2**32)


def _string_array(values: Any) -> np.ndarray:
    return np.asarray(values).astype(str)


def _majority_label(labels: pd.Series) -> str:
    return str(labels.mode().iloc[0])


def _blank_if_none(value: Any) -> Any:
    return "" if value is None else value
