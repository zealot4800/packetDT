"""The common pipeline: one evaluation record and the files written from it.

Every architecture implements `Architecture.evaluate()` and returns a
`ModelEvaluation`. `Architecture.run()` writes that record to
results/<dataset>/<model>/:

    metrics.csv         one row per scope, columns METRICS_COLUMNS
    class_metrics.csv   per-label precision, recall, F1 and support
    model.pkl           the trained model payload
    *.json / *.csv      architecture-specific documents and class reports
"""
from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from .comparison import model_directory
from .config import ExperimentConfig
from .data import DatasetSplit
from .resources import ResourceReport
from .tree import calculate_macro_f1, calculate_weighted_f1

METRICS_COLUMNS = [
    "dataset",
    "target",
    "model",
    "seed",
    "scope",
    "flow_count",
    "flows_used",
    "test_samples",
    "macro_f1",
    "weighted_f1",
    "max_depth",
    "tree_nodes",
    "num_thresholds",
    "num_features",
    "feature_state_bits",
    "metadata_bits",
    "logical_entry_bits",
    "aligned_entry_bits",
    "register_words_per_flow",
    "estimated_flow_capacity",
    "feature_table_entries",
    "tree_table_entries",
    "total_table_entries",
    "tcam_blocks",
    "tcam_stages",
    "tcam_capacity_mb",
    "tcam_memory_mb",
    "within_tcam_capacity",
    "within_stage_budget",
    "within_backend_limits",
    "target_feasible",
]


def as_labels(values: Any) -> np.ndarray:
    return np.asarray(values).astype(str)


@dataclass
class ModelEvaluation:
    """Test predictions, resources and artifacts of one evaluated architecture."""

    key: str
    label: str
    y_true: np.ndarray = field(repr=False)
    predictions: np.ndarray = field(repr=False)
    train_majority_label: str
    resources: ResourceReport
    max_depth: int
    num_features: int
    # Pickled to model.pkl when present.
    model_payload: Any = field(default=None, repr=False)
    # File name -> JSON payload, or a callable producing it when the file is written.
    documents: dict[str, dict[str, Any] | Callable[[], dict[str, Any]]] = field(default_factory=dict, repr=False)
    # File name -> alternative predictions reported like class_metrics.csv.
    class_reports: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def macro_f1(self) -> float:
        return calculate_macro_f1(self.y_true, self.predictions)

    @property
    def weighted_f1(self) -> float:
        return calculate_weighted_f1(self.y_true, self.predictions)


class Architecture:
    """Base of every model runner: evaluate, then write the standard outputs."""

    key = ""
    label = ""

    def __init__(self, config: ExperimentConfig):
        self.config = config

    def evaluate(self) -> ModelEvaluation:
        raise NotImplementedError

    def run(self, output_dir: Path | None = None) -> ModelEvaluation:
        evaluation = self.evaluate()
        write_artifacts(self.config, evaluation, output_dir or model_directory(self.config, self.key))
        return evaluation

    def _evaluation(self, split: DatasetSplit, predictions: Any, resources: ResourceReport,
                    **details: Any) -> ModelEvaluation:
        return ModelEvaluation(
            key=self.key, label=self.label,
            y_true=as_labels(split.y_test), predictions=as_labels(predictions),
            train_majority_label=str(split.y_train.mode().iloc[0]),
            resources=resources, **details,
        )


def metrics_row(
    config: ExperimentConfig,
    evaluation: ModelEvaluation,
    *,
    scope: str = "evaluation",
    macro_f1: float | None = None,
    weighted_f1: float | None = None,
    flow_count: int | str = "",
    flows_used: int | str = "",
) -> dict[str, Any]:
    """One metrics.csv row; the scores default to the evaluation's test scores."""
    return {
        "dataset": config.dataset.name,
        "target": config.target.name,
        "model": evaluation.label,
        "seed": config.seed,
        "scope": scope,
        "flow_count": flow_count,
        "flows_used": flows_used,
        "test_samples": len(evaluation.y_true),
        "macro_f1": evaluation.macro_f1 if macro_f1 is None else macro_f1,
        "weighted_f1": evaluation.weighted_f1 if weighted_f1 is None else weighted_f1,
        "max_depth": evaluation.max_depth,
        "num_features": evaluation.num_features,
        **{name: "" if value is None else value for name, value in asdict(evaluation.resources).items()},
    }


def write_metrics(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    pd.DataFrame(rows, columns=METRICS_COLUMNS).to_csv(temporary, index=False, encoding="utf-8")
    temporary.replace(path)


def save_class_metrics(path: Path, y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> None:
    """Save per-label quality and support, including predicted-only labels."""
    truth = np.asarray(y_true)
    pred = np.asarray(y_pred)
    labels = np.unique(np.concatenate([truth, pred]))
    precision, recall, scores, support = precision_recall_fscore_support(
        truth, pred, labels=labels, zero_division=0,
    )
    frame = pd.DataFrame({
        "label": labels.astype(str),
        "test_support": support.astype(int),
        "predicted_count": [(pred == label).sum() for label in labels],
        "precision": precision,
        "recall": recall,
        "f1": scores,
        "included_in_macro": support > 0,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def write_evaluation(
    config: ExperimentConfig, evaluation: ModelEvaluation, output_dir: Path,
    scaling_rows: list[dict[str, Any]] | None = None,
) -> Path:
    """Write metrics.csv (evaluation row, then any flow-scaling rows) and class_metrics.csv."""
    output_dir = Path(output_dir)
    save_class_metrics(output_dir / "class_metrics.csv", evaluation.y_true, evaluation.predictions)
    write_metrics(output_dir / "metrics.csv", [metrics_row(config, evaluation), *(scaling_rows or [])])
    return output_dir / "metrics.csv"


def write_artifacts(config: ExperimentConfig, evaluation: ModelEvaluation, output_dir: Path) -> None:
    """Write everything a model run saves."""
    output_dir = Path(output_dir)
    write_evaluation(config, evaluation, output_dir)
    for name, predictions in evaluation.class_reports.items():
        save_class_metrics(output_dir / name, evaluation.y_true, predictions)
    if evaluation.model_payload is not None:
        with open(output_dir / "model.pkl", "wb") as handle:
            pickle.dump(evaluation.model_payload, handle)
    for name, document in evaluation.documents.items():
        write_json(output_dir / name, document() if callable(document) else document)
