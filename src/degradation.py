"""Opt-in capacity proxy: accuracy when more flows arrive than state can hold.

The test predictions are resampled to each requested flow count, flows are
admitted to per-flow state by two-choice hashing up to the estimated capacity,
and every flow left without state falls back to the training majority class.
This is a generic pressure proxy, not an architecture-specific runtime.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import ExperimentConfig
from .evaluation import ModelEvaluation, metrics_row
from .tree import calculate_macro_f1, calculate_weighted_f1


@dataclass(frozen=True)
class AllocationResult:
    admitted_mask: np.ndarray
    state_capacity: int
    admitted_flows: int
    unresolved_flows: int


def sample_indices(source_count: int, requested_count: int, seed: int) -> np.ndarray:
    """Draw `requested_count` test rows, repeating the whole set when it is smaller."""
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


def flow_scaling_rows(config: ExperimentConfig, evaluation: ModelEvaluation) -> list[dict[str, Any]]:
    """One flow_scaling metrics row per configured concurrent-flow count."""
    if evaluation.key == "llsy":
        # Prepared packet predictions do not exercise packet-rate limits,
        # queues, losses, or per-flow state. Resampling them cannot measure
        # concurrent-flow scalability.
        return []
    fallback_label = evaluation.train_majority_label
    labels = sorted(set(evaluation.y_true.tolist()) | set(evaluation.predictions.tolist()) | {fallback_label})
    label_ids = {label: index for index, label in enumerate(labels)}
    encoded_true = _encode_labels(evaluation.y_true, label_ids)
    encoded_predictions = _encode_labels(evaluation.predictions, label_ids)
    stateless = evaluation.resources.feature_state_bits == 0
    rows = []
    for flow_count in config.scaling.requested_flows:
        indices = sample_indices(
            len(encoded_true), flow_count, _stable_seed(config.seed, evaluation.key, flow_count))
        if stateless:
            allocation = AllocationResult(np.ones(flow_count, dtype=bool), flow_count, flow_count, 0)
        else:
            allocation = two_choice_allocation(
                flow_count,
                int(evaluation.resources.estimated_flow_capacity or 0),
                _stable_seed(config.seed, evaluation.key, flow_count, "allocation"),
            )
        y_true = encoded_true[indices]
        predictions = encoded_predictions[indices]
        predictions[~allocation.admitted_mask] = label_ids[fallback_label]
        rows.append(metrics_row(
            config, evaluation, scope="flow_scaling",
            macro_f1=calculate_macro_f1(y_true, predictions),
            weighted_f1=calculate_weighted_f1(y_true, predictions),
            flow_count=flow_count, flows_used=allocation.admitted_flows,
        ))
    return rows


def _build_flow_metrics_rows(
    config: ExperimentConfig, evaluations: list[ModelEvaluation],
) -> dict[str, list[dict[str, Any]]]:
    """Rows keyed by model; the form papers/plot_packetdt_comparison.py consumes."""
    return {evaluation.key: flow_scaling_rows(config, evaluation) for evaluation in evaluations}


def _encode_labels(values: np.ndarray, label_ids: dict[str, int]) -> np.ndarray:
    return np.fromiter((label_ids[str(value)] for value in values), dtype=np.int64, count=len(values))


def _stable_seed(seed: int, *parts: object) -> int:
    digest = hashlib.blake2b(digest_size=8)
    digest.update(str(seed).encode("utf-8"))
    for part in parts:
        digest.update(b"|")
        digest.update(str(part).encode("utf-8"))
    return int.from_bytes(digest.digest(), "big") % (2**32)
