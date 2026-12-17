"""Decision-tree training, inspection and scoring shared by all architectures."""
from __future__ import annotations

from typing import Any, Iterator

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier


def create_decision_tree(max_depth: int, seed: int) -> DecisionTreeClassifier:
    max_leaf_nodes = int(2**max_depth) if max_depth <= 13 else 1024
    return DecisionTreeClassifier(
        random_state=seed,
        max_depth=max_depth,
        max_leaf_nodes=max_leaf_nodes,
        criterion="entropy",
        class_weight="balanced",
    )


def fit_tree(X_train: pd.DataFrame, y_train: pd.Series, max_depth: int, seed: int, sample_weight=None) -> DecisionTreeClassifier:
    if X_train.empty:
        raise ValueError("cannot train decision tree with an empty feature matrix")
    model = create_decision_tree(max_depth, seed)
    model.fit(X_train, y_train, sample_weight=sample_weight)
    return model


def select_top_k_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_features: int,
    seed: int,
    candidate_features: list[str] | None = None,
    sample_weight: pd.Series | None = None,
) -> list[str]:
    candidates = candidate_features or list(X_train.columns)
    if not candidates:
        raise ValueError("no candidate features available")
    selector = fit_tree(
        X_train[candidates], y_train, min(5, max(1, len(candidates))), seed,
        sample_weight=sample_weight,
    )
    ranked = pd.DataFrame(
        {"feature": candidates, "importance": selector.feature_importances_}
    ).sort_values(["importance", "feature"], ascending=[False, True])
    return ranked.head(max_features)["feature"].tolist()


def calculate_macro_f1(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    """Average over labels present in truth; unsupported labels are not scored."""
    labels = np.unique(np.asarray(y_true))
    if not len(labels):
        return 0.0
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def calculate_weighted_f1(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    if not len(y_true):
        return 0.0
    return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))


def extract_tree_nodes(model: Any, feature_names: list[str]) -> list[dict[str, Any]]:
    tree = model.tree_
    nodes = []
    for node_id in range(tree.node_count):
        feature_index = int(tree.feature[node_id])
        is_leaf = tree.children_left[node_id] == tree.children_right[node_id]
        nodes.append(
            {
                "node_id": node_id,
                "feature": None if is_leaf else feature_names[feature_index],
                "threshold": None if is_leaf else float(tree.threshold[node_id]),
                "left_child": int(tree.children_left[node_id]),
                "right_child": int(tree.children_right[node_id]),
                "prediction": str(model.classes_[tree.value[node_id][0].argmax()]),
                "is_leaf": bool(is_leaf),
            }
        )
    return nodes


def serialize_tree(model: Any, feature_names: list[str]) -> dict[str, Any]:
    return {
        "comparison_semantics": "left: value <= threshold, right: value > threshold",
        "features": feature_names,
        "classes": [str(label) for label in model.classes_],
        "nodes": extract_tree_nodes(model, feature_names),
    }


def extract_thresholds_by_feature(model: Any, feature_names: list[str]) -> dict[str, tuple[float, ...]]:
    """Sorted split thresholds of every feature the tree actually uses."""
    thresholds: dict[str, set[float]] = {}
    for feature_index, threshold in zip(model.tree_.feature, model.tree_.threshold):
        if feature_index >= 0:
            thresholds.setdefault(feature_names[int(feature_index)], set()).add(float(threshold))
    return {feature: tuple(sorted(values)) for feature, values in sorted(thresholds.items())}


# Threshold bins: feature i with sorted thresholds t_0 < ... < t_{n-1} is coded
# as the number of thresholds strictly below its value, so bin b <= k exactly
# when value <= t_k. IIsy and NetBeacon both map leaves to ranges of these bins.

def feature_thresholds(model: DecisionTreeClassifier, num_features: int) -> tuple[tuple[float, ...], ...]:
    """Sorted split thresholds per feature position; empty for unused features."""
    tree = model.tree_
    if tree.n_features != num_features:
        raise ValueError("feature count does not match the trained tree")
    return tuple(
        tuple(sorted({float(tree.threshold[node]) for node in range(tree.node_count)
                      if tree.feature[node] == index}))
        for index in range(num_features)
    )


def leaf_bin_ranges(
    model: DecisionTreeClassifier, thresholds: tuple[tuple[float, ...], ...],
) -> Iterator[tuple[int, tuple[tuple[int, int], ...]]]:
    """Yield each leaf with its inclusive (low, high) bin range per feature."""
    tree = model.tree_
    positions = [{value: index for index, value in enumerate(values)} for values in thresholds]
    stack = [(0, tuple((0, len(values)) for values in thresholds))]
    while stack:
        node, bounds = stack.pop()
        left = int(tree.children_left[node])
        right = int(tree.children_right[node])
        if left == right:
            yield node, bounds
            continue
        index = int(tree.feature[node])
        split = positions[index][float(tree.threshold[node])]
        low, high = bounds[index]
        if low <= split:
            stack.append((left, bounds[:index] + ((low, min(high, split)),) + bounds[index + 1:]))
        if split < high:
            stack.append((right, bounds[:index] + ((max(low, split + 1), high),) + bounds[index + 1:]))


def encode_bins(X: pd.DataFrame, features: tuple[str, ...],
                thresholds: tuple[tuple[float, ...], ...]) -> np.ndarray:
    # sklearn compares float32 inputs against float64 thresholds.
    values = X[list(features)].to_numpy(dtype=np.float32, copy=False)
    bins = np.empty(values.shape, dtype=np.int32)
    for index, feature_values in enumerate(thresholds):
        bins[:, index] = np.searchsorted(feature_values, values[:, index], side="left")
    return bins


def rows_by_bin_range(bins: np.ndarray, thresholds: tuple[tuple[float, ...], ...],
                      ranges: list[tuple[tuple[int, ...], tuple[int, ...]]], name: str) -> Iterator[np.ndarray]:
    """Yield the row mask of each (lower, upper) range; they must partition the rows."""
    matched = np.zeros(len(bins), dtype=bool)
    for lower, upper in ranges:
        selected = np.ones(len(bins), dtype=bool)
        for index, (low, high) in enumerate(zip(lower, upper)):
            if low != 0 or high != len(thresholds[index]):
                selected &= (bins[:, index] >= low) & (bins[:, index] <= high)
        if np.any(selected & matched):
            raise AssertionError(f"{name} overlap")
        matched |= selected
        yield selected
    if not np.all(matched):
        raise AssertionError(f"{name} do not cover all samples")
