"""Offline IIsy decision-tree mapping: feature codes and classification rules.

This represents the paper's decision-tree mapping, not its switch parser or
control-plane installer. Feature thresholds retain scikit-learn float semantics.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class IISyRule:
    leaf: int
    codes: tuple[int, ...]
    masks: tuple[int, ...]
    label: object


@dataclass(frozen=True)
class IISyLeafRange:
    leaf: int
    lower: tuple[int, ...]
    upper: tuple[int, ...]
    label: object


def _prefix_cover(first: int, last: int, width: int) -> list[tuple[int, int]]:
    """Return disjoint ternary prefixes covering inclusive unsigned codes."""
    if not 0 <= first <= last < 1 << width:
        raise ValueError("invalid code range")
    result = []
    current = first
    while current <= last:
        block = (1 << width) if current == 0 else current & -current
        while block > last - current + 1:
            block //= 2
        mask = ((1 << width) - 1) ^ (block - 1)
        result.append((current & mask, mask))
        current += block
    return result


@dataclass
class IISyProgram:
    features: tuple[str, ...]
    thresholds: tuple[tuple[float, ...], ...]
    code_widths: tuple[int, ...]
    leaf_ranges: list[IISyLeafRange]
    classification_rules: list[IISyRule]

    @classmethod
    def compile(cls, model: DecisionTreeClassifier, features: list[str]) -> "IISyProgram":
        tree = model.tree_
        if tree.n_features != len(features):
            raise ValueError("feature count does not match the trained tree")
        thresholds = tuple(
            tuple(sorted({float(tree.threshold[node]) for node in range(tree.node_count)
                          if tree.feature[node] == feature_index}))
            for feature_index in range(len(features))
        )
        positions = [{value: index for index, value in enumerate(values)} for values in thresholds]
        widths = tuple(max(1, math.ceil(math.log2(len(values) + 1))) for values in thresholds)
        leaves: list[IISyLeafRange] = []
        rules: list[IISyRule] = []
        initial = tuple((0, len(values)) for values in thresholds)
        stack = [(0, initial)]
        while stack:
            node, bounds = stack.pop()
            left = int(tree.children_left[node])
            right = int(tree.children_right[node])
            if left == right:
                label = model.classes_[tree.value[node][0].argmax()]
                lower = tuple(bound[0] for bound in bounds)
                upper = tuple(bound[1] for bound in bounds)
                leaves.append(IISyLeafRange(node, lower, upper, label))
                covers = [
                    [(0, 0)] if lo == 0 and hi == len(thresholds[index])
                    else _prefix_cover(lo, hi, width)
                    for index, ((lo, hi), width) in enumerate(zip(bounds, widths))
                ]
                for combination in itertools.product(*covers):
                    rules.append(IISyRule(
                        node,
                        tuple(code for code, _ in combination),
                        tuple(mask for _, mask in combination),
                        label,
                    ))
                continue
            feature_index = int(tree.feature[node])
            split_code = positions[feature_index][float(tree.threshold[node])]
            low, high = bounds[feature_index]
            if low <= split_code:
                branch = list(bounds)
                branch[feature_index] = (low, min(high, split_code))
                stack.append((left, tuple(branch)))
            if split_code < high:
                branch = list(bounds)
                branch[feature_index] = (max(low, split_code + 1), high)
                stack.append((right, tuple(branch)))
        return cls(tuple(features), thresholds, widths, leaves, rules)

    @property
    def feature_table_entries(self) -> int:
        return sum(len(values) + 1 for values in self.thresholds)

    def encode(self, X: pd.DataFrame) -> np.ndarray:
        values = X[list(self.features)].to_numpy(dtype=np.float32, copy=False)
        codes = np.empty(values.shape, dtype=np.int32)
        for feature_index, thresholds in enumerate(self.thresholds):
            codes[:, feature_index] = np.searchsorted(thresholds, values[:, feature_index], side="left")
        return codes

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        codes = self.encode(X)
        predictions = np.empty(len(codes), dtype=object)
        matched = np.zeros(len(codes), dtype=bool)
        for leaf in self.leaf_ranges:
            selection = np.ones(len(codes), dtype=bool)
            for index, (low, high) in enumerate(zip(leaf.lower, leaf.upper)):
                if low != 0 or high != len(self.thresholds[index]):
                    selection &= (codes[:, index] >= low) & (codes[:, index] <= high)
            if np.any(selection & matched):
                raise AssertionError("IIsy classification ranges overlap")
            predictions[selection] = leaf.label
            matched |= selection
        if not np.all(matched):
            raise AssertionError("IIsy classification ranges do not cover all samples")
        return predictions

    def mapping_summary(self) -> dict[str, object]:
        return {
            "features": [
                {"name": feature, "thresholds": list(thresholds),
                 "code_width_bits": width, "logical_ranges": len(thresholds) + 1}
                for feature, thresholds, width in zip(self.features, self.thresholds, self.code_widths)
            ],
            "feature_tables": len(self.features),
            "feature_table_logical_entries": self.feature_table_entries,
            "classification_table_rules": len(self.classification_rules),
            "classification_rules": [
                {"leaf": rule.leaf, "codes": rule.codes, "masks": rule.masks,
                 "label": str(rule.label)}
                for rule in self.classification_rules
            ],
            "status": "offline ternary-code mapping; no IIsy P4 or feature extractor",
        }
