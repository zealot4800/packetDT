"""Offline NetBeacon range-mark mapping for a single decision tree.

The model table has one ternary rule per leaf. Hardware range coding and P4
table installation are outside this software reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class RangeMarkRule:
    leaf: int
    lower: tuple[int, ...]
    upper: tuple[int, ...]
    values: tuple[int, ...]
    masks: tuple[int, ...]
    label: object
    confidence: float


def _ternary_mark(lower: int, upper: int, thresholds: int) -> tuple[int, int]:
    """Encode a contiguous basis-bin range as one unary ternary mark."""
    if not 0 <= lower <= upper <= thresholds:
        raise ValueError("invalid NetBeacon basis-bin range")
    value = (1 << (thresholds - upper)) - 1
    zero_mask = ((1 << lower) - 1) << (thresholds - lower)
    one_mask = value
    return value, zero_mask | one_mask


@dataclass
class NetBeaconTreeProgram:
    phase: int | str
    features: tuple[str, ...]
    thresholds: tuple[tuple[float, ...], ...]
    rules: list[RangeMarkRule]

    @classmethod
    def compile(
        cls, model: DecisionTreeClassifier, features: list[str], phase: int | str,
    ) -> "NetBeaconTreeProgram":
        tree = model.tree_
        if tree.n_features != len(features):
            raise ValueError("feature count does not match NetBeacon tree")
        thresholds = tuple(
            tuple(sorted({float(tree.threshold[node]) for node in range(tree.node_count)
                          if tree.feature[node] == index}))
            for index in range(len(features))
        )
        threshold_positions = [{value: index for index, value in enumerate(values)} for values in thresholds]
        rules: list[RangeMarkRule] = []
        initial = tuple((0, len(values)) for values in thresholds)
        stack = [(0, initial)]
        while stack:
            node, bounds = stack.pop()
            left = int(tree.children_left[node])
            right = int(tree.children_right[node])
            if left == right:
                votes = tree.value[node][0]
                label = model.classes_[int(votes.argmax())]
                marks = [_ternary_mark(lo, hi, len(thresholds[index]))
                         for index, (lo, hi) in enumerate(bounds)]
                rules.append(RangeMarkRule(
                    leaf=node,
                    lower=tuple(lo for lo, _ in bounds),
                    upper=tuple(hi for _, hi in bounds),
                    values=tuple(value for value, _ in marks),
                    masks=tuple(mask for _, mask in marks),
                    label=label,
                    confidence=float(votes.max() / votes.sum()),
                ))
                continue
            index = int(tree.feature[node])
            split_bin = threshold_positions[index][float(tree.threshold[node])]
            low, high = bounds[index]
            if low <= split_bin:
                branch = list(bounds)
                branch[index] = (low, min(high, split_bin))
                stack.append((left, tuple(branch)))
            if split_bin < high:
                branch = list(bounds)
                branch[index] = (max(low, split_bin + 1), high)
                stack.append((right, tuple(branch)))
        return cls(phase, tuple(features), thresholds, rules)

    @property
    def feature_table_entries(self) -> int:
        # The last basis range has a default all-zero mark in the paper.
        return sum(len(values) for values in self.thresholds)

    @property
    def mark_width_bits(self) -> int:
        return sum(len(values) for values in self.thresholds)

    def encode_bins(self, X: pd.DataFrame) -> np.ndarray:
        values = X[list(self.features)].to_numpy(dtype=np.float32, copy=False)
        codes = np.empty(values.shape, dtype=np.int32)
        for index, thresholds in enumerate(self.thresholds):
            codes[:, index] = np.searchsorted(thresholds, values[:, index], side="left")
        return codes

    def predict_with_confidence(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        bins = self.encode_bins(X)
        labels = np.empty(len(bins), dtype=object)
        confidences = np.zeros(len(bins), dtype=float)
        matched = np.zeros(len(bins), dtype=bool)
        for rule in self.rules:
            selected = np.ones(len(bins), dtype=bool)
            for index, (low, high) in enumerate(zip(rule.lower, rule.upper)):
                if low != 0 or high != len(self.thresholds[index]):
                    selected &= (bins[:, index] >= low) & (bins[:, index] <= high)
            if np.any(selected & matched):
                raise AssertionError("NetBeacon model rules overlap")
            labels[selected] = rule.label
            confidences[selected] = rule.confidence
            matched |= selected
        if not np.all(matched):
            raise AssertionError("NetBeacon model rules do not cover all samples")
        return labels, confidences

    def mapping_summary(self) -> dict[str, object]:
        return {
            "phase": self.phase,
            "features": [
                {"name": name, "thresholds": list(thresholds),
                 "range_mark_bits": len(thresholds),
                 "logical_feature_entries": len(thresholds)}
                for name, thresholds in zip(self.features, self.thresholds)
            ],
            "model_table_entries": len(self.rules),
            "mark_key_width_bits": self.mark_width_bits,
            "rules": [
                {"leaf": rule.leaf, "values_hex": [hex(value) for value in rule.values],
                 "masks_hex": [hex(mask) for mask in rule.masks],
                 "label": str(rule.label), "confidence": rule.confidence}
                for rule in self.rules
            ],
        }
