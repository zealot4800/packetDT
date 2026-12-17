"""Offline NetBeacon range-mark mapping for a single decision tree.

The model table has one ternary rule per leaf. Hardware range coding and P4
table installation are outside this software reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from .tree import encode_bins, feature_thresholds, leaf_bin_ranges, rows_by_bin_range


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
        thresholds = feature_thresholds(model, len(features))
        rules: list[RangeMarkRule] = []
        for leaf, bounds in leaf_bin_ranges(model, thresholds):
            votes = model.tree_.value[leaf][0]
            marks = [_ternary_mark(low, high, len(thresholds[index]))
                     for index, (low, high) in enumerate(bounds)]
            rules.append(RangeMarkRule(
                leaf=leaf,
                lower=tuple(low for low, _ in bounds),
                upper=tuple(high for _, high in bounds),
                values=tuple(value for value, _ in marks),
                masks=tuple(mask for _, mask in marks),
                label=model.classes_[int(votes.argmax())],
                confidence=float(votes.max() / votes.sum()),
            ))
        return cls(phase, tuple(features), thresholds, rules)

    @property
    def mark_width_bits(self) -> int:
        """Range-mark key width; also the feature-table entry count, because the
        last basis range of each feature has a default all-zero mark."""
        return sum(len(values) for values in self.thresholds)

    def predict_with_confidence(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        bins = encode_bins(X, self.features, self.thresholds)
        labels = np.empty(len(bins), dtype=object)
        confidences = np.zeros(len(bins), dtype=float)
        ranges = [(rule.lower, rule.upper) for rule in self.rules]
        for rule, rows in zip(self.rules, rows_by_bin_range(
                bins, self.thresholds, ranges, "NetBeacon model rules")):
            labels[rows] = rule.label
            confidences[rows] = rule.confidence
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
