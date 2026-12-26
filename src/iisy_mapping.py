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

from .tree import encode_bins, feature_thresholds, leaf_bin_ranges, rows_by_bin_range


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


# A leaf needs one ternary rule per combination of its features' prefix
# covers, so the classification table can grow to tens of millions of rules
# (CIC-IoT-2023: 82.9M). Past this many the rules are counted, not stored.
MAX_STORED_RULES = 1_000_000


@dataclass
class IISyProgram:
    features: tuple[str, ...]
    thresholds: tuple[tuple[float, ...], ...]
    code_widths: tuple[int, ...]
    leaf_ranges: list[IISyLeafRange]
    # Empty when classification_rule_count exceeds MAX_STORED_RULES.
    classification_rules: list[IISyRule]
    classification_rule_count: int

    @classmethod
    def compile(cls, model: DecisionTreeClassifier, features: list[str]) -> "IISyProgram":
        thresholds = feature_thresholds(model, len(features))
        widths = tuple(max(1, math.ceil(math.log2(len(values) + 1))) for values in thresholds)
        leaves: list[IISyLeafRange] = []
        leaf_covers: list[list[list[tuple[int, int]]]] = []
        for leaf, bounds in leaf_bin_ranges(model, thresholds):
            label = model.classes_[model.tree_.value[leaf][0].argmax()]
            leaves.append(IISyLeafRange(
                leaf, tuple(low for low, _ in bounds), tuple(high for _, high in bounds), label))
            leaf_covers.append([
                [(0, 0)] if low == 0 and high == len(thresholds[index])
                else _prefix_cover(low, high, width)
                for index, ((low, high), width) in enumerate(zip(bounds, widths))
            ])
        count = sum(math.prod(len(cover) for cover in covers) for covers in leaf_covers)
        rules: list[IISyRule] = []
        if count <= MAX_STORED_RULES:
            for leaf_range, covers in zip(leaves, leaf_covers):
                for combination in itertools.product(*covers):
                    rules.append(IISyRule(
                        leaf_range.leaf,
                        tuple(code for code, _ in combination),
                        tuple(mask for _, mask in combination),
                        leaf_range.label,
                    ))
        return cls(tuple(features), thresholds, widths, leaves, rules, count)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        bins = encode_bins(X, self.features, self.thresholds)
        predictions = np.empty(len(bins), dtype=object)
        ranges = [(leaf.lower, leaf.upper) for leaf in self.leaf_ranges]
        for leaf, rows in zip(self.leaf_ranges, rows_by_bin_range(
                bins, self.thresholds, ranges, "IIsy classification ranges")):
            predictions[rows] = leaf.label
        return predictions

    def mapping_summary(self) -> dict[str, object]:
        summary = {
            "features": [
                {"name": feature, "thresholds": list(thresholds),
                 "code_width_bits": width, "logical_ranges": len(thresholds) + 1}
                for feature, thresholds, width in zip(self.features, self.thresholds, self.code_widths)
            ],
            "feature_tables": len(self.features),
            "feature_table_logical_entries": sum(len(values) + 1 for values in self.thresholds),
            "classification_table_rules": self.classification_rule_count,
            "classification_rules": [
                {"leaf": rule.leaf, "codes": rule.codes, "masks": rule.masks,
                 "label": str(rule.label)}
                for rule in self.classification_rules
            ],
            "status": "offline ternary-code mapping; no IIsy P4 or feature extractor",
        }
        if len(self.classification_rules) != self.classification_rule_count:
            summary["classification_rules_omitted"] = (
                f"{self.classification_rule_count} rules exceed the {MAX_STORED_RULES} that are "
                "stored; the count is exact")
        return summary
