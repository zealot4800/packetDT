"""Target-independent classification regions for compact PacketDT state."""

from __future__ import annotations

import math
from typing import Any, Iterable


def compile_regions(
    tree: dict[str, Any], feature_specs: dict[str, Any], feature_order: Iterable[str]
) -> list[dict[str, Any]]:
    """Turn root-to-leaf paths into disjoint integer-state rectangles.

    An unused feature has the singleton domain zero. Backends may add such
    features to their fixed-width match keys without changing the classifier.
    """
    features = tuple(feature_order)
    nodes = {node["node_id"]: node for node in tree["nodes"]}
    bounds = {
        feature: (0, int(feature_specs[feature]["state_count"]) - 1)
        if feature in feature_specs else (0, 0)
        for feature in features
    }
    regions: list[dict[str, Any]] = []

    def visit(node_id: int, current: dict[str, tuple[int, int]]) -> None:
        node = nodes[node_id]
        if node["is_leaf"]:
            regions.append({
                "leaf_id": node_id,
                "prediction": str(node["prediction"]),
                "bounds": {feature: list(current[feature]) for feature in features},
            })
            return
        feature = node["feature"]
        if feature not in bounds or feature not in feature_specs:
            raise ValueError(f"tree uses an uncompiled feature: {feature!r}")
        spec = feature_specs[feature]
        threshold = float(node["threshold"])
        if spec["representation"] == "threshold_region":
            try:
                split = list(spec["thresholds"]).index(threshold)
            except ValueError as exc:
                raise ValueError(f"uncompiled threshold for {feature!r}: {threshold}") from exc
        elif spec["representation"] == "capped_integer":
            split = math.floor(threshold)
        else:
            raise ValueError(f"unsupported state representation for {feature!r}")
        low, high = current[feature]
        if low <= min(high, split):
            left = dict(current)
            left[feature] = (low, min(high, split))
            visit(node["left_child"], left)
        if max(low, split + 1) <= high:
            right = dict(current)
            right[feature] = (max(low, split + 1), high)
            visit(node["right_child"], right)

    visit(0, bounds)
    return regions


def validate_region_partition(
    regions: list[dict[str, Any]], feature_specs: dict[str, Any], feature_order: Iterable[str]
) -> None:
    """Check coverage and disjointness over the compact integer domains."""
    features = tuple(feature_order)
    domains = {
        feature: int(feature_specs[feature]["state_count"]) if feature in feature_specs else 1
        for feature in features
    }
    total = 0
    for region in regions:
        if set(region["bounds"]) != set(features):
            raise ValueError("classification region has an invalid feature set")
        volume = 1
        for feature in features:
            low, high = region["bounds"][feature]
            if not (0 <= low <= high < domains[feature]):
                raise ValueError(f"classification region has invalid {feature!r} bounds")
            volume *= high - low + 1
        total += volume
    if total != math.prod(domains.values()):
        raise ValueError("classification regions do not cover compact state")
    for index, left in enumerate(regions):
        for right in regions[index + 1:]:
            if all(
                left["bounds"][feature][0] <= right["bounds"][feature][1]
                and right["bounds"][feature][0] <= left["bounds"][feature][1]
                for feature in features
            ):
                raise ValueError("classification regions overlap")
