"""Software reference for LEO's flattened subtrees and two model banks.

This module checks routing semantics. It does not configure a P4 switch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class LeoSubtree:
    checks: tuple[tuple[int, float] | None, ...]
    destinations: tuple[int, ...]


@dataclass
class LeoProgram:
    features: tuple[str, ...]
    layers: list[dict[int, LeoSubtree]]
    leaf_labels: dict[int, object]
    subtree_nodes: int

    @classmethod
    def compile(
        cls, model: DecisionTreeClassifier, features: list[str], subtree_nodes: int,
    ) -> "LeoProgram":
        if subtree_nodes not in (1, 3):
            raise ValueError("LEO subtree_nodes must be 1 or 3")
        if model.n_features_in_ != len(features):
            raise ValueError("LEO feature count does not match the trained model")
        if hasattr(model, "feature_names_in_") and tuple(model.feature_names_in_) != tuple(features):
            raise ValueError("LEO feature order does not match the trained model")
        tree = model.tree_
        left = tree.children_left
        right = tree.children_right

        def check(node: int) -> tuple[int, float] | None:
            return None if left[node] == right[node] else (int(tree.feature[node]), float(tree.threshold[node]))

        def destination(node: int, direction: int) -> int:
            return int(right[node] if direction else left[node]) if check(node) is not None else node

        layers: list[dict[int, LeoSubtree]] = []
        frontier = {0} if check(0) is not None else set()
        while frontier:
            layer: dict[int, LeoSubtree] = {}
            following: set[int] = set()
            for root in sorted(frontier):
                first_left = destination(root, 0)
                first_right = destination(root, 1)
                if subtree_nodes == 1:
                    routes = (first_left, first_right)
                    checks = (check(root),)
                else:
                    routes = (
                        destination(first_left, 0), destination(first_left, 1),
                        destination(first_right, 0), destination(first_right, 1),
                    )
                    checks = (check(root), check(first_left), check(first_right))
                layer[root] = LeoSubtree(checks, routes)
                following.update(node for node in routes if check(node) is not None)
            layers.append(layer)
            frontier = following
        leaf_labels = {
            node: model.classes_[tree.value[node][0].argmax()]
            for node in range(tree.node_count)
            if check(node) is None
        }
        return cls(tuple(features), layers, leaf_labels, subtree_nodes)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        rows = X[list(self.features)].to_numpy(dtype=np.float32, copy=False)
        predictions = []
        for row in rows:
            node = 0
            for layer in self.layers:
                if node in self.leaf_labels:
                    break
                subtree = layer[node]
                bits = [
                    # sklearn compares float32 inputs against float64 thresholds.
                    0 if item is None else int(float(row[item[0]]) > item[1])
                    for item in subtree.checks
                ]
                if self.subtree_nodes == 1:
                    route = bits[0]
                else:
                    route = 2 * bits[0] + bits[1 + bits[0]]
                node = subtree.destinations[route]
            predictions.append(self.leaf_labels[node])
        return np.asarray(predictions)


class LeoRuntime:
    """Stage a complete software program, then flip the active bank."""

    def __init__(self, max_depth: int, max_leaves: int, features: list[str], subtree_nodes: int):
        self.max_depth = max_depth
        self.max_leaves = max_leaves
        self.features = tuple(features)
        self.subtree_nodes = subtree_nodes
        self.banks: list[LeoProgram | None] = [None, None]
        self.active_bank = 0
        self.staged_bank: int | None = None

    def stage(self, model: DecisionTreeClassifier, features: list[str]) -> None:
        if tuple(features) != self.features:
            raise ValueError("LEO update must use the configured feature set")
        if model.get_depth() > self.max_depth or model.tree_.n_leaves > self.max_leaves:
            raise ValueError("LEO update exceeds its (D, L, F) class")
        program = LeoProgram.compile(model, features, self.subtree_nodes)
        self.banks[1 - self.active_bank] = program
        self.staged_bank = 1 - self.active_bank

    def activate(self) -> None:
        if getattr(self, "staged_bank", None) is None:
            raise ValueError("no staged LEO model in the inactive bank")
        self.active_bank = self.staged_bank
        self.staged_bank = None

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        program = self.banks[self.active_bank]
        if program is None:
            raise ValueError("no active LEO model")
        return program.predict(X)
