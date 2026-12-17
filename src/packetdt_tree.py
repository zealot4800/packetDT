"""Mutable decision tree used by PacketDT optimization.

Saved PacketDT models pickle `_PacketTree`, so its module and name are stable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class _PacketTree:
    """Small mutable tree with the interface used by the shared tree helpers."""

    nodes: list[dict[str, Any]]
    classes_: np.ndarray

    @property
    def tree_(self) -> Any:
        return SimpleNamespace(
            node_count=len(self.nodes),
            feature=np.array([n['feature'] for n in self.nodes]),
            threshold=np.array([n['threshold'] for n in self.nodes]),
            children_left=np.array([n['left'] for n in self.nodes]),
            children_right=np.array([n['right'] for n in self.nodes]),
            value=np.array([[n['counts']] for n in self.nodes]),
        )

    def apply(self, X: pd.DataFrame) -> np.ndarray:
        """Leaf index of every row, with sklearn's float32 input semantics."""
        values = X.to_numpy(dtype=np.float32).astype(float)
        leaves = np.zeros(len(X), dtype=np.int64)
        pending = [(0, np.arange(len(X)))]
        while pending:
            node_id, rows = pending.pop()
            node = self.nodes[node_id]
            if node['feature'] < 0:
                leaves[rows] = node_id
            elif len(rows):
                left = values[rows, node['feature']] <= node['threshold']
                pending.append((node['right'], rows[~left]))
                pending.append((node['left'], rows[left]))
        return leaves

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        labels = np.empty(len(self.nodes), dtype=self.classes_.dtype)
        for node_id, node in enumerate(self.nodes):
            labels[node_id] = self.classes_[np.argmax(node['counts'])]
        return labels[self.apply(X)]

    def get_depth(self) -> int:
        def depth(i: int) -> int:
            n = self.nodes[i]
            return 0 if n['feature'] < 0 else 1 + max(depth(n['left']), depth(n['right']))
        return depth(0)

    def compact(self) -> None:
        old, self.nodes = self.nodes, []
        def visit(i: int, bounds: dict[int, tuple[float, float]]) -> int:
            n = dict(old[i])
            feature = n['feature']
            if feature >= 0:
                low, high = bounds.get(feature, (-math.inf, math.inf))
                if n['threshold'] <= low:
                    return visit(n['right'], bounds)
                if n['threshold'] >= high:
                    return visit(n['left'], bounds)
            new = len(self.nodes)
            self.nodes.append(n)
            if feature >= 0:
                n['left'] = visit(n['left'], {**bounds, feature: (low, n['threshold'])})
                n['right'] = visit(n['right'], {**bounds, feature: (n['threshold'], high)})
            return new
        visit(0, {})


def _copy_reference(reference: Any) -> _PacketTree:
    tree = reference.tree_
    return _PacketTree([
        dict(feature=int(tree.feature[i]), threshold=float(tree.threshold[i]),
             left=int(tree.children_left[i]), right=int(tree.children_right[i]),
             counts=tree.value[i][0].copy())
        for i in range(tree.node_count)
    ], reference.classes_.copy())

