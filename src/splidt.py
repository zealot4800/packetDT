"""SpliDT public API backed by the official recursive trainer."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import load_partition_dataset
from .vendor.splidt import model, train


class SpliDT:
    def __init__(self, config):
        self.config = config

    @staticmethod
    def _frames(windows, training):
        frames = []
        for i, window in enumerate(windows, 1):
            frame = (window.X_train if training else window.X_test).copy()
            frame['Flow ID'] = (window.train_flow_ids if training else window.test_flow_ids).to_numpy()
            frame['Window'] = i
            frame['Label'] = (window.y_train if training else window.y_test).to_numpy()
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _predict(root, windows):
        testing = SpliDT._frames(windows, False)
        features = testing.drop(columns=['Flow ID', 'Window']).columns
        truth, predictions = model.WindowBasedDecisionTree(root).evaluate_test_set(
            testing.groupby('Flow ID'), features)
        return pd.Series(truth), np.asarray(predictions)

    def evaluate(self, windows=None, *, max_depth, features_per_partition, partition_sizes):
        # Direct training requires an explicit layout; CLI layouts come from HyperMapper.
        if (max_depth < 1 or features_per_partition < 1 or not partition_sizes
                or any(size < 1 for size in partition_sizes)
                or sum(partition_sizes) != max_depth):
            raise ValueError('Provide positive depth/features and partition sizes summing to max_depth')
        if windows is None:
            data = load_partition_dataset(self.config.dataset, len(partition_sizes))
            training, testing = data.train_df, data.test_df
        else:
            if len(windows) != len(partition_sizes):
                raise ValueError('Window count must match partition count')
            training, testing = self._frames(windows, True), self._frames(windows, False)
        root = train.train_partitions_recursively(training, max_depth,
            min(2 ** max_depth, 4096), len(partition_sizes),
            partition_sizes, feature_limit=features_per_partition)
        if root is None:
            raise ValueError('SpliDT did not train a root subtree')
        features = training.drop(columns=['Flow ID', 'Window']).columns
        truth, predictions = model.WindowBasedDecisionTree(root).evaluate_test_set(
            testing.groupby('Flow ID'), features)
        return root, pd.Series(truth), np.asarray(predictions)
