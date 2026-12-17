"""LEO: a (depth, leaves, features) tree class executed as flattened subtrees."""
from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .config import LeoConfig
from .data import DatasetSplit, load_full_flow_dataset
from .evaluation import Architecture, ModelEvaluation
from .leo_runtime import LeoRuntime
from .resources import estimate_leo_resources, plan_leo_layout
from .tree import create_decision_tree, extract_thresholds_by_feature


def fit_leo_tree(split: DatasetSplit, settings: LeoConfig, seed: int) -> tuple[DecisionTreeClassifier, list[str]]:
    """Recursively eliminate the least important feature within a (D, L) class."""
    features = list(split.X_train.columns)
    if not features:
        raise ValueError("LEO requires at least one training feature")
    target_count = min(settings.max_features, len(features))
    while True:
        model = create_decision_tree(settings.max_depth, seed)
        model.set_params(max_leaf_nodes=settings.max_leaves)
        model.fit(
            split.X_train[features], split.y_train,
            sample_weight=split.train_sample_weights,
        )
        if len(features) == target_count:
            break
        # The LEO paper refits after each MDI-based elimination. Ties are
        # resolved by feature name for reproducible dataset-specific subsets.
        dropped = min(
            range(len(features)),
            key=lambda index: (model.feature_importances_[index], features[index]),
        )
        features.pop(dropped)
    if model.tree_.n_leaves > settings.max_leaves or model.get_depth() > settings.max_depth:
        raise AssertionError("trained tree exceeds its LEO class")
    return model, features


class LEO(Architecture):
    key = "leo"
    label = "LEO"

    def evaluate(self) -> ModelEvaluation:
        config, settings = self.config, self.config.leo
        split = load_full_flow_dataset(config.dataset)
        model, features = fit_leo_tree(split, settings, config.seed)
        runtime = LeoRuntime(settings.max_depth, settings.max_leaves, features, settings.subtree_nodes)
        runtime.stage(model, features)
        runtime.activate()
        predictions = runtime.predict(split.X_test[features])
        if not np.array_equal(predictions, model.predict(split.X_test[features])):
            raise AssertionError("LEO flattened execution disagrees with its trained tree")
        resources = estimate_leo_resources(
            config.target, len(features),
            settings.max_depth, settings.max_leaves, settings.subtree_nodes,
        )
        resources.tree_nodes = model.tree_.node_count
        resources.num_thresholds = sum(
            len(values) for values in extract_thresholds_by_feature(model, features).values())
        layout = {
            "model_class": {
                "max_depth": settings.max_depth,
                "max_leaves": settings.max_leaves,
                "features": features,
            },
            "trained_tree": {"depth": model.get_depth(), "leaves": model.tree_.n_leaves},
            "subtree_nodes": settings.subtree_nodes,
            "model_banks": 2,
            "table_mode": "TCAM",
            "comparison_semantics": "software follows scikit-learn <= / > splits; switch integer encoding is not implemented",
            "layers": plan_leo_layout(settings.max_depth, settings.max_leaves, settings.subtree_nodes),
            "implementation_status": "software banked interpreter and analytical resource estimate",
        }
        return self._evaluation(
            split, predictions, resources,
            max_depth=model.get_depth(), num_features=len(features),
            model_payload={"model": model, "features": features, "runtime": runtime},
            documents={"leo_layout.json": layout},
        )
