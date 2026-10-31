from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .config import ExperimentConfig, LeoConfig
from .data import DatasetSplit, load_full_flow_dataset
from .leo_runtime import LeoRuntime
from .resources import ResourceReport, TargetProfile, estimate_leo_resources, plan_leo_layout
from .tree import ModelResult, calculate_macro_f1, calculate_weighted_f1, create_decision_tree, extract_thresholds_by_feature, save_class_metrics, save_model_artifacts, write_json


def fit_leo_tree(split: DatasetSplit, settings: LeoConfig, seed: int):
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


@dataclass
class LeoEvaluation:
    split: DatasetSplit
    model: DecisionTreeClassifier
    features: list[str]
    runtime: LeoRuntime
    predictions: np.ndarray
    resources: ResourceReport


class LEO:
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def evaluate(self) -> LeoEvaluation:
        split = load_full_flow_dataset(self.config.dataset)
        model, selected = fit_leo_tree(split, self.config.leo, self.config.seed)
        runtime = LeoRuntime(
            self.config.leo.max_depth, self.config.leo.max_leaves,
            selected, self.config.leo.subtree_nodes,
        )
        runtime.stage(model, selected)
        runtime.activate()
        predictions = runtime.predict(split.X_test[selected])
        if not np.array_equal(predictions, model.predict(split.X_test[selected])):
            raise AssertionError("LEO flattened execution disagrees with its trained tree")
        resources = estimate_leo_resources(
            TargetProfile.from_config(self.config.target), len(selected),
            self.config.leo.max_depth, self.config.leo.max_leaves,
            self.config.leo.subtree_nodes,
        )
        resources.tree_nodes = model.tree_.node_count
        resources.num_thresholds = sum(len(values) for values in extract_thresholds_by_feature(model, selected).values())
        return LeoEvaluation(split, model, selected, runtime, predictions, resources)

    def run(self, output_dir: Path) -> ModelResult:
        evaluated = self.evaluate()
        split, model, selected = evaluated.split, evaluated.model, evaluated.features
        runtime, resources = evaluated.runtime, evaluated.resources
        macro_f1 = calculate_macro_f1(split.y_test, evaluated.predictions)
        weighted_f1 = calculate_weighted_f1(split.y_test, evaluated.predictions)
        result = ModelResult.from_resources(
            model="LEO",
            dataset=self.config.dataset.name,
            target=self.config.target.name,
            seed=self.config.seed,
            macro_f1=macro_f1,
            weighted_f1=weighted_f1,
            max_depth=model.get_depth(),
            num_features=len(selected),
            test_samples=len(split.y_test),
            resources=resources,
        )
        save_model_artifacts(output_dir, result, {"model": model, "features": selected, "runtime": runtime}, config=self.config)
        save_class_metrics(output_dir / "class_metrics.csv", split.y_test, evaluated.predictions)
        write_json(output_dir / "leo_layout.json", {
            "model_class": {
                "max_depth": self.config.leo.max_depth,
                "max_leaves": self.config.leo.max_leaves,
                "features": selected,
            },
            "trained_tree": {"depth": model.get_depth(), "leaves": model.tree_.n_leaves},
            "subtree_nodes": self.config.leo.subtree_nodes,
            "model_banks": 2,
            "table_mode": "TCAM",
            "comparison_semantics": "software follows scikit-learn <= / > splits; switch integer encoding is not implemented",
            "layers": plan_leo_layout(
                self.config.leo.max_depth, self.config.leo.max_leaves,
                self.config.leo.subtree_nodes,
            ),
            "implementation_status": "software banked interpreter and analytical resource estimate",
        })
        return result


def run_leo(config: ExperimentConfig, output_dir: Path) -> ModelResult:
    return LEO(config).run(output_dir)
