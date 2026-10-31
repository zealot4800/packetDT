from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .config import ExperimentConfig
from .data import DatasetSplit, load_packet_dataset
from .iisy_mapping import IISyProgram
from .resources import ResourceReport, TargetProfile, estimate_llsy_resources
from .tree import ModelResult, calculate_macro_f1, calculate_weighted_f1, fit_tree, save_class_metrics, save_model_artifacts, write_json


@dataclass
class IISyEvaluation:
    split: DatasetSplit
    model: DecisionTreeClassifier
    features: list[str]
    program: IISyProgram
    predictions: np.ndarray
    resources: ResourceReport


class IISy:
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def evaluate(self) -> IISyEvaluation:
        split = load_packet_dataset(self.config.dataset, self.config.llsy.packet_index)
        # IIsy maps a supplied model; its paper does not prescribe a top-k selector.
        selected = list(split.X_train.columns)
        model = fit_tree(split.X_train[selected], split.y_train,
                         self.config.llsy.max_depth, self.config.seed)
        program = IISyProgram.compile(model, selected)
        predictions = program.predict(split.X_test[selected])
        if not np.array_equal(predictions, model.predict(split.X_test[selected])):
            raise AssertionError("IIsy table mapping disagrees with the trained tree")
        resources = estimate_llsy_resources(
            TargetProfile.from_config(self.config.target),
            tuple(len(thresholds) + 1 for thresholds in program.thresholds),
            program.code_widths,
            len(program.classification_rules),
        )
        resources.tree_nodes = model.tree_.node_count
        resources.num_thresholds = sum(len(thresholds) for thresholds in program.thresholds)
        return IISyEvaluation(split, model, selected, program, predictions, resources)

    def run(self, output_dir: Path) -> ModelResult:
        evaluated = self.evaluate()
        split = evaluated.split
        model = evaluated.model
        selected = evaluated.features
        predictions = evaluated.predictions
        macro_f1 = calculate_macro_f1(split.y_test, predictions)
        weighted_f1 = calculate_weighted_f1(split.y_test, predictions)
        result = ModelResult.from_resources(
            model="IIsy",
            dataset=self.config.dataset.name,
            target=self.config.target.name,
            seed=self.config.seed,
            macro_f1=macro_f1,
            weighted_f1=weighted_f1,
            max_depth=model.get_depth(),
            num_features=len(selected),
            test_samples=len(split.y_test),
            resources=evaluated.resources,
        )
        save_model_artifacts(output_dir, result, {
            "model": model, "features": selected, "iisy_program": evaluated.program,
        }, config=self.config)
        save_class_metrics(output_dir / "class_metrics.csv", split.y_test, predictions)
        write_json(output_dir / "iisy_mapping.json", evaluated.program.mapping_summary())
        return result


def run_iisy(config: ExperimentConfig, output_dir: Path) -> ModelResult:
    return IISy(config).run(output_dir)
