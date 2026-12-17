"""IIsy: a per-packet tree mapped to feature-code and classification tables."""
from __future__ import annotations

import numpy as np

from .data import load_packet_dataset
from .evaluation import Architecture, ModelEvaluation
from .iisy_mapping import IISyProgram
from .resources import estimate_llsy_resources
from .tree import fit_tree


class IISy(Architecture):
    key = "llsy"
    label = "IIsy"

    def evaluate(self) -> ModelEvaluation:
        config = self.config
        split = load_packet_dataset(config.dataset, config.llsy.packet_index)
        # IIsy maps a supplied model; its paper does not prescribe a top-k selector.
        features = list(split.X_train.columns)
        model = fit_tree(split.X_train, split.y_train, config.llsy.max_depth, config.seed)
        program = IISyProgram.compile(model, features)
        predictions = program.predict(split.X_test)
        if not np.array_equal(predictions, model.predict(split.X_test)):
            raise AssertionError("IIsy table mapping disagrees with the trained tree")
        resources = estimate_llsy_resources(
            config.target,
            tuple(len(thresholds) + 1 for thresholds in program.thresholds),
            program.code_widths,
            len(program.classification_rules),
        )
        resources.tree_nodes = model.tree_.node_count
        resources.num_thresholds = sum(len(thresholds) for thresholds in program.thresholds)
        return self._evaluation(
            split, predictions, resources,
            max_depth=model.get_depth(), num_features=len(features),
            model_payload={"model": model, "features": features, "iisy_program": program},
            documents={"iisy_mapping.json": program.mapping_summary()},
        )
