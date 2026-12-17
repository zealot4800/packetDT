"""AdaFlow: one weighted tree over packet-level and flow-level samples."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.tree import DecisionTreeClassifier

from .data import DatasetSplit, load_adaflow_dataset
from .evaluation import Architecture, ModelEvaluation
from .resources import estimate_adaflow_resources
from .tree import calculate_macro_f1, calculate_weighted_f1, extract_tree_nodes, fit_tree


def fit_adaflow_tree(
    split: DatasetSplit, max_depth: int, seed: int, trigger_packet: int,
) -> tuple[DecisionTreeClassifier, list[str]]:
    """Train one weighted tree on the supplied packet and flow features."""
    if split.train_sample_phases is None:
        raise ValueError("AdaFlow training requires sample phases")
    packet_features = [name for name in split.X_train if name.startswith("pl::")]
    flow_features = [name for name in split.X_train if name.startswith("fl::")]
    packet_rows = split.train_sample_phases < trigger_packet
    flow_rows = ~packet_rows
    if not packet_features or not flow_features or not packet_rows.any() or not flow_rows.any():
        raise ValueError("AdaFlow needs packet and flow features and samples")
    features = packet_features + flow_features
    if split.train_flow_ids is not None:
        fit_ids, validation_ids = next(GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=seed,
        ).split(split.X_train, split.y_train, groups=split.train_flow_ids))
    else:
        fit_ids, validation_ids = train_test_split(
            np.arange(len(split.y_train)), test_size=0.2, random_state=seed,
            stratify=split.y_train,
        )
    fit_weights = (split.train_sample_weights.iloc[fit_ids]
                   if split.train_sample_weights is not None else None)
    best_score = -1.0
    best_features = features.copy()
    current = features.copy()
    # AdaFlow's profiler uses recursive feature elimination. Evaluate each
    # nested subset on a holdout from training, then refit on all training data.
    while True:
        candidate = fit_tree(
            split.X_train.iloc[fit_ids][current], split.y_train.iloc[fit_ids],
            max_depth, seed, sample_weight=fit_weights,
        )
        score = calculate_macro_f1(
            split.y_train.iloc[validation_ids],
            candidate.predict(split.X_train.iloc[validation_ids][current]),
        )
        if score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and len(current) < len(best_features)):
            best_score, best_features = score, current.copy()
        if len(current) <= 2:
            break
        packet_count = sum(name.startswith("pl::") for name in current)
        flow_count = len(current) - packet_count
        removable = [
            index for index, feature in enumerate(current)
            if (feature.startswith("pl::") and packet_count > 1)
            or (feature.startswith("fl::") and flow_count > 1)
        ]
        if not removable:
            break
        dropped = min(removable, key=lambda index: (candidate.feature_importances_[index], current[index]))
        current.pop(dropped)
    model = fit_tree(
        split.X_train[best_features], split.y_train, max_depth, seed,
        sample_weight=split.train_sample_weights,
    )
    return model, best_features


def summarize_adaflow_samples(
    split: DatasetSplit, predictions: np.ndarray, trigger_packet: int,
) -> dict[str, int | float | str]:
    """Describe and score the PL/FL samples without assuming their flow IDs can be joined."""
    packet_mask = split.test_sample_phases < trigger_packet
    summary: dict[str, int | float | str] = {
        "implementation_scope": "offline aggregated weighted tree with training-only RFE; prepared samples do not support sequential PrioritySketch simulation",
        "evaluation_unit": "sample",
        "test_samples": len(split.y_test),
        "packet_level_samples": int(packet_mask.sum()),
        "flow_level_samples": int((~packet_mask).sum()),
    }
    if split.test_flow_ids is not None:
        packet_ids = set(split.test_flow_ids.loc[packet_mask].astype(str))
        flow_ids = set(split.test_flow_ids.loc[~packet_mask].astype(str))
        summary["shared_flow_ids_between_modalities"] = len(packet_ids & flow_ids)
    for name, mask in (("packet_level", packet_mask), ("flow_level", ~packet_mask)):
        if mask.any():
            truth, predicted = split.y_test.loc[mask], predictions[mask.to_numpy()]
            summary[f"{name}_macro_f1"] = calculate_macro_f1(truth, predicted)
            summary[f"{name}_weighted_f1"] = calculate_weighted_f1(truth, predicted)
    return summary


class AdaFlow(Architecture):
    """Offline aggregated-tree baseline with sample-level evaluation."""

    key = "adaflow"
    label = "AdaFlow"

    def evaluate(self) -> ModelEvaluation:
        config, settings = self.config, self.config.adaflow
        split, phases = load_adaflow_dataset(config.dataset, settings)
        model, features = fit_adaflow_tree(
            split, settings.max_depth, config.seed, settings.trigger_packet,
        )
        predictions = model.predict(split.X_test[features])
        summary = summarize_adaflow_samples(split, predictions, settings.trigger_packet)
        if summary.get("shared_flow_ids_between_modalities") == 0:
            print(
                "AdaFlow: packet and flow snapshots have no shared Flow IDs; "
                "reporting sample-level F1 without sequential flow inference."
            )
        resources = estimate_adaflow_resources(
            config.target,
            len(features), sum(feature.startswith("fl::") for feature in features),
            model.tree_.node_count, max(phases),
        )
        nodes = extract_tree_nodes(model, features)
        for node, values in zip(nodes, model.tree_.value):
            confidence = float(values[0].max() / values[0].sum())
            node["confidence"] = confidence
            node["priority"] = (
                int(confidence <= settings.determination_threshold)
                if node["is_leaf"] else None
            )
        dense = settings.dense_phases
        description = {
            "features": features,
            "phases": phases,
            "trigger_packet": settings.trigger_packet,
            "determination_threshold": settings.determination_threshold,
            "priority_rules": nodes,
            "phase_coverage": {
                "requested_dense_phases": sorted(dense),
                "available_fl_phases": list(phases),
                "missing_dense_phases": sorted(dense - set(phases)),
            },
            "evaluation": summary,
        }
        return self._evaluation(
            split, predictions, resources,
            max_depth=model.get_depth(), num_features=len(features),
            model_payload={"model": model, **description},
            documents={"adaflow.json": description},
        )
