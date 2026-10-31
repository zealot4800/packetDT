from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from .config import ExperimentConfig
from .data import DatasetSplit, load_phase_dataset
from .netbeacon_mapping import NetBeaconTreeProgram
from .resources import ResourceReport, TargetProfile, estimate_netbeacon_resources
from .tree import ModelResult, calculate_macro_f1, calculate_weighted_f1, fit_tree, select_top_k_features, save_class_metrics, save_model_artifacts, write_json


@dataclass
class NetBeaconEvaluation:
    split: DatasetSplit
    phase_models: dict[int, DecisionTreeClassifier]
    phase_features: dict[int, list[str]]
    programs: dict[int, NetBeaconTreeProgram]
    stateless_model: DecisionTreeClassifier
    stateless_program: NetBeaconTreeProgram
    long_flow_model: DecisionTreeClassifier
    long_flow_program: NetBeaconTreeProgram
    predictions: np.ndarray
    storage_optimized_predictions: np.ndarray
    resources: ResourceReport
    summary: dict[str, object]


class NetBeacon:
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def evaluate(self) -> NetBeaconEvaluation:
        settings = self.config.netbeacon
        split = load_phase_dataset(self.config.dataset, settings.phases)
        if split.train_sample_phases is None or split.test_sample_phases is None:
            raise ValueError("NetBeacon requires phase labels for every sample")
        if split.train_sample_max_phases is None or split.test_flow_ids is None:
            raise ValueError("NetBeacon requires flow IDs and observed flow lengths")
        stateless_features = list(settings.stateless_features)
        absent = set(stateless_features) - set(split.X_train.columns)
        if absent:
            raise ValueError(f"NetBeacon stateless features are unavailable: {sorted(absent)}")

        first_phase = settings.phases[0]
        first_train = split.train_sample_phases.to_numpy() == first_phase
        stateless_depth = min(4, settings.max_depth)
        stateless_model = fit_tree(
            split.X_train.loc[first_train, stateless_features],
            split.y_train.loc[first_train], stateless_depth, self.config.seed,
        )
        stateless_program = NetBeaconTreeProgram.compile(stateless_model, stateless_features, "stateless")
        long_labels = split.train_sample_max_phases.loc[first_train] > settings.long_flow_cutoff
        long_flow_model = fit_tree(
            split.X_train.loc[first_train, stateless_features],
            long_labels, stateless_depth, self.config.seed,
        )
        long_flow_program = NetBeaconTreeProgram.compile(long_flow_model, stateless_features, "long_flow")

        phase_models: dict[int, DecisionTreeClassifier] = {}
        phase_features: dict[int, list[str]] = {}
        programs: dict[int, NetBeaconTreeProgram] = {}
        proposal = np.empty(len(split.y_test), dtype=object)
        confidence = np.zeros(len(split.y_test), dtype=float)
        test_phases = split.test_sample_phases.to_numpy(dtype=int)
        train_phases = split.train_sample_phases.to_numpy(dtype=int)
        # NetBeacon ranks task features by information gain once, then reuses
        # the selected feature set at each inference phase.
        features = select_top_k_features(
            split.X_train, split.y_train, settings.max_features, self.config.seed,
        )
        for phase in settings.phases:
            train_phase = train_phases == phase
            test_phase = test_phases == phase
            model = fit_tree(
                split.X_train.loc[train_phase, features],
                split.y_train.loc[train_phase], settings.max_depth, self.config.seed,
            )
            program = NetBeaconTreeProgram.compile(model, features, phase)
            labels, probabilities = program.predict_with_confidence(split.X_test.loc[test_phase, features])
            if not np.array_equal(labels, model.predict(split.X_test.loc[test_phase, features])):
                raise AssertionError(f"NetBeacon phase {phase} mapping disagrees with its tree")
            phase_models[phase] = model
            phase_features[phase] = features
            programs[phase] = program
            proposal[test_phase] = labels
            confidence[test_phase] = probabilities

        stateless_labels, _ = stateless_program.predict_with_confidence(split.X_test[stateless_features])
        if not np.array_equal(stateless_labels, stateless_model.predict(split.X_test[stateless_features])):
            raise AssertionError("NetBeacon stateless mapping disagrees with its tree")
        predicted_long, _ = long_flow_program.predict_with_confidence(split.X_test[stateless_features])
        if not np.array_equal(predicted_long, long_flow_model.predict(split.X_test[stateless_features])):
            raise AssertionError("NetBeacon length mapping disagrees with its tree")

        # The comparison score is the ideal software inference path: every
        # prepared flow has its phase snapshots available. The short/long
        # routing model is a storage optimization and is reported separately.
        predictions, flow_summary = _evaluate_flow_sequence(
            split, settings.phases, settings.determination_thresholds,
            proposal, confidence, stateless_labels,
            np.ones(len(predicted_long), dtype=bool),
        )
        routed_predictions, routed_summary = _evaluate_flow_sequence(
            split, settings.phases, settings.determination_thresholds,
            proposal, confidence, stateless_labels, predicted_long,
        )
        all_programs = [stateless_program, long_flow_program, *programs.values()]
        selected = {feature for program in all_programs for feature in program.features}
        flow_features = selected - set(stateless_features)
        resources = estimate_netbeacon_resources(
            TargetProfile.from_config(self.config.target), all_programs,
            len(flow_features), len(settings.phases), len(stateless_model.classes_),
            max(settings.phases),
        )
        all_models = [stateless_model, long_flow_model, *phase_models.values()]
        resources.tree_nodes = sum(model.tree_.node_count for model in all_models)
        resources.num_thresholds = sum(program.mark_width_bits for program in all_programs)
        phase_metrics = {
            str(phase): {
                "samples": int(np.count_nonzero(mask)),
                "macro_f1": calculate_macro_f1(
                    split.y_test.loc[mask], predictions[mask]
                ),
                "weighted_f1": calculate_weighted_f1(
                    split.y_test.loc[mask], predictions[mask]
                ),
                "independent_model_macro_f1": calculate_macro_f1(
                    split.y_test.loc[mask], proposal[mask]
                ),
                "independent_model_weighted_f1": calculate_weighted_f1(
                    split.y_test.loc[mask], proposal[mask]
                ),
                "model_features": phase_features[phase],
                "model_leaves": phase_models[phase].tree_.n_leaves,
                "model_table_entries": len(programs[phase].rules),
            }
            for phase in settings.phases
            for mask in [test_phases == phase]
        }
        summary = {
            "implementation_scope": "decision-tree adapter; original paper evaluates RF/XGBoost ensembles",
            "evaluation_unit": "prepared phase snapshot",
            "evaluation_mode": "ideal flow-aware software inference for every prepared flow",
            "test_samples": len(split.y_test),
            "test_flows": flow_summary["test_flows"],
            "snapshot_macro_f1": calculate_macro_f1(split.y_test, predictions),
            "snapshot_weighted_f1": calculate_weighted_f1(split.y_test, predictions),
            "final_flow_macro_f1": flow_summary["final_flow_macro_f1"],
            "final_flow_weighted_f1": flow_summary["final_flow_weighted_f1"],
            "predicted_long_flows": routed_summary["predicted_long_flows"],
            "long_flow_fraction": routed_summary["predicted_long_flows"] / flow_summary["test_flows"],
            "determined_at_phase": flow_summary["determined_at_phase"],
            "storage_optimized_snapshot_macro_f1": calculate_macro_f1(split.y_test, routed_predictions),
            "storage_optimized_snapshot_weighted_f1": calculate_weighted_f1(split.y_test, routed_predictions),
            "storage_optimized_final_flow_macro_f1": routed_summary["final_flow_macro_f1"],
            "storage_optimized_final_flow_weighted_f1": routed_summary["final_flow_weighted_f1"],
            "storage_optimized_determined_at_phase": routed_summary["determined_at_phase"],
            "phases": phase_metrics,
            "determination_thresholds": dict(zip(map(str, settings.phases), settings.determination_thresholds)),
            "long_flow_cutoff": settings.long_flow_cutoff,
            "stateless_features": stateless_features,
            "flow_features": sorted(flow_features),
            "limitations": [
                "tree leaf probabilities are not calibrated",
                "only configured phase snapshots are evaluated, not every packet",
                "no hardware state collision, timeout, resubmit, or control-plane simulation",
            ],
        }
        return NetBeaconEvaluation(
            split, phase_models, phase_features, programs,
            stateless_model, stateless_program, long_flow_model, long_flow_program,
            predictions, routed_predictions, resources, summary,
        )

    def run(self, output_dir: Path) -> ModelResult:
        evaluated = self.evaluate()
        all_models = [evaluated.stateless_model, evaluated.long_flow_model, *evaluated.phase_models.values()]
        all_programs = [evaluated.stateless_program, evaluated.long_flow_program, *evaluated.programs.values()]
        result = ModelResult.from_resources(
            model="NetBeacon",
            dataset=self.config.dataset.name,
            target=self.config.target.name,
            seed=self.config.seed,
            macro_f1=calculate_macro_f1(evaluated.split.y_test, evaluated.predictions),
            weighted_f1=calculate_weighted_f1(evaluated.split.y_test, evaluated.predictions),
            max_depth=max(model.get_depth() for model in all_models),
            num_features=len({feature for program in all_programs for feature in program.features}),
            test_samples=len(evaluated.split.y_test),
            resources=evaluated.resources,
        )
        save_class_metrics(output_dir / "class_metrics.csv", evaluated.split.y_test, evaluated.predictions)
        save_class_metrics(output_dir / "storage_optimized_class_metrics.csv",
                           evaluated.split.y_test, evaluated.storage_optimized_predictions)
        save_model_artifacts(output_dir, result, {
            "settings": self.config.netbeacon,
            "evaluation_mode": "ideal flow-aware software inference for every prepared flow",
            "phase_models": evaluated.phase_models,
            "phase_features": evaluated.phase_features,
            "phase_programs": evaluated.programs,
            "stateless_model": evaluated.stateless_model,
            "stateless_program": evaluated.stateless_program,
            "long_flow_model": evaluated.long_flow_model,
            "long_flow_program": evaluated.long_flow_program,
        }, config=self.config)
        write_json(output_dir / "netbeacon.json", evaluated.summary)
        write_json(output_dir / "netbeacon_mapping.json", {
            "representation": "one range-mark rule per leaf, phase-qualified model table",
            "stateless": evaluated.stateless_program.mapping_summary(),
            "long_flow": evaluated.long_flow_program.mapping_summary(),
            "phases": {str(phase): program.mapping_summary()
                       for phase, program in evaluated.programs.items()},
            "implementation_status": "offline mapping; no NetBeacon P4 backend",
        })
        return result


def _evaluate_flow_sequence(
    split: DatasetSplit,
    phases: tuple[int, ...],
    thresholds: tuple[float, ...],
    proposal: np.ndarray,
    confidence: np.ndarray,
    stateless_labels: np.ndarray,
    predicted_long: np.ndarray,
) -> tuple[np.ndarray, dict[str, object]]:
    if split.test_flow_ids is None or split.test_sample_phases is None:
        raise ValueError("NetBeacon sequence requires flow IDs and phases")
    sample_phases = split.test_sample_phases.to_numpy(dtype=int)
    predicted = np.empty(len(sample_phases), dtype=object)
    groups = split.test_flow_ids.groupby(split.test_flow_ids, sort=False).indices
    threshold_by_phase = dict(zip(phases, thresholds))
    determined_at_phase = {str(phase): 0 for phase in phases}
    final_true = []
    final_pred = []
    long_count = 0
    for indices in groups.values():
        order = indices[np.argsort(sample_phases[indices])]
        first = int(order[0])
        if bool(predicted_long[first]):
            long_count += 1
            decided = False
            current = stateless_labels[first]
            for row in order:
                phase = int(sample_phases[row])
                if not decided and phase in threshold_by_phase:
                    current = proposal[row]
                    if confidence[row] > threshold_by_phase[phase] or phase == phases[-1]:
                        decided = True
                        determined_at_phase[str(phase)] += 1
                predicted[row] = current
        else:
            predicted[order] = stateless_labels[order]
        last = int(order[-1])
        final_true.append(split.y_test.iloc[last])
        final_pred.append(predicted[last])
    return predicted, {
        "test_flows": len(groups),
        "predicted_long_flows": long_count,
        "determined_at_phase": determined_at_phase,
        "final_flow_macro_f1": calculate_macro_f1(final_true, final_pred),
        "final_flow_weighted_f1": float(f1_score(final_true, final_pred, average="weighted", zero_division=0)),
    }


def run_netbeacon(config: ExperimentConfig, output_dir: Path) -> ModelResult:
    return NetBeacon(config).run(output_dir)
