"""NetBeacon: per-phase trees with confidence-based early determination."""
from __future__ import annotations

import numpy as np

from .data import DatasetSplit, load_phase_dataset
from .evaluation import Architecture, ModelEvaluation
from .netbeacon_mapping import NetBeaconTreeProgram
from .resources import estimate_netbeacon_resources
from .tree import calculate_macro_f1, calculate_weighted_f1, fit_tree, select_top_k_features

EVALUATION_MODE = "ideal flow-aware software inference for every prepared flow"


class NetBeacon(Architecture):
    key = "netbeacon"
    label = "NetBeacon"

    def evaluate(self) -> ModelEvaluation:
        config, settings = self.config, self.config.netbeacon
        split = load_phase_dataset(config.dataset, settings.phases)
        if split.test_flow_ids is None:
            raise ValueError("NetBeacon requires flow IDs and observed flow lengths")
        stateless_features = list(settings.stateless_features)
        absent = set(stateless_features) - set(split.X_train.columns)
        if absent:
            raise ValueError(f"NetBeacon stateless features are unavailable: {sorted(absent)}")
        train_phases = split.train_sample_phases.to_numpy(dtype=int)
        test_phases = split.test_sample_phases.to_numpy(dtype=int)

        def compile_checked(model, features, name):
            """Map a tree to range marks and check the mapping on the test rows it serves."""
            program = NetBeaconTreeProgram.compile(model, features, name)
            rows = split.X_test.loc[test_phases == name, features] if isinstance(name, int) else split.X_test[features]
            labels, confidences = program.predict_with_confidence(rows)
            if not np.array_equal(labels, model.predict(rows)):
                raise AssertionError(f"NetBeacon {name} mapping disagrees with its tree")
            return program, labels, confidences

        # Packets of flows without per-flow state are classified from stateless
        # features; a second stateless tree predicts which flows deserve state.
        first_train = train_phases == settings.phases[0]
        stateless_train = split.X_train.loc[first_train, stateless_features]
        stateless_depth = min(4, settings.max_depth)
        stateless_model = fit_tree(
            stateless_train, split.y_train.loc[first_train], stateless_depth, config.seed)
        long_flow_model = fit_tree(
            stateless_train,
            split.train_sample_max_phases.loc[first_train] > settings.long_flow_cutoff,
            stateless_depth, config.seed,
        )
        stateless_program, stateless_labels, _ = compile_checked(
            stateless_model, stateless_features, "stateless")
        long_flow_program, predicted_long, _ = compile_checked(
            long_flow_model, stateless_features, "long_flow")

        # NetBeacon ranks task features by information gain once, then reuses
        # the selected feature set at each inference phase.
        features = select_top_k_features(
            split.X_train, split.y_train, settings.max_features, config.seed,
        )
        phase_models, programs = {}, {}
        proposal = np.empty(len(split.y_test), dtype=object)
        confidence = np.zeros(len(split.y_test), dtype=float)
        for phase in settings.phases:
            train_phase = train_phases == phase
            model = fit_tree(
                split.X_train.loc[train_phase, features],
                split.y_train.loc[train_phase], settings.max_depth, config.seed,
            )
            program, labels, confidences = compile_checked(model, features, phase)
            test_phase = test_phases == phase
            proposal[test_phase], confidence[test_phase] = labels, confidences
            phase_models[phase], programs[phase] = model, program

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

        all_models = [stateless_model, long_flow_model, *phase_models.values()]
        all_programs = [stateless_program, long_flow_program, *programs.values()]
        selected = {feature for program in all_programs for feature in program.features}
        flow_features = selected - set(stateless_features)
        resources = estimate_netbeacon_resources(
            config.target, all_programs,
            len(flow_features), len(settings.phases), len(stateless_model.classes_),
            max(settings.phases),
        )
        resources.tree_nodes = sum(model.tree_.node_count for model in all_models)
        resources.num_thresholds = sum(program.mark_width_bits for program in all_programs)

        phase_metrics = {
            str(phase): {
                "samples": int(np.count_nonzero(mask)),
                "macro_f1": calculate_macro_f1(split.y_test.loc[mask], predictions[mask]),
                "weighted_f1": calculate_weighted_f1(split.y_test.loc[mask], predictions[mask]),
                "independent_model_macro_f1": calculate_macro_f1(split.y_test.loc[mask], proposal[mask]),
                "independent_model_weighted_f1": calculate_weighted_f1(split.y_test.loc[mask], proposal[mask]),
                "model_features": features,
                "model_leaves": phase_models[phase].tree_.n_leaves,
                "model_table_entries": len(programs[phase].rules),
            }
            for phase in settings.phases
            for mask in [test_phases == phase]
        }
        summary = {
            "implementation_scope": "decision-tree adapter; original paper evaluates RF/XGBoost ensembles",
            "evaluation_unit": "prepared phase snapshot",
            "evaluation_mode": EVALUATION_MODE,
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
        mapping = {
            "representation": "one range-mark rule per leaf, phase-qualified model table",
            "stateless": stateless_program.mapping_summary(),
            "long_flow": long_flow_program.mapping_summary(),
            "phases": {str(phase): program.mapping_summary() for phase, program in programs.items()},
            "implementation_status": "offline mapping; no NetBeacon P4 backend",
        }
        return self._evaluation(
            split, predictions, resources,
            max_depth=max(model.get_depth() for model in all_models),
            num_features=len(selected),
            model_payload={
                "settings": settings,
                "evaluation_mode": EVALUATION_MODE,
                "phase_models": phase_models,
                "phase_features": {phase: features for phase in settings.phases},
                "phase_programs": programs,
                "stateless_model": stateless_model,
                "stateless_program": stateless_program,
                "long_flow_model": long_flow_model,
                "long_flow_program": long_flow_program,
            },
            documents={"netbeacon.json": summary, "netbeacon_mapping.json": mapping},
            class_reports={"storage_optimized_class_metrics.csv": routed_predictions.astype(str)},
        )


def _evaluate_flow_sequence(
    split: DatasetSplit,
    phases: tuple[int, ...],
    thresholds: tuple[float, ...],
    proposal: np.ndarray,
    confidence: np.ndarray,
    stateless_labels: np.ndarray,
    predicted_long: np.ndarray,
) -> tuple[np.ndarray, dict[str, object]]:
    """Replay each flow's snapshots in phase order.

    A flow routed to per-flow state adopts each phase model's label until one
    is confident enough (or the last phase is reached); other flows keep the
    stateless label for every snapshot.
    """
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
        "final_flow_weighted_f1": calculate_weighted_f1(final_true, final_pred),
    }
