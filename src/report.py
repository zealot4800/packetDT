"""Two JSON reports over every dataset and architecture, built from saved artifacts.

    results/report_results.json  test quality and data-plane resources of each
                                 selected model, with how and when it was run
    results/report_models.json   what each selected model is: its settings,
                                 structure, features and how it was selected

Nothing is retrained; a missing or failed run is reported with its status.
Run with: python -m src.report [--config ...]
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .comparison import model_directory, results_directory
from .config import ExperimentConfig, load_experiment_config
from .pipeline import ARCHITECTURES

CONFIG_DIRECTORY = Path("configs/datasets")
RESULTS_REPORT = Path("results/report_results.json")
MODELS_REPORT = Path("results/report_models.json")
RUN_RECORD = "run.json"

LABELS = {"splidt": "SpliDT", "llsy": "IIsy", "netbeacon": "NetBeacon",
          "adaflow": "AdaFlow", "leo": "LEO", "packetdt": "PacketDT"}
# What one test sample is; F1 is comparable only between equal units.
EVALUATION_UNITS = {
    "llsy": "single packet (configured packet index)",
    "netbeacon": "phase snapshot",
    "adaflow": "packet- or flow-level sample",
    "leo": "complete flow",
    "splidt": "complete flow (partition windows)",
    "packetdt": "complete flow",
}
MODEL_FILES = {"splidt": "best_model.pkl"}
SELECTION = {
    "llsy": "one tree trained with the configured depth on all packet features",
    "netbeacon": "one tree per configured phase plus stateless and long-flow trees",
    "adaflow": "one weighted tree after training-only recursive feature elimination",
    "leo": "one tree inside the configured LEO model class (depth, leaves, features)",
    "splidt": "highest feasible macro F1 of the HyperMapper search, flow capacity breaking ties",
    "packetdt": "best validation reference tree, then the joint tree/state MILP under the F1-loss bound",
}


def default_configs() -> list[Path]:
    return sorted(CONFIG_DIRECTORY.glob("*.yaml"))


def _clean(value: Any) -> Any:
    """JSON-safe values: numpy scalars to Python, NaN/inf to null."""
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        items = sorted(value) if isinstance(value, set) else value
        return [_clean(item) for item in items]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(_clean(payload), indent=2, allow_nan=False, default=str) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _evaluation_row(directory: Path) -> dict[str, Any] | None:
    path = directory / "metrics.csv"
    if not path.is_file():
        return None
    frame = pd.read_csv(path, keep_default_na=False)
    rows = frame[frame["scope"] == "evaluation"]
    if rows.empty:
        return None
    row = rows.iloc[0].to_dict()
    return {key: (None if value == "" else value) for key, value in row.items()}


def _class_metrics(directory: Path) -> list[dict[str, Any]] | None:
    path = directory / "class_metrics.csv"
    return pd.read_csv(path).to_dict("records") if path.is_file() else None


def _status(directory: Path, metrics: dict[str, Any] | None) -> tuple[str, dict[str, Any] | None]:
    run = _read_json(directory / RUN_RECORD)
    if run is not None:
        status = run.get("status", "unknown")
        if status == "complete" and metrics is None:
            status = "complete_without_metrics"
        return status, run
    return ("complete" if metrics is not None else "not_run"), None


def _tree(model: Any, features: list[str]) -> dict[str, Any]:
    """Structure of one fitted scikit-learn tree."""
    tree = model.tree_
    used = sorted({features[int(index)] for index in tree.feature if index >= 0})
    return {
        "depth": int(model.get_depth()),
        "nodes": int(tree.node_count),
        "leaves": int(tree.n_leaves),
        "thresholds": int(np.count_nonzero(tree.feature >= 0)),
        "input_features": len(features),
        "features_used": used,
        "classes": [str(label) for label in model.classes_],
    }


def _load(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _describe_llsy(directory: Path, payload: dict[str, Any]) -> dict[str, Any]:
    mapping = _read_json(directory / "iisy_mapping.json") or {}
    return {
        "structure": _tree(payload["model"], payload["features"]),
        "details": {
            "feature_tables": mapping.get("feature_tables"),
            "feature_table_logical_entries": mapping.get("feature_table_logical_entries"),
            "classification_table_rules": mapping.get("classification_table_rules"),
            "feature_code_widths_bits": {item["name"]: item["code_width_bits"]
                                         for item in mapping.get("features", [])},
        },
    }


def _describe_netbeacon(directory: Path, payload: dict[str, Any]) -> dict[str, Any]:
    summary = _read_json(directory / "netbeacon.json") or {}
    features = payload["phase_features"]
    phases = {
        str(phase): {**_tree(model, list(features[phase])),
                     "table_entries": len(payload["phase_programs"][phase].rules)}
        for phase, model in payload["phase_models"].items()
    }
    extra = {}
    for name in ("stateless", "long_flow"):
        model, program = payload.get(f"{name}_model"), payload.get(f"{name}_program")
        if model is not None and program is not None:
            extra[name] = {**_tree(model, list(program.features)), "table_entries": len(program.rules)}
    return {
        "structure": {
            "depth": max(item["depth"] for item in phases.values()),
            "nodes": sum(item["nodes"] for item in phases.values()),
            "leaves": sum(item["leaves"] for item in phases.values()),
            "features_used": sorted({f for item in phases.values() for f in item["features_used"]}),
        },
        "details": {
            "phases": phases, **extra,
            "determination_thresholds": summary.get("determination_thresholds"),
            "long_flow_cutoff": summary.get("long_flow_cutoff"),
            "flow_features": summary.get("flow_features"),
            "stateless_features": summary.get("stateless_features"),
            "implementation_scope": summary.get("implementation_scope"),
        },
    }


def _describe_adaflow(directory: Path, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "structure": _tree(payload["model"], payload["features"]),
        "details": {
            "selected_features": payload["features"],
            "phases": payload.get("phases"),
            "trigger_packet": payload.get("trigger_packet"),
            "determination_threshold": payload.get("determination_threshold"),
            "priority_rules": len(payload.get("priority_rules", [])),
            "phase_coverage": payload.get("phase_coverage"),
        },
    }


def _describe_leo(directory: Path, payload: dict[str, Any]) -> dict[str, Any]:
    layout = _read_json(directory / "leo_layout.json") or {}
    return {
        "structure": _tree(payload["model"], payload["features"]),
        "details": {key: layout.get(key) for key in
                    ("model_class", "subtree_nodes", "model_banks", "table_mode", "layers",
                     "implementation_status")},
    }


def _describe_packetdt(directory: Path, payload: dict[str, Any]) -> dict[str, Any]:
    report = _read_json(directory / "packetdt_report.json") or {}
    compiler = payload.get("compiler", {})
    training = dict(report.get("training") or {})
    search = training.pop("reference_search", None) or {}
    solver = (report.get("optimization") or {}).get("solver") or {}
    return {
        "structure": _tree(payload["model"], payload["features"]),
        "details": {
            "candidate_id": payload.get("candidate_id"),
            "selected_reference_parameters": training.get("selected_reference_parameters"),
            "reference_search": {key: value for key, value in search.items()
                                 if not isinstance(value, (list, dict)) or key == "selected_parameters"},
            "optimization": {key: value for key, value in (report.get("optimization") or {}).items()
                             if key != "solver"},
            "solver_status": solver.get("status"),
            "solver_solves": solver.get("solves"),
            "optimality": report.get("optimality"),
            "feature_state_bits": compiler.get("feature_state_bits"),
            "feature_specs": {
                feature: {key: spec.get(key) for key in
                          ("semantics", "representation", "logical_bits", "state_count", "cap")
                          if key in spec} | {"thresholds": len(spec.get("thresholds", ()))}
                for feature, spec in (compiler.get("feature_specs") or {}).items()
            },
            "state_layout": compiler.get("state_layout"),
            "deployment": report.get("deployment"),
            "equivalence": report.get("equivalence"),
            "timing": report.get("timing"),
        },
    }


def _splidt_partition(node: Any) -> tuple[int, set[str]]:
    """Nodes a partition subtree executes and the features it splits on.

    The pruned copy keeps the full arrays and only cuts the children of its
    exit nodes, so the partition is what is reachable from its root.
    """
    tree = (node.small_tree if node.small_tree is not None else node.partition_model).tree_
    names = list(node.top_k_features) if node.feature_limit > 0 else list(node.all_features)
    stack, count, used = [0], 0, set()
    while stack:
        index = stack.pop()
        count += 1
        if tree.children_left[index] != -1:
            used.add(str(names[int(tree.feature[index])]))
            stack.extend((int(tree.children_left[index]), int(tree.children_right[index])))
    return count, used


def _splidt_subtrees(root: Any) -> list[dict[str, Any]]:
    """Every partition subtree, breadth first, with the window it runs in."""
    rows, frontier = [], [(root, 1)]
    while frontier:
        node, window = frontier.pop(0)
        nodes, used = _splidt_partition(node)
        rows.append({"window": window, "partition_depth": int(node.partition_size),
                     "nodes": nodes, "features": sorted(used)})
        frontier.extend((child, window + 1) for child in node.next_partition_models.values())
    return rows


def _describe_splidt(directory: Path, payload: dict[str, Any]) -> dict[str, Any]:
    selection = _read_json(directory / "selection.json") or {}
    manifest = _read_json(directory / "manifest.json") or {}
    subtrees = _splidt_subtrees(payload["root"])
    windows = sorted({row["window"] for row in subtrees})
    scenario = (manifest.get("search_signature") or {}).get("scenario") or {}
    return {
        "structure": {
            "depth": selection.get("depth"),
            "nodes": sum(row["nodes"] for row in subtrees),
            "subtrees": len(subtrees),
            "features_used": sorted({f for row in subtrees for f in row["features"]}),
        },
        "details": {
            "features_per_partition": selection.get("feature_limit"),
            "partition_sizes": selection.get("partition_sizes"),
            "cuts": dict(zip(("c1", "c2", "c3", "c4", "c5", "c6"), selection.get("cuts", []))),
            "windows": {
                str(window): {
                    "subtrees": sum(row["window"] == window for row in subtrees),
                    "nodes": sum(row["nodes"] for row in subtrees if row["window"] == window),
                    "features": sorted({f for row in subtrees if row["window"] == window
                                        for f in row["features"] or ()}),
                }
                for window in windows
            },
            "feature_table_entries": selection.get("reference_feature_entries"),
            "tree_table_entries": selection.get("tree_entries"),
            "windows_used": len(windows),
            "search": {
                "source": manifest.get("source"), "commit": manifest.get("commit"),
                "optimizer": manifest.get("optimizer"),
                "random_samples": (scenario.get("design_of_experiment") or {}).get("number_of_samples"),
                "optimization_iterations": scenario.get("optimization_iterations"),
                "evaluations_per_iteration": scenario.get("evaluations_per_optimization_iteration"),
                "completed_evaluations": manifest.get("completed_evaluations"),
                "selected_evaluation": selection.get("selected_candidate"),
                "trained_partition_counts": manifest.get("partition_counts"),
                "missing_partition_counts": manifest.get("missing_partition_counts"),
                "rejected_evaluations": manifest.get("rejected_evaluations"),
                "elapsed_seconds": manifest.get("elapsed_seconds"),
                "status": manifest.get("status"),
            },
        },
    }


DESCRIBERS = {"llsy": _describe_llsy, "netbeacon": _describe_netbeacon,
              "adaflow": _describe_adaflow, "leo": _describe_leo,
              "packetdt": _describe_packetdt, "splidt": _describe_splidt}


def _settings(config: ExperimentConfig, key: str) -> dict[str, Any]:
    if key == "splidt":
        scenario = config.splidt.hypermapper["scenario"]
        return {"partition_counts": list(config.splidt.partition_counts),
                "hypermapper_scenario": {name: scenario[name] for name in (
                    "design_of_experiment", "input_parameters", "optimization_objectives",
                    "optimization_iterations", "evaluations_per_optimization_iteration",
                    "optimization_method", "bayesian_optimization")}}
    return asdict(getattr(config, key))


def _extra_scores(directory: Path, key: str) -> dict[str, Any]:
    """Scores an architecture reports beside its main test F1."""
    if key == "netbeacon":
        summary = _read_json(directory / "netbeacon.json") or {}
        return {name: summary.get(name) for name in (
            "final_flow_macro_f1", "final_flow_weighted_f1",
            "storage_optimized_snapshot_macro_f1", "storage_optimized_final_flow_macro_f1",
            "determined_at_phase")}
    if key == "adaflow":
        evaluation = (_read_json(directory / "adaflow.json") or {}).get("evaluation", {})
        return {name: value for name, value in evaluation.items() if "f1" in name or "samples" in name}
    if key == "packetdt":
        return (_read_json(directory / "packetdt_report.json") or {}).get("evaluation", {})
    if key == "splidt":
        manifest = _read_json(directory / "manifest.json") or {}
        return {"score_split": manifest.get("score_split"),
                "independent_test_score": manifest.get("independent_test_score")}
    return {}


def build_reports(config_paths: list[Path] | None = None) -> tuple[Path, Path]:
    configs = [load_experiment_config(str(path)) for path in (config_paths or default_configs())]
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    results: dict[str, Any] = {}
    models: dict[str, Any] = {}
    summary = []
    for config in configs:
        dataset = config.dataset.name
        results[dataset], models[dataset] = {}, {}
        for key in ARCHITECTURES:
            directory = model_directory(config, key)
            metrics = _evaluation_row(directory)
            status, run = _status(directory, metrics)
            results[dataset][key] = {
                "architecture": LABELS[key],
                "status": status,
                "evaluation_unit": EVALUATION_UNITS[key],
                "metrics": metrics,
                "additional_scores": _extra_scores(directory, key) if metrics else None,
                "class_metrics": _class_metrics(directory),
                "run": run,
            }
            entry: dict[str, Any] = {"architecture": LABELS[key], "status": status,
                                     "selection": SELECTION[key], "settings": _settings(config, key)}
            model_path = directory / MODEL_FILES.get(key, "model.pkl")
            if model_path.is_file() and metrics is not None:
                try:
                    entry.update(artifact=str(model_path), artifact_bytes=model_path.stat().st_size,
                                 **DESCRIBERS[key](directory, _load(model_path)))
                except Exception as exc:  # a report must still list the other models
                    entry["description_error"] = f"{type(exc).__name__}: {exc}"
            models[dataset][key] = entry
            if metrics:
                summary.append({
                    "dataset": dataset, "architecture": LABELS[key],
                    "evaluation_unit": EVALUATION_UNITS[key],
                    **{name: metrics.get(name) for name in (
                        "macro_f1", "weighted_f1", "max_depth", "num_features", "tree_nodes",
                        "feature_state_bits", "aligned_entry_bits", "estimated_flow_capacity",
                        "total_table_entries", "tcam_stages", "target_feasible")},
                })
    common = {
        "generated_at": generated,
        "target": configs[0].target.name if configs else None,
        "seed": configs[0].seed if configs else None,
        "datasets": [config.dataset.name for config in configs],
        "architectures": [LABELS[key] for key in ARCHITECTURES],
        "result_directories": {config.dataset.name: str(results_directory(config)) for config in configs},
    }
    _write_json(RESULTS_REPORT, {
        **common,
        "note": "F1 is directly comparable only between architectures with the same evaluation_unit.",
        "summary": summary, "results": results,
    })
    _write_json(MODELS_REPORT, {**common, "models": models})
    return RESULTS_REPORT, MODELS_REPORT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", action="append", type=Path,
                        help="dataset configuration (repeatable; default: every file in configs/datasets)")
    args = parser.parse_args()
    for path in build_reports(args.config):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
