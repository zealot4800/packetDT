"""Audit prepared class support and flow separation without changing the datasets."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import pandas as pd

from .config import ExperimentConfig, load_experiment_config


def _view(frame: pd.DataFrame, config: ExperimentConfig, kind: str) -> pd.DataFrame:
    dataset = config.dataset
    if kind == "packet":
        return frame.loc[frame[dataset.packet_column] == config.llsy.packet_index]
    if kind == "partition_root":
        return frame.loc[frame[dataset.window_column] == 1]
    if kind == "phase":
        return frame.loc[frame[dataset.phase_column].isin(config.netbeacon.phases)]
    return frame


def _support(frame: pd.DataFrame, label: str, flow_id: str) -> dict:
    sample_counts = frame[label].value_counts().sort_index()
    if flow_id not in frame:
        raise ValueError(f"prepared data lacks required flow ID column {flow_id!r}")
    pairs = frame[[flow_id, label]].drop_duplicates()
    flow_counts = pairs[label].value_counts().sort_index()
    conflicts = int((pairs.groupby(flow_id, observed=True)[label].nunique() > 1).sum())
    return {
        "samples": int(len(frame)),
        "flows": int(frame[flow_id].nunique()),
        "sample_support": {str(k): int(v) for k, v in sample_counts.items()},
        "flow_support": {str(k): int(v) for k, v in flow_counts.items()},
        "conflicting_flow_labels": conflicts,
    }


def audit_dataset(config: ExperimentConfig) -> dict:
    dataset = config.dataset
    partitions = [dataset.partition_file_pattern.format(num_partitions=n) for n in range(2, 8)]
    partition_file = next((name for name in partitions if (dataset.directory / name).is_file()), None)
    if partition_file is None:
        raise FileNotFoundError(f"No prepared SpliDT partition dataset (p2–p7) in {dataset.directory}")
    views = (
        ("full_flow", dataset.full_flow_file),
        ("packet", dataset.packet_file),
        ("partition_root", partition_file),
        ("phase", dataset.phase_file),
    )
    report = {"dataset": dataset.name, "config": str(config.path), "views": {}}
    packet_ids: set[str] | None = None
    for kind, filename in views:
        processed = pd.read_pickle(dataset.directory / filename)
        train = _view(processed["ungrouped_train_df"], config, kind)
        test = _view(processed["ungrouped_test_df"], config, kind)
        label, flow_id = dataset.label_column, dataset.flow_id_column
        train_info = _support(train, label, flow_id)
        test_info = _support(test, label, flow_id)
        train_ids = set(train[flow_id].astype(str))
        test_ids = set(test[flow_id].astype(str))
        test_flows = test_info["flow_support"]
        report["views"][kind] = {
            "file": filename,
            "train": train_info,
            "test": test_info,
            "train_only_classes": sorted(set(train_info["flow_support"]) - set(test_flows)),
            "test_only_classes": sorted(set(test_flows) - set(train_info["flow_support"])),
            "test_classes_under_20_flows": {name: count for name, count in test_flows.items() if count < 20},
            "train_test_flow_id_overlap": len(train_ids & test_ids),
        }
        if kind == "packet":
            raw_train = processed["ungrouped_train_df"]
            raw_test = processed["ungrouped_test_df"]
            report["views"][kind]["all_packets"] = {
                "train_conflicting_flow_labels": int(
                    (raw_train.groupby(flow_id, observed=True)[label].nunique() > 1).sum()
                ),
                "test_conflicting_flow_labels": int(
                    (raw_test.groupby(flow_id, observed=True)[label].nunique() > 1).sum()
                ),
                "train_test_flow_id_overlap": len(
                    set(raw_train[flow_id].astype(str)) & set(raw_test[flow_id].astype(str))
                ),
            }
            packet_ids = test_ids
        if kind == "phase" and packet_ids is not None:
            report["packet_phase_test_flow_id_overlap"] = len(packet_ids & test_ids)
        del processed, train, test, train_ids, test_ids
        gc.collect()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="*", default=sorted(str(p) for p in Path("configs/datasets").glob("*.yaml")))
    parser.add_argument("--output", type=Path, default=Path("results/dataset_class_audit.json"))
    args = parser.parse_args()
    reports = []
    for path in args.configs:
        report = audit_dataset(load_experiment_config(path))
        reports.append(report)
        print(f"Audited {report['dataset']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
