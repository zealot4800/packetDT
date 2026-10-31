"""Remove non-finite feature flows consistently from prepared dataset PKLs.

This command backs up the installed dataset directory before replacing it.
Flow IDs stay in their original train/test split. For CIC-IDS-2017, packet
five-tuples cannot be aligned with flow views, so its already-valid packet PKL
is preserved unchanged.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from .config import load_experiment_config


SPLITS = ("ungrouped_train_df", "ungrouped_test_df")
FILENAMES = ("dataset_df_p0.pkl", "dataset_df_p1.pkl", "dataset_df_p4.pkl", "dataset_df_p1024.pkl")
CONFIGS = (
    "cic_ids_2017.yaml", "cic_ids_2018.yaml",
    "cic_iomt_2024.yaml", "cic_iot_2023_c32.yaml",
)


def invalid_feature_rows(frame: pd.DataFrame, dataset) -> np.ndarray:
    metadata = {
        dataset.label_column, dataset.flow_id_column, dataset.window_column,
        dataset.phase_column, dataset.packet_column, "Packet ID",
    }
    features = frame.drop(columns=list(metadata), errors="ignore")
    if features.empty:
        raise ValueError("prepared frame has no feature columns")
    bad = features.isna().any(axis=1).to_numpy(copy=True)
    numeric = features.select_dtypes(include="number")
    if not numeric.empty:
        bad |= np.isinf(numeric.to_numpy()).any(axis=1)
    return bad


def _read(path: Path) -> dict[str, pd.DataFrame]:
    obj = pd.read_pickle(path)
    if not isinstance(obj, dict) or any(key not in obj for key in SPLITS):
        raise ValueError(f"invalid prepared PKL: {path}")
    if any(not isinstance(obj[key], pd.DataFrame) for key in SPLITS):
        raise ValueError(f"prepared PKL lacks split DataFrames: {path}")
    return obj


def _flow_labels(frame: pd.DataFrame, dataset) -> pd.Series:
    pairs = frame[[dataset.flow_id_column, dataset.label_column]].drop_duplicates()
    if pairs.isna().any().any() or pairs[dataset.flow_id_column].duplicated().any():
        raise ValueError(f"missing or conflicting flow labels in {dataset.name}")
    labels = pairs.set_index(dataset.flow_id_column)[dataset.label_column]
    labels.index = labels.index.map(str)
    if labels.index.duplicated().any():
        raise ValueError(f"stringified Flow IDs collide in {dataset.name}")
    return labels


def _support(series: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.value_counts().sort_index().items()}


def analyze(config, source: Path) -> tuple[dict[str, set[str]], dict]:
    dataset = config.dataset
    removed = {key: set() for key in SPLITS}
    view_info = {}
    for filename in FILENAMES:
        obj = _read(source / dataset.name / filename)
        details = {}
        for key in SPLITS:
            frame = obj[key]
            bad = invalid_feature_rows(frame, dataset)
            bad_ids = set(frame.loc[bad, dataset.flow_id_column].astype(str))
            if filename == "dataset_df_p0.pkl" and dataset.name == "CIC-IDS-2017" and bad_ids:
                raise ValueError("2017 packet IDs are ambiguous; cannot safely align invalid packet flows")
            if filename != "dataset_df_p0.pkl" or dataset.name != "CIC-IDS-2017":
                removed[key].update(bad_ids)
            details[key] = {"invalid_rows": int(bad.sum()), "invalid_flow_ids": len(bad_ids)}
        view_info[filename] = details
        print(f"Scanned {dataset.name}/{filename}: {details}", flush=True)
        del obj
        gc.collect()

    full = _read(source / dataset.name / "dataset_df_p1.pkl")
    totals = {}
    for key in SPLITS:
        labels = _flow_labels(full[key], dataset)
        unknown = removed[key] - set(labels.index)
        if unknown:
            raise ValueError(f"{dataset.name} has invalid-flow IDs absent from full-flow {key}")
        before = _support(labels)
        after = _support(labels.loc[~labels.index.isin(removed[key])])
        if set(before) != set(after):
            raise ValueError(f"cleaning would remove a complete {key} class from {dataset.name}")
        totals[key] = {
            "removed_flows": len(removed[key]),
            "removed_class_support": _support(labels.loc[labels.index.isin(removed[key])]),
            "remaining_class_support": after,
        }
    return removed, {"dataset": dataset.name, "invalid_views_before": view_info, "splits": totals}


def write_cleaned(config, source: Path, stage: Path, removed: dict[str, set[str]], report: dict) -> None:
    dataset = config.dataset
    target = stage / dataset.name
    target.mkdir()
    for filename in FILENAMES:
        original = source / dataset.name / filename
        destination = target / filename
        if dataset.name == "CIC-IDS-2017" and filename == "dataset_df_p0.pkl":
            os.link(original, destination)
            report.setdefault("preserved_unaligned_views", []).append(filename)
            continue
        obj = _read(original)
        clean = {}
        counts = {}
        for key in SPLITS:
            frame = obj[key]
            flow_ids = frame[dataset.flow_id_column].astype(str)
            if not removed[key].issubset(set(flow_ids)):
                raise ValueError(f"{dataset.name}/{filename}/{key} lacks aligned flow IDs")
            mask = flow_ids.isin(removed[key])
            clean[key] = frame.loc[~mask].reset_index(drop=True)
            if invalid_feature_rows(clean[key], dataset).any():
                raise ValueError(f"invalid feature rows remain in {dataset.name}/{filename}/{key}")
            counts[key] = {"removed_rows": int(mask.sum()), "remaining_rows": len(clean[key])}
        pd.to_pickle(clean, destination)
        report.setdefault("views_after", {})[filename] = counts
        print(f"Wrote cleaned {dataset.name}/{filename}: {counts}", flush=True)
        del obj, clean
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("dataset"))
    args = parser.parse_args()
    source = args.source.resolve()
    if not source.is_dir() or source.name != "dataset":
        raise SystemExit("expected the installed dataset directory named 'dataset'")
    root = source.parent
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = root / f"dataset_pre_invalid_cleanup_{stamp}"
    stage = root / f".dataset_invalid_cleanup_stage_{stamp}"
    if backup.exists() or stage.exists():
        raise SystemExit("backup or stage path already exists")
    configs = [load_experiment_config(str(Path("configs/datasets") / name)) for name in CONFIGS]
    if any(config.dataset.directory.resolve() != source / config.dataset.name for config in configs):
        raise SystemExit("standard configs do not point at the installed dataset")
    plans = []
    for config in configs:
        removed, report = analyze(config, source)
        plans.append((config, removed, report))
    if not any(ids for _, removed, _ in plans for ids in removed.values()):
        print("No invalid feature flows found; dataset unchanged.")
        return
    stage.mkdir()
    try:
        for config, removed, report in plans:
            write_cleaned(config, source, stage, removed, report)
        if len(list(stage.glob("*/*.pkl"))) != 16:
            raise RuntimeError("cleaned stage does not contain all 16 PKLs")
        summary = {
            "method": "remove entire flow if any prepared aligned view has NaN or infinity in a feature",
            "source_backup": str(backup),
            "datasets": [report for _, _, report in plans],
        }
        (stage / "invalid_cleanup_report.json").write_text(json.dumps(summary, indent=2) + "\n")
        os.rename(source, backup)
        try:
            os.rename(stage, source)
        except BaseException:
            os.rename(backup, source)
            raise
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    print(f"Installed cleaned PKLs in {source}")
    print(f"Previous PKLs backed up in {backup}")


if __name__ == "__main__":
    main()
