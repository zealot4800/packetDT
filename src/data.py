from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DatasetConfig


@dataclass
class DatasetSplit:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    train_flow_ids: pd.Series | None = None
    test_flow_ids: pd.Series | None = None
    train_sample_weights: pd.Series | None = None
    train_sample_phases: pd.Series | None = None
    test_sample_phases: pd.Series | None = None
    train_sample_max_phases: pd.Series | None = None
    test_sample_max_phases: pd.Series | None = None


@dataclass
class WindowDataset:
    train_df: pd.DataFrame
    test_df: pd.DataFrame


def _dataset_file(dataset: DatasetConfig, filename: str) -> Path:
    path = dataset.directory / filename
    if not path.exists():
        raise FileNotFoundError(f"required processed dataset file is missing: {path}")
    return path


def _read_processed_pickle(path: Path) -> dict[str, pd.DataFrame]:
    obj = pd.read_pickle(path)
    if not isinstance(obj, dict):
        raise ValueError(f"processed pickle must contain a dictionary: {path}")
    required = ["ungrouped_train_df", "ungrouped_test_df"]
    missing = [key for key in required if key not in obj]
    if missing:
        raise ValueError(f"{path} missing processed split keys: {', '.join(missing)}")
    return obj


def _require_columns(df: pd.DataFrame, columns: list[str], context: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{context} missing required column(s): {', '.join(missing)}")


def prepare_features_and_labels(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset: DatasetConfig,
    metadata_columns: list[str],
    train_sample_weights: pd.Series | None = None,
    train_sample_phases: pd.Series | None = None,
    test_sample_phases: pd.Series | None = None,
    train_sample_max_phases: pd.Series | None = None,
    test_sample_max_phases: pd.Series | None = None,
) -> DatasetSplit:
    label = dataset.label_column
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    if train_sample_weights is not None and len(train_sample_weights) != len(train_df):
        raise ValueError("training sample weights must match the training dataframe")
    if train_sample_phases is not None and len(train_sample_phases) != len(train_df):
        raise ValueError("training phases must match the training dataframe")
    if test_sample_phases is not None and len(test_sample_phases) != len(test_df):
        raise ValueError("test phases must match the test dataframe")
    if train_sample_max_phases is not None and len(train_sample_max_phases) != len(train_df):
        raise ValueError("training max phases must match the training dataframe")
    if test_sample_max_phases is not None and len(test_sample_max_phases) != len(test_df):
        raise ValueError("test max phases must match the test dataframe")
    _require_columns(train_df, [label], "training dataframe")
    _require_columns(test_df, [label], "test dataframe")

    y_train = train_df[label].reset_index(drop=True)
    y_test = test_df[label].reset_index(drop=True)
    train_flow_ids = train_df[dataset.flow_id_column].astype(str).reset_index(drop=True) if dataset.flow_id_column in train_df else None
    test_flow_ids = test_df[dataset.flow_id_column].astype(str).reset_index(drop=True) if dataset.flow_id_column in test_df else None
    drop_columns = [label] + [column for column in metadata_columns if column in train_df.columns]
    X_train = train_df.drop(columns=drop_columns, errors="ignore")
    X_test = test_df.drop(columns=drop_columns, errors="ignore").reindex(columns=X_train.columns)
    categorical_columns = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns
    for column in categorical_columns:
        train_values = X_train[column].astype("object")
        test_values = X_test[column].astype("object")
        categories = pd.unique(train_values.dropna())
        category_ids = {value: index for index, value in enumerate(categories)}
        X_train[column] = train_values.map(category_ids)
        encoded_test = test_values.map(category_ids)
        # Keep missing values invalid, but give previously unseen test categories
        # a stable sentinel instead of independently renumbering all categories.
        X_test[column] = encoded_test.where(test_values.isna() | encoded_test.notna(), -1)

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)
    train_good = ~X_train.isna().any(axis=1)
    test_good = ~X_test.isna().any(axis=1)
    removed_train = int((~train_good).sum())
    removed_test = int((~test_good).sum())
    if removed_train or removed_test:
        print(f"Removed invalid rows: train={removed_train}, test={removed_test}")

    return DatasetSplit(
        X_train=X_train.loc[train_good].reset_index(drop=True),
        y_train=y_train.loc[train_good].reset_index(drop=True),
        X_test=X_test.loc[test_good].reset_index(drop=True),
        y_test=y_test.loc[test_good].reset_index(drop=True),
        train_flow_ids=train_flow_ids.loc[train_good].reset_index(drop=True) if train_flow_ids is not None else None,
        test_flow_ids=test_flow_ids.loc[test_good].reset_index(drop=True) if test_flow_ids is not None else None,
        train_sample_weights=(
            train_sample_weights.reset_index(drop=True).loc[train_good].reset_index(drop=True)
            if train_sample_weights is not None
            else None
        ),
        train_sample_phases=(
            train_sample_phases.reset_index(drop=True).loc[train_good].reset_index(drop=True)
            if train_sample_phases is not None
            else None
        ),
        test_sample_phases=(
            test_sample_phases.reset_index(drop=True).loc[test_good].reset_index(drop=True)
            if test_sample_phases is not None
            else None
        ),
        train_sample_max_phases=(
            train_sample_max_phases.reset_index(drop=True).loc[train_good].reset_index(drop=True)
            if train_sample_max_phases is not None
            else None
        ),
        test_sample_max_phases=(
            test_sample_max_phases.reset_index(drop=True).loc[test_good].reset_index(drop=True)
            if test_sample_max_phases is not None
            else None
        ),
    )


def load_full_flow_dataset(dataset: DatasetConfig) -> DatasetSplit:
    processed = _read_processed_pickle(_dataset_file(dataset, dataset.full_flow_file))
    return prepare_features_and_labels(
        processed["ungrouped_train_df"],
        processed["ungrouped_test_df"],
        dataset,
        [dataset.flow_id_column, dataset.window_column, dataset.phase_column, dataset.packet_column],
    )


def load_partition_dataset(dataset: DatasetConfig, num_partitions: int) -> WindowDataset:
    filename = dataset.partition_file_pattern.format(num_partitions=num_partitions)
    processed = _read_processed_pickle(_dataset_file(dataset, filename))
    for key in ["ungrouped_train_df", "ungrouped_test_df"]:
        _require_columns(
            processed[key],
            [dataset.flow_id_column, dataset.window_column, dataset.label_column],
            f"{filename}:{key}",
        )
        frame = processed[key]
        if frame.duplicated([dataset.flow_id_column, dataset.window_column]).any():
            raise ValueError(f"{filename}:{key} contains duplicate flow/window snapshots")
        if (frame.groupby(dataset.flow_id_column)[dataset.label_column].nunique() > 1).any():
            raise ValueError(f"{filename}:{key} contains conflicting labels for a flow")
    return WindowDataset(processed["ungrouped_train_df"].copy(), processed["ungrouped_test_df"].copy())


def split_window_dataset(dataset: DatasetConfig, window_data: WindowDataset, windows: list[int]) -> DatasetSplit:
    train_df = window_data.train_df[window_data.train_df[dataset.window_column].isin(windows)].copy()
    test_df = window_data.test_df[window_data.test_df[dataset.window_column].isin(windows)].copy()
    return prepare_features_and_labels(
        train_df,
        test_df,
        dataset,
        [dataset.flow_id_column, dataset.window_column, dataset.phase_column, dataset.packet_column],
    )


def load_phase_dataset(dataset: DatasetConfig, phases: tuple[int, ...]) -> DatasetSplit:
    processed = _read_processed_pickle(_dataset_file(dataset, dataset.phase_file))
    phase_col = dataset.phase_column if dataset.phase_column in processed["ungrouped_train_df"] else dataset.window_column
    for key in ["ungrouped_train_df", "ungrouped_test_df"]:
        _require_columns(processed[key], [phase_col, dataset.flow_id_column, dataset.label_column], f"{dataset.phase_file}:{key}")
        missing = set(phases) - set(processed[key][phase_col].dropna().astype(int).unique())
        if missing:
            raise ValueError(f"{dataset.phase_file}:{key} lacks NetBeacon phases {sorted(missing)}")
        if processed[key].duplicated([dataset.flow_id_column, phase_col]).any():
            raise ValueError(f"{dataset.phase_file}:{key} contains duplicate flow/phase snapshots")
        if (processed[key].groupby(dataset.flow_id_column)[dataset.label_column].nunique() > 1).any():
            raise ValueError(f"{dataset.phase_file}:{key} contains conflicting labels for a flow")
    train_source = processed["ungrouped_train_df"]
    test_source = processed["ungrouped_test_df"]
    train_df = train_source[train_source[phase_col].isin(phases)].copy()
    test_df = test_source[test_source[phase_col].isin(phases)].copy()
    train_max = train_source.groupby(dataset.flow_id_column)[phase_col].max()
    test_max = test_source.groupby(dataset.flow_id_column)[phase_col].max()
    return prepare_features_and_labels(
        train_df,
        test_df,
        dataset,
        [dataset.flow_id_column, dataset.window_column, dataset.phase_column, dataset.packet_column],
        train_sample_phases=train_df[phase_col],
        test_sample_phases=test_df[phase_col],
        train_sample_max_phases=train_df[dataset.flow_id_column].map(train_max),
        test_sample_max_phases=test_df[dataset.flow_id_column].map(test_max),
    )


def load_adaflow_dataset(
    dataset: DatasetConfig,
    trigger_packet: int,
    phase_delta: int,
    num_dense_phases: int,
) -> tuple[DatasetSplit, tuple[int, ...]]:
    """Build packet-only and flow-only samples for AdaFlow Algorithm 1."""
    packet_data = _read_processed_pickle(_dataset_file(dataset, dataset.packet_file))
    phase_data = _read_processed_pickle(_dataset_file(dataset, dataset.phase_file))
    phase_col = dataset.phase_column if dataset.phase_column in phase_data["ungrouped_train_df"] else dataset.window_column
    for key in ["ungrouped_train_df", "ungrouped_test_df"]:
        _require_columns(phase_data[key], [phase_col, dataset.label_column], f"{dataset.phase_file}:{key}")
        _require_columns(
            packet_data[key], [dataset.packet_column, dataset.label_column],
            f"{dataset.packet_file}:{key}",
        )

    dense = {trigger_packet + index * phase_delta for index in range(num_dense_phases)}
    max_dense = max(dense)
    powers = {2**index for index in range(max_dense.bit_length()) if trigger_packet <= 2**index <= max_dense}
    requested_fl = dense | powers
    available = set()
    for key in ["ungrouped_train_df", "ungrouped_test_df"]:
        available.update(int(value) for value in phase_data[key][phase_col].dropna().unique())
    phases = tuple(sorted(requested_fl & available))
    if not phases:
        raise ValueError(f"none of the configured AdaFlow flow phases are present in {dataset.phase_file}")
    train_available = {
        int(value) for value in phase_data["ungrouped_train_df"][phase_col].dropna().unique()
    }
    if not requested_fl & train_available:
        raise ValueError(f"no configured AdaFlow flow phase is present in training data: {dataset.phase_file}")
    missing_dense = sorted(dense - available)
    if missing_dense:
        print(
            f"AdaFlow: {dataset.phase_file} lacks configured dense phases {missing_dense}; "
            f"evaluating available phases {list(phases)}."
        )

    metadata = {
        dataset.label_column, dataset.flow_id_column, dataset.window_column,
        dataset.phase_column, dataset.packet_column, "Packet ID",
    }
    missing_modality = -1.0e30

    def aggregate(key: str) -> pd.DataFrame:
        packet_df = packet_data[key]
        packet_df = packet_df[
            packet_df[dataset.packet_column].between(1, trigger_packet - 1)
        ].copy()
        packet_features = [column for column in packet_df if column not in metadata]
        packet_df = packet_df.rename(columns={column: f"pl::{column}" for column in packet_features})
        packet_df["__adaflow_phase"] = packet_df[dataset.packet_column]
        packet_df["__adaflow_weight"] = 1.0

        flow_df = phase_data[key][phase_data[key][phase_col].isin(phases)].copy()
        flow_features = [column for column in flow_df if column not in metadata]
        flow_df = flow_df.rename(columns={column: f"fl::{column}" for column in flow_features})
        flow_df["__adaflow_phase"] = flow_df[phase_col]
        flow_df["__adaflow_weight"] = flow_df[phase_col].map(
            lambda phase: max(1.0, trigger_packet * float(np.exp(float(phase) / trigger_packet - 1.0)))
        )

        # Phi marks only the modality absent from this sample. Genuine missing
        # source values remain NaN and are removed by prepare_features_and_labels.
        packet_df[[f"fl::{column}" for column in flow_features]] = missing_modality
        flow_df[[f"pl::{column}" for column in packet_features]] = missing_modality
        return pd.concat([packet_df, flow_df], ignore_index=True, sort=False)

    train_df = aggregate("ungrouped_train_df")
    test_df = aggregate("ungrouped_test_df")
    split = prepare_features_and_labels(
        train_df,
        test_df,
        dataset,
        [dataset.flow_id_column, dataset.window_column, dataset.phase_column,
         dataset.packet_column, "Packet ID", "__adaflow_phase", "__adaflow_weight"],
        train_sample_weights=train_df["__adaflow_weight"],
        train_sample_phases=train_df["__adaflow_phase"],
        test_sample_phases=test_df["__adaflow_phase"],
    )
    return split, phases


def load_packet_dataset(dataset: DatasetConfig, packet_index: int) -> DatasetSplit:
    processed = _read_processed_pickle(_dataset_file(dataset, dataset.packet_file))
    train_df = processed["ungrouped_train_df"].copy()
    test_df = processed["ungrouped_test_df"].copy()
    _require_columns(train_df, [dataset.packet_column], "packet training data")
    _require_columns(test_df, [dataset.packet_column], "packet test data")
    filtered_train = train_df[train_df[dataset.packet_column] == packet_index].copy()
    filtered_test = test_df[test_df[dataset.packet_column] == packet_index].copy()
    if filtered_train.empty or filtered_test.empty:
        raise ValueError(f"packet index {packet_index} must appear in both train and test data")
    train_df = filtered_train
    test_df = filtered_test
    return prepare_features_and_labels(
        train_df,
        test_df,
        dataset,
        [dataset.flow_id_column, dataset.window_column, dataset.phase_column, dataset.packet_column, "Packet ID"],
    )
