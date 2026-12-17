"""Prepared-dataset loading and the preprocessing shared by every architecture.

Each prepared pickle holds a training and a test dataframe. A loader selects
the rows one architecture consumes and hands them to `prepare_split`, which
is the only place features, labels and identifiers are separated, categorical
values are encoded and invalid rows are removed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import AdaFlowConfig, DatasetConfig

SPLIT_KEYS = ("ungrouped_train_df", "ungrouped_test_df")
# AdaFlow's phi: marks the modality (packet or flow features) a sample lacks.
MISSING_MODALITY = -1.0e30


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


def read_prepared(dataset: DatasetConfig, filename: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the (train, test) dataframes of one prepared pickle."""
    path = dataset.directory / filename
    if not path.exists():
        raise FileNotFoundError(f"required processed dataset file is missing: {path}")
    processed = pd.read_pickle(path)
    if not isinstance(processed, dict):
        raise ValueError(f"processed pickle must contain a dictionary: {path}")
    missing = [key for key in SPLIT_KEYS if key not in processed]
    if missing:
        raise ValueError(f"{path} missing processed split keys: {', '.join(missing)}")
    return processed[SPLIT_KEYS[0]], processed[SPLIT_KEYS[1]]


def _require_columns(df: pd.DataFrame, columns: list[str], context: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{context} missing required column(s): {', '.join(missing)}")


def _require_flow_snapshots(df: pd.DataFrame, dataset: DatasetConfig, time_column: str,
                            unit: str, context: str) -> None:
    """Every flow has one row per window/phase and a single label."""
    _require_columns(df, [time_column, dataset.flow_id_column, dataset.label_column], context)
    if df.duplicated([dataset.flow_id_column, time_column]).any():
        raise ValueError(f"{context} contains duplicate flow/{unit} snapshots")
    if (df.groupby(dataset.flow_id_column)[dataset.label_column].nunique() > 1).any():
        raise ValueError(f"{context} contains conflicting labels for a flow")


def _encode_categoricals(X_train: pd.DataFrame, X_test: pd.DataFrame) -> None:
    """Number categories in order of first training appearance, in place."""
    for column in X_train.select_dtypes(include=["object", "category", "string"]).columns:
        train_values = X_train[column].astype("object")
        test_values = X_test[column].astype("object")
        category_ids = {value: index for index, value in enumerate(pd.unique(train_values.dropna()))}
        X_train[column] = train_values.map(category_ids)
        encoded_test = test_values.map(category_ids)
        # Keep missing values invalid, but give previously unseen test categories
        # a stable sentinel instead of independently renumbering all categories.
        X_test[column] = encoded_test.where(test_values.isna() | encoded_test.notna(), -1)


def prepare_split(train_df: pd.DataFrame, test_df: pd.DataFrame, dataset: DatasetConfig,
                  **aligned: pd.Series) -> DatasetSplit:
    """Turn selected rows into model inputs.

    `aligned` holds per-row series named after `DatasetSplit` fields
    (`train_sample_weights`, `test_sample_phases`, ...); each is filtered
    together with the dataframe it is aligned with.
    """
    label = dataset.label_column
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    _require_columns(train_df, [label], "training dataframe")
    _require_columns(test_df, [label], "test dataframe")
    for name, series in aligned.items():
        if len(series) != len(train_df if name.startswith("train_") else test_df):
            raise ValueError(f"{name} must match its dataframe")

    dropped = [label, *dataset.metadata_columns]
    X_train = train_df.drop(columns=dropped, errors="ignore")
    X_test = test_df.reindex(columns=X_train.columns)
    _encode_categoricals(X_train, X_test)

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)
    valid = {"train": ~X_train.isna().any(axis=1), "test": ~X_test.isna().any(axis=1)}
    removed = {name: int((~mask).sum()) for name, mask in valid.items()}
    if any(removed.values()):
        print(f"Removed invalid rows: train={removed['train']}, test={removed['test']}")

    def keep(values: pd.DataFrame | pd.Series, part: str) -> pd.DataFrame | pd.Series:
        return values.reset_index(drop=True).loc[valid[part]].reset_index(drop=True)

    def flow_ids(df: pd.DataFrame, part: str) -> pd.Series | None:
        if dataset.flow_id_column not in df:
            return None
        return keep(df[dataset.flow_id_column].astype(str), part)

    return DatasetSplit(
        X_train=keep(X_train, "train"),
        y_train=keep(train_df[label], "train"),
        X_test=keep(X_test, "test"),
        y_test=keep(test_df[label], "test"),
        train_flow_ids=flow_ids(train_df, "train"),
        test_flow_ids=flow_ids(test_df, "test"),
        **{name: keep(series, name.split("_", 1)[0]) for name, series in aligned.items()},
    )


def load_full_flow_dataset(dataset: DatasetConfig) -> DatasetSplit:
    """One row per completed flow (LEO, PacketDT)."""
    return prepare_split(*read_prepared(dataset, dataset.full_flow_file), dataset)


def load_packet_dataset(dataset: DatasetConfig, packet_index: int) -> DatasetSplit:
    """The `packet_index`-th packet of every flow (IIsy)."""
    train_df, test_df = read_prepared(dataset, dataset.packet_file)
    _require_columns(train_df, [dataset.packet_column], "packet training data")
    _require_columns(test_df, [dataset.packet_column], "packet test data")
    train_df = train_df[train_df[dataset.packet_column] == packet_index]
    test_df = test_df[test_df[dataset.packet_column] == packet_index]
    if train_df.empty or test_df.empty:
        raise ValueError(f"packet index {packet_index} must appear in both train and test data")
    return prepare_split(train_df, test_df, dataset)


def _phase_column(dataset: DatasetConfig, df: pd.DataFrame) -> str:
    return dataset.phase_column if dataset.phase_column in df else dataset.window_column


def load_phase_dataset(dataset: DatasetConfig, phases: tuple[int, ...]) -> DatasetSplit:
    """Flow snapshots at the given packet-count phases (NetBeacon)."""
    train_source, test_source = read_prepared(dataset, dataset.phase_file)
    phase_col = _phase_column(dataset, train_source)
    for key, source in zip(SPLIT_KEYS, (train_source, test_source)):
        context = f"{dataset.phase_file}:{key}"
        _require_columns(source, [phase_col, dataset.flow_id_column, dataset.label_column], context)
        missing = set(phases) - set(source[phase_col].dropna().astype(int).unique())
        if missing:
            raise ValueError(f"{context} lacks NetBeacon phases {sorted(missing)}")
        _require_flow_snapshots(source, dataset, phase_col, "phase", context)
    train_df = train_source[train_source[phase_col].isin(phases)]
    test_df = test_source[test_source[phase_col].isin(phases)]
    longest_phase = train_source.groupby(dataset.flow_id_column)[phase_col].max()
    return prepare_split(
        train_df, test_df, dataset,
        train_sample_phases=train_df[phase_col],
        test_sample_phases=test_df[phase_col],
        train_sample_max_phases=train_df[dataset.flow_id_column].map(longest_phase),
    )


def load_adaflow_dataset(dataset: DatasetConfig, settings: AdaFlowConfig) -> tuple[DatasetSplit, tuple[int, ...]]:
    """Build packet-only and flow-only samples for AdaFlow Algorithm 1.

    Returns the split and the flow-level phases that were available.
    """
    packet_data = read_prepared(dataset, dataset.packet_file)
    phase_data = read_prepared(dataset, dataset.phase_file)
    phase_col = _phase_column(dataset, phase_data[0])
    for key, packet_df, phase_df in zip(SPLIT_KEYS, packet_data, phase_data):
        _require_columns(phase_df, [phase_col, dataset.label_column], f"{dataset.phase_file}:{key}")
        _require_columns(packet_df, [dataset.packet_column, dataset.label_column],
                         f"{dataset.packet_file}:{key}")

    trigger = settings.trigger_packet
    dense = settings.dense_phases
    largest = max(dense)
    powers = {2**index for index in range(largest.bit_length()) if trigger <= 2**index <= largest}
    requested = dense | powers
    train_available, test_available = (
        {int(value) for value in phase_df[phase_col].dropna().unique()} for phase_df in phase_data
    )
    available = train_available | test_available
    phases = tuple(sorted(requested & available))
    if not phases:
        raise ValueError(f"none of the configured AdaFlow flow phases are present in {dataset.phase_file}")
    if not requested & train_available:
        raise ValueError(f"no configured AdaFlow flow phase is present in training data: {dataset.phase_file}")
    missing_dense = sorted(dense - available)
    if missing_dense:
        print(
            f"AdaFlow: {dataset.phase_file} lacks configured dense phases {missing_dense}; "
            f"evaluating available phases {list(phases)}."
        )

    metadata = {dataset.label_column, *dataset.metadata_columns}

    def aggregate(packet_df: pd.DataFrame, phase_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        packet_df = packet_df[packet_df[dataset.packet_column].between(1, trigger - 1)].copy()
        packet_features = [column for column in packet_df if column not in metadata]
        packet_df = packet_df.rename(columns={column: f"pl::{column}" for column in packet_features})
        packet_df["__phase"] = packet_df[dataset.packet_column]
        packet_df["__weight"] = 1.0

        flow_df = phase_df[phase_df[phase_col].isin(phases)].copy()
        flow_features = [column for column in flow_df if column not in metadata]
        flow_df = flow_df.rename(columns={column: f"fl::{column}" for column in flow_features})
        flow_df["__phase"] = flow_df[phase_col]
        flow_df["__weight"] = flow_df[phase_col].map(
            lambda phase: max(1.0, trigger * float(np.exp(float(phase) / trigger - 1.0)))
        )

        # Phi marks only the modality absent from this sample. Genuine missing
        # source values remain NaN and are removed by prepare_split.
        packet_df[[f"fl::{column}" for column in flow_features]] = MISSING_MODALITY
        flow_df[[f"pl::{column}" for column in packet_features]] = MISSING_MODALITY
        samples = pd.concat([packet_df, flow_df], ignore_index=True, sort=False)
        return samples, samples.pop("__phase"), samples.pop("__weight")

    train_df, train_phases, train_weights = aggregate(packet_data[0], phase_data[0])
    test_df, test_phases, _ = aggregate(packet_data[1], phase_data[1])
    split = prepare_split(
        train_df, test_df, dataset,
        train_sample_weights=train_weights,
        train_sample_phases=train_phases,
        test_sample_phases=test_phases,
    )
    return split, phases
