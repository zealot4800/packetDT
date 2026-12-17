"""SpliDT: official recursive trainer driven by a HyperMapper search.

The algorithm is pinned under vendor/splidt; the search scenario lives in the
dataset configuration and is upstream's original one. Cut layouts whose
prepared partition file is absent are rejected with a zero score instead of
trained. `SpliDT.run` performs the search and keeps the best feasible
candidate in results/<dataset>/splidt/:

    manifest.json                   search provenance and status
    selection.json                  the selected candidate
    best_model.pkl                  its trained partition tree
    selected_test_predictions.csv   its per-flow test predictions
    metrics.csv, class_metrics.csv  the standard evaluation outputs

`SpliDT.evaluate` re-evaluates that saved selection without searching again.
"""
from __future__ import annotations

import csv
import fcntl
import importlib.util
import io
import json
import pickle
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from box import Box

from .comparison import model_directory
from .config import ExperimentConfig
from .evaluation import (
    Architecture,
    ModelEvaluation,
    as_labels,
    metrics_row,
    save_class_metrics,
    write_metrics,
)
from .resources import estimate_splidt_resources
from .tree import calculate_weighted_f1
from .vendor.splidt import model, scenario, train, utils

SOURCE = "https://github.com/SpliDT-Decision-Trees/dse-and-training-framework"
COMMIT = "ecb000a116dce613f9b594645a0fbea6c7b8fd2d"
PARAMETERS = ("depth", "features_per_partition", "c1", "c2", "c3", "c4", "c5", "c6")
# Multi-partition counts the original c1-c6 cut space can produce.
UPSTREAM_PARTITION_COUNTS = (2, 3, 4, 5, 6, 7)
# The upstream trainer reads these column names directly.
ID_COLUMNS = ["Flow ID", "Window"]
LABEL = "Label"
SEARCH_OUTPUTS = ("manifest.json", "selection.json", "best_model.pkl",
                  "selected_test_predictions.csv", "class_metrics.csv", "metrics.csv",
                  "hypermapper_stderr.log")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Strict JSON that keeps numpy numbers numeric."""
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)
    Path(path).write_text(json.dumps(payload, indent=2, default=convert, allow_nan=False) + "\n")


def _write_csv(path: Path, records: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    pd.DataFrame(records).to_csv(temporary, index=False)
    temporary.replace(path)


def _partition_path(config: ExperimentConfig, num_partitions: int) -> Path:
    return config.dataset.directory / f"dataset_df_p{num_partitions}.pkl"


def upstream_settings(config: ExperimentConfig) -> Box:
    """Supply the trainer's upstream-shaped inputs from the shared configs."""
    if config.target.name.lower() != "tofino1":
        raise ValueError("SpliDT upstream config requires target tofino1")
    target = config.target
    return Box(dict(
        hypermapper=config.splidt.hypermapper,
        partition_counts=list(config.splidt.partition_counts),
        dataset=dict(path=str(config.dataset.directory.resolve().parent),
                     name=config.dataset.name, destination="."),
        switch_model=dict(use_tofino1=True, use_tofino2=False, tofino1=dict(
            feature_width=target.feature_width, node_id_width=target.node_id_width,
            num_ma_units=target.num_ma_units, bookkeeping_stages=target.bookkeeping_stages,
            iat_bookkeeping_stages=target.iat_bookkeeping_stages,
            resubmission_bits_per_pkt=target.resubmission_bits_per_pkt,
            resubmission_bw_Gbps=target.resubmission_bw_gbps))))


def search_signature(config: ExperimentConfig) -> dict[str, Any]:
    """Everything that determines a search; saved results are bound to it."""
    settings = upstream_settings(config)
    return dict(commit=COMMIT, scenario=settings.hypermapper.scenario.to_dict(),
                partition_counts=list(config.splidt.partition_counts),
                switch_model=settings.switch_model.to_dict())


def preflight(config: ExperimentConfig) -> None:
    """Fail before any previous result is replaced."""
    counts = config.splidt.partition_counts
    missing = [str(_partition_path(config, n)) for n in counts if not _partition_path(config, n).is_file()]
    if missing:
        raise FileNotFoundError(
            "SpliDT is missing configured partition files:\n  "
            + "\n  ".join(missing)
            + "\nList in splidt.partition_counts only the prepared partition files that exist. "
              "Existing results have not been replaced.")
    for n in counts:
        data = utils.read_processed_dataset(_partition_path(config, n))
        for key in ("ungrouped_train_df", "ungrouped_test_df"):
            frame = data[key]
            required = {*ID_COLUMNS, LABEL}
            if not required <= set(frame):
                raise ValueError(f"p{n}/{key} needs the upstream Flow ID, Window, Label columns")
            if set(frame.Window.unique()) != set(range(1, n + 1)):
                raise ValueError(f"p{n}/{key} does not contain windows 1 through {n}")
            if frame.duplicated(ID_COLUMNS).any():
                raise ValueError(f"p{n}/{key} contains duplicate flow/window rows")
            if (frame.groupby("Flow ID").Label.nunique() > 1).any():
                raise ValueError(f"p{n}/{key} contains conflicting labels for a flow")
            features = frame.drop(columns=list(required))
            if any(not pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
                raise ValueError(f"p{n}/{key} must have numeric upstream features; no category remapping is applied")
        if set(data["ungrouped_train_df"]["Flow ID"]) & set(data["ungrouped_test_df"]["Flow ID"]):
            raise ValueError(f"p{n} has overlapping training and test flow IDs")
    if importlib.util.find_spec("hypermapper") is None:
        raise ImportError("Install the project dependencies, including hypermapper==2.2.13")
    subprocess.run([sys.executable, "-c", "import hypermapper"], check=True,
                   stdout=subprocess.DEVNULL)


def _train_majority_label(data: dict[str, Any]) -> str:
    """Most common label among the valid root-window training rows."""
    train_df = data["ungrouped_train_df"]
    root = train_df[train_df["Window"] == 1]
    features = root.drop(columns=[*ID_COLUMNS, LABEL])
    valid = np.isfinite(features.to_numpy(dtype=float)).all(axis=1)
    return str(root.loc[valid, LABEL].mode().iloc[0])


def _selection_evaluation(config: ExperimentConfig, selection: dict[str, Any], features: list[str],
                          truth: Any, predictions: Any, data: dict[str, Any]) -> ModelEvaluation:
    """The common evaluation record of one selected search candidate."""
    resources = estimate_splidt_resources(
        config.target,
        int(selection["feature_limit"]),
        int(selection["reference_feature_entries"]),
        int(selection["tree_entries"]),
    )
    # Use the capacity attached to the selected search candidate, rather than
    # substituting the different generic baseline resource formula.
    resources.estimated_flow_capacity = int(selection["estimated_flow_capacity"])
    return ModelEvaluation(
        key=SpliDT.key, label=SpliDT.label,
        y_true=as_labels(truth), predictions=as_labels(predictions),
        train_majority_label=_train_majority_label(data),
        resources=resources, max_depth=int(selection["depth"]), num_features=len(features),
    )


def _evaluate_candidate(settings: Box, output: Path, parameters: list[str]):
    """Train and score one HyperMapper request in a worker process."""
    values = dict(zip(PARAMETERS, parameters))
    candidate = model.ModelConfig(max_depth=int(values["depth"]),
        features_per_partition=int(values["features_per_partition"]),
        **{name: float(values[name]) for name in PARAMETERS[2:]})
    count, parts = utils.cut_to_partitions(candidate.max_depth,
                                          [getattr(candidate, name) for name in PARAMETERS[2:]])
    started = time.monotonic()
    if count <= 1:
        # Same early rejection as upstream (not a SpliDT model).
        return candidate, None, [], [], parts, time.monotonic() - started, "single partition"
    if count not in settings.partition_counts:
        # Upstream always has p1-p7 data. A layout whose prepared file is absent
        # here gets the same zero score as upstream's single-partition rejection,
        # so the original search space stays intact and the optimizer avoids it.
        return candidate, None, [], [], parts, time.monotonic() - started, f"no p{count} data"
    # Persist only the selected model's artifacts, not a text log for every depth.
    metrics, root, truth, predictions = train.single_run_train_arbitrary_partitions(
        settings, str(output), candidate, write_run_log=False)
    return metrics, root, truth, predictions, parts, time.monotonic() - started, None


def _save_winner(config: ExperimentConfig, output: Path, record: dict[str, Any], root, truth, predictions) -> dict[str, Any]:
    """Replace the saved selection with a better candidate; return its selection record."""
    payload = dict(backend="official_splidt", root=root,
                   features=sorted(root.partition_features[0]))
    temporary = output / "best_model.pkl.tmp"
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle)
    temporary.replace(output / "best_model.pkl")
    data = utils.read_processed_dataset(_partition_path(config, len(record["partition_sizes"])))
    _write_csv(output / "selected_test_predictions.csv",
               dict(flow_id=[key for key, _ in data["grouped_test_df"]], label=truth, prediction=predictions))
    evaluation = _selection_evaluation(config, record, payload["features"], truth, predictions, data)
    weighted_f1 = calculate_weighted_f1(truth, predictions)
    save_class_metrics(output / "class_metrics.csv", truth, predictions)
    # The search ranks by upstream's macro F1 (labels: union of truth and
    # predictions), so the saved row reports the score that selected the model.
    write_metrics(output / "metrics.csv", [metrics_row(
        config, evaluation, macro_f1=record["search_macro_f1"], weighted_f1=weighted_f1)])
    return dict(status="running", selected_candidate=record["iteration"], refitted=False,
                test_macro_f1=record["search_macro_f1"], test_weighted_f1=weighted_f1, **record)


def _clear_search_outputs(output: Path) -> None:
    paths = [output / (name + suffix) for name in SEARCH_OUTPUTS for suffix in ("", ".tmp")]
    if any(path.is_dir() for path in paths):
        raise IsADirectoryError("A generated SpliDT output path is a directory")
    for path in paths:
        path.unlink(missing_ok=True)
    output.mkdir(parents=True, exist_ok=True)


def run_search(config: ExperimentConfig, output: Path) -> pd.DataFrame:
    """Run the HyperMapper search; one search per output directory at a time."""
    output = Path(output).resolve()
    settings = upstream_settings(config)
    preflight(config)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f".{output.name}.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"SpliDT search is already running for {output}") from exc
        return _run_search(config, output, settings)


def _run_search(config: ExperimentConfig, output: Path, settings: Box) -> pd.DataFrame:
    _clear_search_outputs(output)
    runtime = TemporaryDirectory(prefix="splidt-search-")
    runtime_path = Path(runtime.name)
    scenario_path, objectives = scenario.get_experiment_scenario(settings, str(runtime_path))
    raw_scenario = json.loads(Path(scenario_path).read_text())
    manifest = dict(source=SOURCE, commit=COMMIT, backend="official_splidt",
        optimizer="HyperMapper 2.2.13 client-server", dataset=config.dataset.name,
        target=config.target.name, seed=config.seed, tree_seed=42,
        optimizer_seed="upstream unseeded", score_metric="macro_f1",
        score_split="prepared_test_used_for_search", independent_test_score=False,
        macro_f1_labels="union of truth and predictions, matching upstream classification_report",
        search_signature=search_signature(config), status="running",
        partition_counts=list(config.splidt.partition_counts),
        missing_partition_counts=[n for n in UPSTREAM_PARTITION_COUNTS
                                  if n not in config.splidt.partition_counts],
        missing_partition_policy="layouts needing missing p{n} data score F1 0 and 0 flows, "
                                 "like upstream's single-partition rejection",
        selection="highest feasible search macro F1, capacity as tie-break; local artifact policy",
        dataset_scope="existing prepared numeric features and splits; no data regeneration")
    write_json(output / "manifest.json", manifest)
    missing = manifest["missing_partition_counts"]
    print(f"SpliDT: original HyperMapper search; trains partition counts {list(config.splidt.partition_counts)}"
          + (f", rejects layouts needing {missing} (no prepared data)" if missing else "")
          + "; prepared test split is used for search scoring", flush=True)
    started, records, best, selection, rejections = time.monotonic(), [], None, None, {}
    process = None
    try:
        with (runtime_path / "hypermapper_stderr.log").open("w") as errors:
            process = subprocess.Popen([sys.executable, "-m", "hypermapper.optimizer", scenario_path],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, text=True, bufsize=1)
            with ProcessPoolExecutor(max_workers=raw_scenario["evaluations_per_optimization_iteration"]) as executor:
                ended = False
                while True:
                    line = process.stdout.readline()
                    if not line:
                        break
                    if "End of HyperMapper" in line:
                        ended = True
                        break
                    if not line.startswith("Request "):
                        continue
                    count = int(line.split()[1])
                    header = next(csv.reader([process.stdout.readline().strip()]))
                    if len(header) != len(PARAMETERS) or set(header) != set(PARAMETERS):
                        raise RuntimeError(f"Unexpected HyperMapper parameter header: {header}")
                    requested = [next(csv.reader([process.stdout.readline().strip()])) for _ in range(count)]
                    parameters = [[dict(zip(header, row))[key] for key in PARAMETERS] for row in requested]
                    jobs = [executor.submit(_evaluate_candidate, settings, output, values) for values in parameters]
                    response = io.StringIO()
                    writer = csv.writer(response, lineterminator="\n")
                    writer.writerow(PARAMETERS + tuple(raw_scenario["optimization_objectives"])
                        + ((objectives.feasible and raw_scenario["feasible_output"]["name"],) if objectives.feasible else ()))
                    for values, job in zip(parameters, jobs):
                        metrics, root, truth, predictions, parts, seconds, rejected = job.result()
                        record = dict(iteration=len(records) + 1, depth=metrics.max_depth,
                            feature_limit=metrics.features_per_partition, partition_sizes=parts,
                            cuts=[getattr(metrics, name) for name in PARAMETERS[2:]],
                            search_macro_f1=metrics.f1_score,
                            search_weighted_f1=calculate_weighted_f1(truth, predictions),
                            estimated_flow_capacity=int(metrics.num_flows), estimated_feasible=metrics.feasible,
                            reference_feature_entries=metrics.feature_entries, tree_entries=metrics.table_entries,
                            training_seconds=seconds, rejected=rejected)
                        records.append(record)
                        if rejected:
                            rejections[rejected] = rejections.get(rejected, 0) + 1
                        rank = (metrics.f1_score, metrics.num_flows)
                        if metrics.feasible and (best is None or rank > best):
                            best = rank
                            selection = _save_winner(config, output, record, root, truth, predictions)
                        if selection is not None:
                            selection.update(completed_evaluations=len(records))
                            write_json(output / "selection.json", selection)
                        objectives_values = {"f1_score": -metrics.f1_score, "num_flows": -metrics.num_flows}
                        writer.writerow(values + [objectives_values[name] for name in raw_scenario["optimization_objectives"]]
                            + ([metrics.feasible] if objectives.feasible else []))
                        print(f"SpliDT evaluation {len(records)}: depth={metrics.max_depth}; partitions={parts}; "
                              f"search_macro_f1={metrics.f1_score:.6f}; flows={metrics.num_flows}"
                              + (f"; rejected ({rejected})" if rejected else ""), flush=True)
                    process.stdin.write(response.getvalue())
                    process.stdin.flush()
            process.stdin.close()
            code = process.wait()
            if code or not ended:
                raise RuntimeError(f"HyperMapper failed (exit {code}); see {output / 'hypermapper_stderr.log'}")
        manifest.update(status="complete", completed_evaluations=len(records),
                        elapsed_seconds=time.monotonic() - started)
        if selection is not None:
            selection.update(status="complete", completed_evaluations=len(records))
            write_json(output / "selection.json", selection)
        else:
            write_json(output / "selection.json", dict(status="no feasible candidate", completed_evaluations=len(records)))
    except BaseException:
        error_log = runtime_path / "hypermapper_stderr.log"
        if error_log.is_file():
            shutil.copy2(error_log, output / "hypermapper_stderr.log")
        manifest.update(status="failed", completed_evaluations=len(records),
                        elapsed_seconds=time.monotonic() - started)
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        manifest.update(rejected_evaluations=dict(sorted(rejections.items())))
        write_json(output / "manifest.json", manifest)
        runtime.cleanup()
    return pd.DataFrame(records)


class SpliDT(Architecture):
    key = "splidt"
    label = "SpliDT"

    def run(self, output_dir: Path | None = None) -> None:
        """Search for the best partitioned tree and save it."""
        run_search(self.config, output_dir or model_directory(self.config, self.key))

    def evaluate(self) -> ModelEvaluation:
        """Re-evaluate the saved search selection on the current prepared test data."""
        config = self.config
        directory = model_directory(config, self.key)
        required = ("manifest.json", "selection.json", "best_model.pkl", "selected_test_predictions.csv")
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Saved SpliDT search artifacts are missing from {directory}: {', '.join(missing)}; "
                "run splidt first"
            )
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("dataset") != config.dataset.name
                or manifest.get("target") != config.target.name
                or manifest.get("seed") != config.seed):
            raise ValueError(f"{directory} was searched with a different dataset, target, or seed")
        if manifest.get("search_signature") != search_signature(config):
            raise ValueError(f"{directory} used a different official SpliDT scenario; rerun splidt")
        if manifest.get("status") != "complete":
            raise ValueError(f"{directory} has not completed its HyperMapper search")
        selection = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
        if selection.get("status") != "complete":
            raise ValueError(f"{directory} has no feasible selected SpliDT model")
        if selection.get("completed_evaluations") != manifest.get("completed_evaluations"):
            raise ValueError(f"{directory} has not completed its configured search budget")
        with (directory / "best_model.pkl").open("rb") as handle:
            payload = pickle.load(handle)
        parts = selection["partition_sizes"]
        if not isinstance(payload, dict) or "root" not in payload or len(parts) < 2:
            raise ValueError(f"{directory / 'best_model.pkl'} is not a SpliDT search model")

        # Upstream inference on the original prepared test flows.
        data = utils.read_processed_dataset(_partition_path(config, len(parts)))
        features = data["ungrouped_train_df"].drop(columns=ID_COLUMNS).columns
        truth, predictions = model.WindowBasedDecisionTree(payload["root"]).evaluate_test_set(
            data["grouped_test_df"], features)
        saved = pd.read_csv(directory / "selected_test_predictions.csv")
        if (len(saved) != len(truth)
                or not np.array_equal(saved["label"].astype(str).to_numpy(), as_labels(truth))
                or not np.array_equal(saved["prediction"].astype(str).to_numpy(), as_labels(predictions))):
            raise ValueError("Saved SpliDT predictions disagree with the current prepared test data")
        return _selection_evaluation(config, selection, payload["features"], truth, predictions, data)
