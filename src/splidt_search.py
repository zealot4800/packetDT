"""Official SpliDT training and HyperMapper client/server integration.

Algorithm is pinned under vendor/splidt; scenarios live in configs/datasets.
Local adaptation covers paths, missing pandas group objects, and result storage.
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
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from box import Box

from .reference import COMMIT, SOURCE, write_json
from .resources import TargetProfile, estimate_splidt_resources
from .tree import (ModelResult, calculate_weighted_f1,
                   save_class_metrics, write_metrics_rows)
from .vendor.splidt import model, scenario, train, utils

PARAMETERS = ('depth', 'features_per_partition', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6')


def upstream_settings(config):
    if config.target.name.lower() != 'tofino1':
        raise ValueError('SpliDT upstream config requires target tofino1')
    target = config.target
    # Supply the trainer's upstream-shaped inputs from the shared configs.
    return Box(dict(
        hypermapper=config.splidt.hypermapper,
        partition_counts=list(config.splidt.partition_counts),
        dataset=dict(path=str(config.dataset.directory.resolve().parent),
                     name=config.dataset.name, destination='.'),
        switch_model=dict(use_tofino1=True, use_tofino2=False, tofino1=dict(
            feature_width=target.feature_width, node_id_width=target.node_id_width,
            num_ma_units=target.num_ma_units, bookkeeping_stages=target.bookkeeping_stages,
            iat_bookkeeping_stages=target.iat_bookkeeping_stages,
            resubmission_bits_per_pkt=target.resubmission_bits_per_pkt,
            resubmission_bw_Gbps=target.resubmission_bw_gbps))))


def search_signature(config):
    settings = upstream_settings(config)
    return dict(commit=COMMIT, scenario=settings.hypermapper.scenario.to_dict(),
                partition_counts=list(config.splidt.partition_counts),
                switch_model=settings.switch_model.to_dict())


def preflight(config, settings):
    counts = config.splidt.partition_counts
    missing = [str(config.dataset.directory / f'dataset_df_p{n}.pkl') for n in counts
               if not (config.dataset.directory / f'dataset_df_p{n}.pkl').is_file()]
    if missing:
        raise FileNotFoundError(
            'SpliDT is missing configured partition files:\n  '
            + '\n  '.join(missing)
            + '\nSet splidt.partition_counts and cut domains to match available prepared data. '
              'Existing results have not been replaced.')
    for n in counts:
        data = utils.read_processed_dataset(config.dataset.directory / f'dataset_df_p{n}.pkl')
        for key in ('ungrouped_train_df', 'ungrouped_test_df'):
            frame = data[key]
            required = {'Flow ID', 'Window', 'Label'}
            if not required <= set(frame):
                raise ValueError(f'p{n}/{key} needs the upstream Flow ID, Window, Label columns')
            if set(frame.Window.unique()) != set(range(1, n + 1)):
                raise ValueError(f'p{n}/{key} does not contain windows 1 through {n}')
            if frame.duplicated(['Flow ID', 'Window']).any():
                raise ValueError(f'p{n}/{key} contains duplicate flow/window rows')
            if (frame.groupby('Flow ID').Label.nunique() > 1).any():
                raise ValueError(f'p{n}/{key} contains conflicting labels for a flow')
            features = frame.drop(columns=list(required))
            if any(not pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
                raise ValueError(f'p{n}/{key} must have numeric upstream features; no category remapping is applied')
        if set(data['ungrouped_train_df']['Flow ID']) & set(data['ungrouped_test_df']['Flow ID']):
            raise ValueError(f'p{n} has overlapping training and test flow IDs')
    # Import before replacing results, so missing/incompatible dependencies fail safely.
    if importlib.util.find_spec('hypermapper') is None:
        raise ImportError('Install the project dependencies, including hypermapper==2.2.13')
    subprocess.run([sys.executable, '-c', 'import hypermapper'], check=True,
                   stdout=subprocess.DEVNULL)


def _evaluate(settings, output, parameters):
    values = dict(zip(PARAMETERS, parameters))
    candidate = model.ModelConfig(max_depth=int(values['depth']),
        features_per_partition=int(values['features_per_partition']),
        **{name: float(values[name]) for name in PARAMETERS[2:]})
    count, parts = utils.cut_to_partitions(candidate.max_depth,
                                          [getattr(candidate, name) for name in PARAMETERS[2:]])
    started = time.monotonic()
    if count <= 1:
        # Same early rejection as upstream (not a SpliDT model).
        return candidate, None, [], [], parts, time.monotonic() - started
    if count not in settings.partition_counts:
        raise ValueError(f'SpliDT candidate needs p{count}, outside configured partition_counts '
                         f'{list(settings.partition_counts)}. Adjust the cut parameter domains.')
    # Persist only the selected model's artifacts, not a text log for every depth.
    metrics, root, truth, predictions = train.single_run_train_arbitrary_partitions(
        settings, str(output), candidate, write_run_log=False)
    return metrics, root, truth, predictions, parts, time.monotonic() - started


def predict_saved(config, payload, parts):
    """Use upstream inference directly on the original prepared test flows."""
    data = utils.read_processed_dataset(config.dataset.directory / f'dataset_df_p{len(parts)}.pkl')
    features = data['ungrouped_train_df'].drop(columns=['Flow ID', 'Window']).columns
    truth, predictions = model.WindowBasedDecisionTree(payload['root']).evaluate_test_set(
        data['grouped_test_df'], features)
    return np.asarray(truth), np.asarray(predictions)


def _write_csv(path, records):
    temporary = path.with_name(path.name + '.tmp')
    pd.DataFrame(records).to_csv(temporary, index=False)
    temporary.replace(path)


def _prepare_search_output(output):
    names = {'manifest.json', 'scenario.json', 'checkpoints.json', 'configurations.csv',
             'pareto.csv', 'search_progress.csv', 'selection.json', 'best_model.pkl',
             'software_export.json', 'validation_predictions.csv', 'selected_test_predictions.csv',
             'class_metrics.csv', 'metrics.csv', 'output_samples.csv', 'hypermapper_log.log',
             'hypermapper_stderr.log'}
    paths = [output / (name + suffix) for name in names for suffix in ('', '.tmp')]
    if output.exists():
        paths += list(output.glob('results-d*.txt'))
    if any(path.is_dir() for path in paths):
        raise IsADirectoryError('A generated SpliDT output path is a directory')
    for path in paths:
        path.unlink(missing_ok=True)
    output.mkdir(parents=True, exist_ok=True)


def _save_winner(config, output, record, root, truth, predictions):
    payload = dict(backend='official_splidt', root=root,
                   features=sorted(root.partition_features[0]))
    temporary = output / 'best_model.pkl.tmp'
    with temporary.open('wb') as handle:
        pickle.dump(payload, handle)
    temporary.replace(output / 'best_model.pkl')
    data = utils.read_processed_dataset(config.dataset.directory / f'dataset_df_p{len(record["partition_sizes"])}.pkl')
    ids = [key for key, _ in data['grouped_test_df']]
    _write_csv(output / 'selected_test_predictions.csv',
               dict(flow_id=ids, label=truth, prediction=predictions))
    save_class_metrics(output / 'class_metrics.csv', truth, predictions)
    resources = estimate_splidt_resources(TargetProfile.from_config(config.target),
        record['feature_limit'], record['reference_feature_entries'], record['tree_entries'])
    resources.estimated_flow_capacity = record['estimated_flow_capacity']
    result = ModelResult.from_resources(model='SpliDT', dataset=config.dataset.name,
        target=config.target.name, seed=42, macro_f1=record['search_macro_f1'],
        weighted_f1=calculate_weighted_f1(truth, predictions), max_depth=record['depth'],
        num_features=len(payload['features']), test_samples=len(truth),
        num_partitions=len(record['partition_sizes']), resources=resources)
    write_metrics_rows(output / 'metrics.csv', [dict(result.metrics_row(),
        scope='evaluation', score_split='prepared_test_used_for_search')], replace_scope='evaluation')
    return dict(status='running', selected_candidate=record['iteration'], refitted=False,
                test_macro_f1=result.macro_f1, test_weighted_f1=result.weighted_f1, **record)


def run_search(config, output):
    output = Path(output).resolve()
    settings = upstream_settings(config)
    preflight(config, settings)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f'.{output.name}.lock').open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'SpliDT search is already running for {output}') from exc
        return _run_search(config, output, settings)


def _run_search(config, output, settings):
    _prepare_search_output(output)
    runtime = TemporaryDirectory(prefix='splidt-search-')
    runtime_path = Path(runtime.name)
    scenario_path, objectives = scenario.get_experiment_scenario(settings, str(runtime_path))
    raw_scenario = json.loads(Path(scenario_path).read_text())
    signature = search_signature(config)
    manifest = dict(source=SOURCE, commit=COMMIT, backend='official_splidt',
        optimizer='HyperMapper 2.2.13 client-server', dataset=config.dataset.name,
        target=config.target.name, seed=config.seed, tree_seed=42,
        optimizer_seed='upstream unseeded', score_metric='macro_f1',
        score_split='prepared_test_used_for_search', independent_test_score=False,
        macro_f1_labels='union of truth and predictions, matching upstream classification_report',
        search_signature=signature, status='running',
        partition_counts=list(config.splidt.partition_counts),
        selection='highest feasible search macro F1, capacity as tie-break; local artifact policy',
        dataset_scope='existing prepared numeric features and splits; no data regeneration')
    write_json(output / 'manifest.json', manifest)
    print(f'SpliDT: HyperMapper search over partition counts {list(config.splidt.partition_counts)}; '
          'prepared test split is used for search scoring', flush=True)
    started, records, best, selection = time.monotonic(), [], None, None
    process = None
    try:
        with (runtime_path / 'hypermapper_stderr.log').open('w') as errors:
            process = subprocess.Popen([sys.executable, '-m', 'hypermapper.optimizer', scenario_path],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, text=True, bufsize=1)
            with ProcessPoolExecutor(max_workers=raw_scenario['evaluations_per_optimization_iteration']) as executor:
                ended = False
                while True:
                    line = process.stdout.readline()
                    if not line:
                        break
                    if 'End of HyperMapper' in line:
                        ended = True
                        break
                    if not line.startswith('Request '):
                        continue
                    count = int(line.split()[1])
                    header = next(csv.reader([process.stdout.readline().strip()]))
                    if len(header) != len(PARAMETERS) or set(header) != set(PARAMETERS):
                        raise RuntimeError(f'Unexpected HyperMapper parameter header: {header}')
                    requested = [next(csv.reader([process.stdout.readline().strip()])) for _ in range(count)]
                    parameters = [[dict(zip(header, row))[key] for key in PARAMETERS] for row in requested]
                    jobs = [executor.submit(_evaluate, settings, output, values) for values in parameters]
                    response = io.StringIO()
                    writer = csv.writer(response, lineterminator='\n')
                    writer.writerow(PARAMETERS + tuple(raw_scenario['optimization_objectives'])
                        + ((objectives.feasible and raw_scenario['feasible_output']['name'],) if objectives.feasible else ()))
                    for values, job in zip(parameters, jobs):
                        metrics, root, truth, predictions, parts, seconds = job.result()
                        record = dict(iteration=len(records) + 1, depth=metrics.max_depth,
                            feature_limit=metrics.features_per_partition, partition_sizes=parts,
                            cuts=[getattr(metrics, name) for name in PARAMETERS[2:]],
                            search_macro_f1=metrics.f1_score,
                            search_weighted_f1=calculate_weighted_f1(truth, predictions) if truth else 0.,
                            estimated_flow_capacity=int(metrics.num_flows), estimated_feasible=metrics.feasible,
                            reference_feature_entries=metrics.feature_entries, tree_entries=metrics.table_entries,
                            training_seconds=seconds)
                        records.append(record)
                        rank = (metrics.f1_score, metrics.num_flows)
                        if metrics.feasible and (best is None or rank > best):
                            best = rank
                            selection = _save_winner(config, output, record, root, truth, predictions)
                        if selection is not None:
                            selection.update(completed_evaluations=len(records))
                            write_json(output / 'selection.json', selection)
                        objectives_values = {'f1_score': -metrics.f1_score, 'num_flows': -metrics.num_flows}
                        writer.writerow(values + [objectives_values[name] for name in raw_scenario['optimization_objectives']]
                            + ([metrics.feasible] if objectives.feasible else []))
                        print(f'SpliDT evaluation {len(records)}: depth={metrics.max_depth}; partitions={parts}; '
                              f'search_macro_f1={metrics.f1_score:.6f}; flows={metrics.num_flows}', flush=True)
                    process.stdin.write(response.getvalue())
                    process.stdin.flush()
            process.stdin.close()
            code = process.wait()
            if code or not ended:
                raise RuntimeError(f'HyperMapper failed (exit {code}); see {output / "hypermapper_stderr.log"}')
        manifest.update(status='complete', completed_evaluations=len(records),
                        elapsed_seconds=time.monotonic() - started)
        if selection is not None:
            selection.update(status='complete', completed_evaluations=len(records))
            write_json(output / 'selection.json', selection)
        else:
            write_json(output / 'selection.json', dict(status='no feasible candidate', completed_evaluations=len(records)))
    except BaseException:
        error_log = runtime_path / 'hypermapper_stderr.log'
        if error_log.is_file():
            shutil.copy2(error_log, output / 'hypermapper_stderr.log')
        manifest.update(status='failed', completed_evaluations=len(records),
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
        write_json(output / 'manifest.json', manifest)
        runtime.cleanup()
    return pd.DataFrame(records)
