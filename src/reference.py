"""Baseline training, capacity estimates and software model export.

Run: python -m src.reference --help. No switch backend is invoked.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from .config import load_experiment_config
from .data import load_full_flow_dataset, load_phase_dataset
from .leo import fit_leo_tree
from .leo_runtime import LeoProgram
from .netbeacon_mapping import NetBeaconTreeProgram
from .tree import calculate_macro_f1, calculate_weighted_f1, save_class_metrics, serialize_tree
from . import reference_resources as sw
from .netbeacon_tcam_rules import get_class_flow

SOURCE = 'https://github.com/SpliDT-Decision-Trees/dse-and-training-framework'
COMMIT = 'ecb000a116dce613f9b594645a0fbea6c7b8fd2d'


def write_json(path, payload):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)
    Path(path).write_text(json.dumps(payload, indent=2, default=convert, allow_nan=False) + '\n')


def fit(X, y, depth, features, leaves, seed):
    def tree():
        return DecisionTreeClassifier(max_depth=depth, max_leaf_nodes=leaves,
                                      random_state=seed, criterion='entropy', class_weight='balanced')
    selector = tree().fit(X, y)
    ranked = pd.DataFrame({'feature': X.columns, 'importance': selector.feature_importances_})
    selected = ranked.sort_values('importance', ascending=False).head(features).feature.tolist()
    return tree().fit(X[selected], y), selected


def _sklearn_left(value, threshold):
    """Compare a float32 input against sklearn's float64 tree threshold."""
    return float(np.float32(value)) <= float(threshold)


def exported_predict(tree, X):
    """Interpret the JSON tree using sklearn's float32 input semantics."""
    nodes = tree['nodes']
    values = X[tree['features']].to_numpy(dtype=np.float32)
    positions = {name: i for i, name in enumerate(tree['features'])}
    out = []
    for row in values:
        node = nodes[0]
        while not node['is_leaf']:
            key = 'left_child' if _sklearn_left(row[positions[node['feature']]], node['threshold']) else 'right_child'
            node = nodes[node[key]]
        out.append(node['prediction'])
    return np.asarray(out)


def tree_export(model, features, X):
    result = serialize_tree(model, features)
    # Round-trip the actual portable representation before checking it.
    result = json.loads(json.dumps(result))
    if not np.array_equal(exported_predict(result, X), model.predict(X[features]).astype(str)):
        raise AssertionError('exported tree predictions differ from sklearn')
    result['verified_samples'] = len(X)
    return result


def rule_counts(model):
    """Retain upstream integer encoding for resource accounting only."""
    if model.tree_.node_count == 1:
        return 0, 1, 0
    mask = np.zeros(model.tree_.node_count, dtype=bool)
    stack = [0]
    while stack:
        node = stack.pop()
        mask[node] = True
        if model.tree_.children_left[node] != model.tree_.children_right[node]:
            stack.extend([int(model.tree_.children_left[node]), int(model.tree_.children_right[node])])
    ft, tt = get_class_flow(model.tree_, mask)
    return len(ft), len(tt), sum(len(rows) for rows in ft.values())


def capacity(k, feature_entries, tree_entries, iat, partitions=1):
    # Same Tofino1 formulas and constants as the pinned artifact.
    allocated_f = sw.calculate_allocated_tcam_entries(feature_entries, 32)
    allocated_t = sw.calculate_allocated_tcam_entries(tree_entries, 32 * k)
    stages = sw.tcam_entries_to_stages(allocated_f, 16 + 32 * k)
    stages += sw.tcam_entries_to_stages(allocated_t, 16 + 32 * k)
    slots = k + int(iat) + int(partitions > 1)
    flows = int(sw.stages_to_registers(slots, 12 - stages))
    traffic = round(partitions * flows * 48 / 1e9, 3) if partitions > 1 else 0
    feasible = flows > 0 and traffic <= 10 and stages < 12
    return dict(estimated_flow_capacity=flows if feasible else 0,
                estimated_feasible=feasible, table_stages=stages,
                feature_slots=slots, resubmission_gbps=traffic)


def train_netbeacon(config, depth, k):
    phases = (2, 4, 8, 32, 256, 512, 2048)
    split = load_phase_dataset(config.dataset, phases)
    train_phase = split.train_sample_phases.to_numpy()
    mask = train_phase == phases[-1]
    final, features = fit(split.X_train.loc[mask], split.y_train.loc[mask], depth, k,
                          min(2 ** depth, 512), config.seed)
    models, trees, programs = {}, {}, {}
    proposal = np.empty(len(split.y_test), dtype=object)
    confidence = np.zeros(len(split.y_test))
    counts = np.zeros(3, dtype=int)
    for phase in phases:
        train = train_phase == phase
        test = split.test_sample_phases.to_numpy() == phase
        model = final if phase == phases[-1] else DecisionTreeClassifier(
            random_state=config.seed, max_depth=depth, max_leaf_nodes=min(2 ** depth, 512),
            criterion='entropy', class_weight='balanced').fit(split.X_train.loc[train, features], split.y_train.loc[train])
        X = split.X_test.loc[test, features]
        program = NetBeaconTreeProgram.compile(model, features, phase)
        labels, probs = program.predict_with_confidence(X)
        if not np.array_equal(labels, model.predict(X)):
            raise AssertionError('NetBeacon mapping mismatch')
        proposal[test], confidence[test] = labels, probs
        models[phase] = model
        trees[str(phase)] = tree_export(model, features, X)
        programs[str(phase)] = asdict(program)
        counts += rule_counts(model)
    truth, predictions, ids = [], [], []
    p = split.test_sample_phases.to_numpy()
    for flow, indices in split.test_flow_ids.groupby(split.test_flow_ids, sort=False).indices.items():
        order = indices[np.argsort(p[indices])]
        chosen = order[-1]
        for row in order:
            if p[row] != phases[-1] and confidence[row] >= .8:
                chosen = row
                break
        ids.append(flow)
        truth.append(split.y_test.iloc[chosen])
        predictions.append(proposal[chosen])
    resources = capacity(k, int(counts[0]), int(counts[1]), any('IAT' in f for f in features))
    return dict(models=models, features=features), dict(
        architecture='NetBeacon', trees=trees, range_mark_programs=programs,
        phases=list(phases), confidence_threshold=.8,
        inference='first confident observed phase; otherwise last observed phase; no length gate'), resources, ids, truth, predictions, counts


def train_leo(config, depth, k):
    split = load_full_flow_dataset(config.dataset)
    leaves = 2 ** depth if depth <= 13 else {14: 6144, 15: 3072, 16: 2048}.get(depth, 1024)
    settings = replace(config.leo, max_depth=depth, max_features=k, max_leaves=leaves)
    model, features = fit_leo_tree(split, settings, config.seed)
    program = LeoProgram.compile(model, features, 3)
    pred = program.predict(split.X_test)
    if not np.array_equal(pred, model.predict(split.X_test[features])):
        raise AssertionError('LEO flattened program mismatch')
    slots = min(k, model.tree_.node_count) + int(any('IAT' in f for f in features))
    entries, flows = sw.get_leo_capacity(depth, slots)
    feasible = slots <= 7 and flows > 0
    resources = dict(estimated_flow_capacity=int(flows) if feasible else 0,
                     estimated_feasible=feasible, feature_slots=slots, allocated_tcam_entries=entries)
    exported = dict(architecture='LEO', tree=tree_export(model, features, split.X_test),
                    flattened_program=asdict(program), model_banks=2,
                    capacity_model='upstream static estimator; update-bank overhead not added')
    return dict(model=model, features=features), exported, resources, split.test_flow_ids.tolist(), split.y_test.tolist(), pred.tolist(), (0, entries, 0)



def run(config, output, methods, depths=None, features=None):
    if config.target.name.lower() != 'tofino1':
        raise ValueError('The pinned reference capacity estimators support Tofino1 only')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'manifest.json', dict(source=SOURCE, commit=COMMIT, seed=config.seed,
        dataset=config.dataset.name, methods=methods, depth_override=depths, feature_override=features,
        scope='accuracy versus estimated capacity, not offered-load measurement',
        estimator_version='2: consistent LEO layout selection; other artifact formulas retained',
        deployment='software exports only', feature_mode='architecture-specific',
        limitations=['Pareto selection uses evaluation scores, matching artifact; not an unbiased final validation',
                      'Pinned resource estimator quirks are documented in ARCHITECTURE_AUDIT.md',
                      'Floating-point software rules are validated; integer switch encodings are not exported']))
    records = []
    for method in methods:
        ds = depths or {'netbeacon': [3,5,7,9,10,13,15], 'leo': list(range(3,12))}[method]
        ks = features or {'netbeacon': list(range(1,7)), 'leo': list(range(1,8))}[method]
        for depth in ds:
            for k in ks:
                name = f'{method}/d{depth}_f{k}'
                folder = output / name
                if folder.exists():
                    raise FileExistsError(f'Refusing to overwrite a previous run: {folder}')
                print(f'Training {config.dataset.name} {name}', flush=True)
                result = {'leo': train_leo, 'netbeacon': train_netbeacon}[method](config, depth, k)
                model, exported, resources, ids, truth, pred, counts = result
                score = calculate_macro_f1(pd.Series(truth), np.asarray(pred))
                record = dict(method=method, configuration=name, depth=depth, feature_limit=k,
                              macro_f1=score, weighted_f1=calculate_weighted_f1(truth, pred),
                              test_flows=len(truth), reference_feature_entries=int(counts[0]),
                              tree_entries=int(counts[1]), actual_feature_encoding_rules=int(counts[2]), **resources)
                records.append(record)
                pd.DataFrame(records).to_csv(output / 'configurations.csv', index=False)
                print(f'  F1={score:.4f}, estimated capacity={resources["estimated_flow_capacity"]}', flush=True)
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / 'model.pkl').open('wb') as handle:
                    pickle.dump(model, handle)
                save_class_metrics(folder / 'class_metrics.csv', truth, pred)
                write_json(folder / 'software_export.json', exported)
                write_json(folder / 'features.json', {'selected': model['features']})
                pd.DataFrame({'flow_id': ids, 'label': truth, 'prediction': pred}).to_csv(folder / 'predictions.csv', index=False)
                write_json(folder / 'metrics.json', record)
    table = pd.DataFrame(records)
    frontier = []
    for method, group in table[table.estimated_feasible].groupby('method'):
        for index, row in group.iterrows():
            dominates = (group.macro_f1 >= row.macro_f1) & (group.estimated_flow_capacity >= row.estimated_flow_capacity)
            strict = (group.macro_f1 > row.macro_f1) | (group.estimated_flow_capacity > row.estimated_flow_capacity)
            if not (dominates & strict).any():
                frontier.append(index)
    table.loc[frontier].to_csv(output / 'pareto.csv', index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/datasets/cic_ids_2017.yaml')
    parser.add_argument('--output', required=True)
    parser.add_argument('--methods', nargs='+', choices=['netbeacon','leo'], default=['netbeacon','leo'])
    parser.add_argument('--depths', nargs='+', type=int)
    parser.add_argument('--features', nargs='+', type=int)
    args = parser.parse_args()
    if args.depths and any(d < 1 or d > 20 for d in args.depths):
        parser.error('depths must be between 1 and 20')
    if args.features and any(k < 1 or k > 7 for k in args.features):
        parser.error('feature limits must be between 1 and 7')
    run(load_experiment_config(args.config), args.output, args.methods, args.depths, args.features)


if __name__ == '__main__':
    main()
