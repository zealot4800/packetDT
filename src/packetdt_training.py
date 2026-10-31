"""Cost-sensitive supervised tree selection on a training-only holdout."""
from __future__ import annotations

import time
from itertools import chain, product

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .tree import calculate_macro_f1


def class_sample_weights(labels, power, class_costs):
    """Normalize fitting-only inverse-frequency costs to mean sample weight one.

    Raw cost for class c is (N / (K * count[c])) ** power * class_costs[c].
    Costs default to one. No validation or test frequencies enter the weights.
    """
    counts = labels.value_counts()
    names = [str(label) for label in counts.index]
    if len(names) != len(set(names)):
        raise ValueError('PacketDT class labels must have unique string representations')
    unknown = set(class_costs) - set(names)
    if unknown:
        raise ValueError(f'packetdt.class_costs names absent from fitting labels: {sorted(unknown)}')
    per_class = {label: (len(labels) / (len(counts) * int(count))) ** power
                 * class_costs.get(str(label), 1.0) for label, count in counts.items()}
    weights = labels.map(per_class).to_numpy(dtype=float)
    if not np.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError('PacketDT effective class weights must be finite and positive')
    # Scaling by the maximum first avoids overflowing the mean for large costs.
    scale = float(weights.max())
    scaled_mean = float((weights / scale).mean())
    weights = (weights / scale) / scaled_mean
    if not np.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError('PacketDT class costs have an unrepresentable numerical range')
    effective = {str(label): float((cost / scale) / scaled_mean)
                 for label, cost in per_class.items()}
    return weights, effective


def train_cost_sensitive_reference(X_fit, y_fit, X_val, y_val, *, options, seed,
                                    deadline=None):
    """Select a weighted entropy tree; test data is deliberately not an input.

    Fit one initial candidate so a reference is available even if the cooperative
    deadline expires. Subsequent fits only start before the deadline. All scores
    are unweighted validation macro F1, with size/depth as deterministic tie breaks.
    """
    started = time.monotonic()
    depths = options.reference_depths or (options.max_depth,)
    domains = (depths, options.min_samples_leaf_values, options.max_leaf_nodes_values,
               options.class_weight_powers, options.ccp_alpha_values)
    planned = int(np.prod([len(domain) for domain in domains]))
    names = ('max_depth', 'min_samples_leaf', 'max_leaf_nodes', 'class_weight_power', 'ccp_alpha')
    # Start with the deepest configured tree and the first remaining settings.
    initial = (max(depths), *(domain[0] for domain in domains[1:]))
    weights_by_power = {}
    best = None
    best_rank = None
    selected_parameters = None
    candidates = []
    seen = set()
    for values in chain((initial,), product(*domains)):
        if values in seen:
            continue
        seen.add(values)
        if best is not None and deadline is not None and time.monotonic() >= deadline:
            break
        parameters = dict(zip(names, values))
        power = parameters['class_weight_power']
        if power not in weights_by_power:
            weights_by_power[power] = class_sample_weights(y_fit, power, options.class_costs)
        sample_weights, _ = weights_by_power[power]
        tree_parameters = {key: value for key, value in parameters.items()
                           if key != 'class_weight_power'}
        candidate = DecisionTreeClassifier(
            criterion='entropy', class_weight=None, random_state=seed, **tree_parameters)
        fit_started = time.monotonic()
        candidate.fit(X_fit, y_fit, sample_weight=sample_weights)
        score = calculate_macro_f1(y_val, candidate.predict(X_val))
        record = dict(parameters, validation_macro_f1=score, nodes=candidate.tree_.node_count,
                      actual_depth=candidate.get_depth(), seconds=time.monotonic() - fit_started)
        candidates.append(record)
        rank = (score, -candidate.tree_.node_count, -candidate.get_depth())
        if best_rank is None or rank > best_rank:
            best, best_rank, selected_parameters = candidate, rank, parameters
        print(f'PacketDT reference {len(candidates)}/{planned}: '
              f'power={power}; depth={parameters["max_depth"]}; '
              f'leaf_limit={parameters["max_leaf_nodes"]}; '
              f'min_leaf={parameters["min_samples_leaf"]}; alpha={parameters["ccp_alpha"]}; '
              f'validation_macro_f1={score:.6f}', flush=True)
    report = dict(candidates=candidates, planned_candidates=planned,
                  completed=len(candidates) == planned, seconds=time.monotonic() - started,
                  selected_parameters=selected_parameters,
                  selected_validation_macro_f1=best_rank[0],
                  weight_formula='(N / (K * fitting_class_count)) ** power * class_cost',
                  weight_normalization='mean sample weight one',
                  weight_source='fitting_labels_only',
                  class_costs=dict(options.class_costs),
                  fitting_class_counts={str(label): int(count) for label, count in y_fit.value_counts().items()},
                  effective_class_weights={str(power): effective
                                           for power, (_, effective) in weights_by_power.items()},
                  validation_missing_classes=sorted(set(map(str, y_fit)) - set(map(str, y_val))))
    return best, report
