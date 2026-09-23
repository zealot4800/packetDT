from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .tree import calculate_macro_f1


@dataclass(frozen=True)
class MilpOptimizationReport:
    status: str
    solves: int
    variables: int
    constraints: int
    predicate_options: int
    selected_state_bits: int
    selected_nodes: int


class _LinearModel:
    def __init__(self) -> None:
        self.names: list[str] = []
        self.lower: list[float] = []
        self.upper: list[float] = []
        self.integrality: list[int] = []
        self.rows: list[dict[int, float]] = []
        self.row_lower: list[float] = []
        self.row_upper: list[float] = []

    def variable(self, name: str, lower: float = 0, upper: float = 1,
                 integer: bool = True) -> int:
        index = len(self.names)
        self.names.append(name)
        self.lower.append(lower)
        self.upper.append(upper)
        self.integrality.append(1 if integer else 0)
        return index

    def constraint(self, coefficients: dict[int, float], lower: float = -np.inf,
                   upper: float = np.inf) -> None:
        self.rows.append({i: value for i, value in coefficients.items() if value})
        self.row_lower.append(lower)
        self.row_upper.append(upper)

    def scipy_constraints(self) -> LinearConstraint:
        row_indices, columns, values = [], [], []
        for row, coefficients in enumerate(self.rows):
            for column, value in coefficients.items():
                row_indices.append(row)
                columns.append(column)
                values.append(value)
        matrix = coo_matrix(
            (values, (row_indices, columns)),
            shape=(len(self.rows), len(self.names)),
        ).tocsr()
        return LinearConstraint(matrix, np.asarray(self.row_lower), np.asarray(self.row_upper))


def _node_rows(model: Any, values: np.ndarray) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    rows_at_node: dict[int, np.ndarray] = {}
    depths: dict[int, int] = {}
    pending = [(0, np.arange(len(values)), 0)]
    while pending:
        node_id, rows, depth = pending.pop()
        rows_at_node[node_id] = rows
        depths[node_id] = depth
        node = model.nodes[node_id]
        if node["feature"] >= 0:
            left = values[rows, node["feature"]] <= node["threshold"]
            pending.append((node["right"], rows[~left], depth + 1))
            pending.append((node["left"], rows[left], depth + 1))
    return rows_at_node, depths


def _predicate_options(model: Any, values: np.ndarray,
                       rows_at_node: dict[int, np.ndarray]) -> dict[int, list[tuple[int, float]]]:
    retained: dict[int, set[float]] = {}
    for node in model.nodes:
        if node["feature"] >= 0:
            retained.setdefault(node["feature"], set()).add(float(node["threshold"]))

    options: dict[int, list[tuple[int, float]]] = {}
    for node_id, node in enumerate(model.nodes):
        if node["feature"] < 0:
            continue
        rows = rows_at_node[node_id]
        original = (int(node["feature"]), float(node["threshold"]))
        choices = {original}
        if len(rows):
            original_left = values[rows, original[0]] <= original[1]
            if original_left.any() and not original_left.all():
                for feature in range(values.shape[1]):
                    low = float(values[rows[original_left], feature].max())
                    high = float(values[rows[~original_left], feature].min())
                    if low >= high:
                        continue
                    candidates = [low / 2.0 + high / 2.0]
                    candidates.extend(
                        threshold for threshold in retained.get(feature, ())
                        if low <= threshold < high
                    )
                    for threshold in candidates:
                        routed_left = values[rows, feature] <= threshold
                        if np.array_equal(routed_left, original_left):
                            choices.add((feature, float(threshold)))
        options[node_id] = sorted(choices)
    return options


def _state_bits(semantics: str, thresholds: list[float]) -> int:
    if not thresholds:
        return 0
    if semantics == "max":
        states = len(thresholds) + 1
    else:
        cap = math.floor(max(thresholds)) + 1
        if cap < 0:
            raise ValueError("counter and cumulative thresholds must produce a non-negative cap")
        states = cap + 1
    return 0 if states == 1 else math.ceil(math.log2(states))


def optimize_tree_milp(
    model: Any,
    features: list[str],
    semantics: dict[str, str],
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    fit_floor: float,
    validation_floor: float,
    max_class_change: float,
) -> tuple[Any, MilpOptimizationReport]:
    """Exactly optimize pruning and route-equivalent predicates in a raw-tree neighborhood.

    Macro-F1 is checked exactly outside the linear model. An infeasible pruning
    pattern is excluded with a no-good cut; predicate choices need not be cut
    because every generated replacement preserves sample routing.
    """
    X_all = pd.concat([X_fit[features], X_val[features]], ignore_index=True)
    values = X_all.to_numpy(dtype=np.float32).astype(float)
    rows_at_node, depths = _node_rows(model, values)
    options = _predicate_options(model, values, rows_at_node)
    linear = _LinearModel()

    active = [linear.variable(f"active[{v}]") for v in range(len(model.nodes))]
    leaf = [linear.variable(f"leaf[{v}]") for v in range(len(model.nodes))]
    choice: dict[tuple[int, int], int] = {}
    for node_id, node_options in options.items():
        for option_id in range(len(node_options)):
            choice[node_id, option_id] = linear.variable(f"predicate[{node_id},{option_id}]")

    predicate_keys = sorted({option for node_options in options.values() for option in node_options})
    use = {key: linear.variable(f"use[{key[0]},{key[1]:.9g}]") for key in predicate_keys}
    depth_variable = linear.variable(
        "depth", lower=0, upper=max(depths.values(), default=0), integer=True
    )

    linear.constraint({active[0]: 1}, lower=1, upper=1)
    for node_id, node in enumerate(model.nodes):
        if node["feature"] < 0:
            linear.constraint({leaf[node_id]: 1, active[node_id]: -1}, lower=0, upper=0)
        else:
            selected = {choice[node_id, option_id]: 1 for option_id in range(len(options[node_id]))}
            leaf_or_split = {leaf[node_id]: 1, active[node_id]: -1}
            leaf_or_split.update(selected)
            linear.constraint(leaf_or_split, lower=0, upper=0)
            split = dict(selected)
            split[active[node["left"]]] = -1
            linear.constraint(split, lower=0, upper=0)
            split = dict(selected)
            split[active[node["right"]]] = -1
            linear.constraint(split, lower=0, upper=0)
        linear.constraint(
            {depth_variable: 1, leaf[node_id]: -depths[node_id]}, lower=0
        )

    occurrences: dict[tuple[int, float], list[int]] = {key: [] for key in predicate_keys}
    for node_id, node_options in options.items():
        for option_id, key in enumerate(node_options):
            variable = choice[node_id, option_id]
            occurrences[key].append(variable)
            linear.constraint({variable: 1, use[key]: -1}, upper=0)
    for key, variables in occurrences.items():
        coefficients = {use[key]: 1}
        coefficients.update({variable: -1 for variable in variables})
        linear.constraint(coefficients, upper=0)

    bits_coefficients: dict[int, int] = {}
    keys_by_feature: dict[int, list[tuple[int, float]]] = {}
    for key in predicate_keys:
        keys_by_feature.setdefault(key[0], []).append(key)
    for feature, keys in keys_by_feature.items():
        keys.sort(key=lambda item: item[1])
        feature_semantics = semantics[features[feature]]
        if feature_semantics == "max":
            selectors = [linear.variable(f"states[{feature},{count}]") for count in range(len(keys) + 1)]
            linear.constraint({variable: 1 for variable in selectors}, lower=1, upper=1)
            coefficients = {selectors[count]: count for count in range(len(selectors))}
            coefficients.update({use[key]: -1 for key in keys})
            linear.constraint(coefficients, lower=0, upper=0)
            for count, variable in enumerate(selectors):
                bits_coefficients[variable] = _state_bits(feature_semantics, [0.0] * count)
        else:
            selectors = [linear.variable(f"cap[{feature},{index}]") for index in range(len(keys) + 1)]
            linear.constraint({variable: 1 for variable in selectors}, lower=1, upper=1)
            for index, key in enumerate(keys, 1):
                coefficients = {use[key]: 1}
                coefficients.update({selectors[higher]: -1 for higher in range(index, len(selectors))})
                linear.constraint(coefficients, upper=0)
                linear.constraint({selectors[index]: 1, use[key]: -1}, upper=0)
                bits_coefficients[selectors[index]] = _state_bits(feature_semantics, [key[1]])
            bits_coefficients[selectors[0]] = 0

    # Preserve the existing rare-class safeguard as a linear precondition.
    reference_predictions = model.predict(X_all)
    class_masks = [np.flatnonzero(reference_predictions == label)
                   for label in np.unique(reference_predictions)]
    node_prediction = {
        node_id: model.classes_[np.argmax(node["counts"])]
        for node_id, node in enumerate(model.nodes)
    }
    for rows in class_masks:
        coefficients: dict[int, float] = {}
        for sample in rows:
            for node_id, node_rows in rows_at_node.items():
                if sample in node_rows and node_prediction[node_id] != reference_predictions[sample]:
                    coefficients[leaf[node_id]] = coefficients.get(leaf[node_id], 0) + 1
        linear.constraint(coefficients, upper=max_class_change * len(rows) + 1e-12)

    max_depth = max(depths.values(), default=0)
    max_thresholds = len(predicate_keys)
    max_nodes = len(model.nodes)
    weight_depth = 1
    weight_threshold = max_depth + 1
    weight_node = (max_thresholds + 1) * weight_threshold
    weight_bit = (max_nodes + 1) * weight_node
    objective = np.zeros(len(linear.names))
    for variable, bits in bits_coefficients.items():
        objective[variable] += bits * weight_bit
    for variable in active:
        objective[variable] += weight_node
    for variable in use.values():
        objective[variable] += weight_threshold
    objective[depth_variable] += weight_depth

    internal_nodes = sorted(options)
    solves = 0
    while True:
        solves += 1
        result = milp(
            c=objective,
            integrality=np.asarray(linear.integrality),
            bounds=Bounds(np.asarray(linear.lower), np.asarray(linear.upper)),
            constraints=linear.scipy_constraints(),
            options={"presolve": True},
        )
        if not result.success or result.x is None:
            fallback = copy.deepcopy(model)
            fallback_thresholds: dict[int, list[float]] = {}
            for node in fallback.nodes:
                if node["feature"] >= 0:
                    fallback_thresholds.setdefault(node["feature"], []).append(node["threshold"])
            fallback_bits = sum(
                _state_bits(semantics[features[feature]], list(set(thresholds)))
                for feature, thresholds in fallback_thresholds.items()
            )
            status = "infeasible" if result.status == 2 else "solver_failed"
            return fallback, MilpOptimizationReport(
                status=status, solves=solves, variables=len(linear.names),
                constraints=len(linear.rows), predicate_options=len(choice),
                selected_state_bits=fallback_bits, selected_nodes=len(fallback.nodes),
            )

        values_solution = result.x
        candidate = copy.deepcopy(model)
        for node_id, node_options in options.items():
            if values_solution[leaf[node_id]] > 0.5:
                candidate.nodes[node_id].update(feature=-2, threshold=-2.0, left=-1, right=-1)
                continue
            selected_option = max(
                range(len(node_options)),
                key=lambda option_id: values_solution[choice[node_id, option_id]],
            )
            feature, threshold = node_options[selected_option]
            candidate.nodes[node_id].update(feature=feature, threshold=threshold)
        candidate.compact()

        fit_f1 = calculate_macro_f1(y_fit, candidate.predict(X_fit[features]))
        validation_f1 = calculate_macro_f1(y_val, candidate.predict(X_val[features]))
        if fit_f1 + 1e-12 >= fit_floor and validation_f1 + 1e-12 >= validation_floor:
            selected_bits = int(round(sum(
                bits * values_solution[variable]
                for variable, bits in bits_coefficients.items()
            )))
            return candidate, MilpOptimizationReport(
                status="optimal", solves=solves, variables=len(linear.names),
                constraints=len(linear.rows), predicate_options=len(choice),
                selected_state_bits=selected_bits, selected_nodes=len(candidate.nodes),
            )

        ones = [leaf[node_id] for node_id in internal_nodes if values_solution[leaf[node_id]] > 0.5]
        zeros = [leaf[node_id] for node_id in internal_nodes if values_solution[leaf[node_id]] <= 0.5]
        cut = {variable: -1 for variable in ones}
        cut.update({variable: 1 for variable in zeros})
        linear.constraint(cut, lower=1 - len(ones))
