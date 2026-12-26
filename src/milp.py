"""Joint tree/state optimization of a PacketDT reference tree.

A mixed-integer program chooses which subtrees to prune and which
route-equivalent predicate to use at every remaining split, minimizing
(feature state bits, tree nodes, thresholds, depth) lexicographically.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .packetdt_state import REGION_SEMANTICS, logical_bits_for_states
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
    objective_value: float | None = None
    objective_bound: float | None = None
    mip_gap: float | None = None
    scope: str = "pruning_and_predicates"
    returned_reference: bool = False
    rejected_f1_patterns: int = 0
    preparation_seconds: float = 0.0
    matrix_assembly_seconds: float = 0.0
    solver_seconds: float = 0.0
    validation_seconds: float = 0.0
    elapsed_seconds: float = 0.0
    absolute_gap: float | None = None
    solver_mip_gap: float | None = None
    objective_weights: dict[str, int] = field(default_factory=dict)


class _OptimizationDeadline(Exception):
    pass


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise _OptimizationDeadline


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


def _node_rows(model: Any, values: np.ndarray, deadline: float | None = None) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    rows_at_node: dict[int, np.ndarray] = {}
    depths: dict[int, int] = {}
    pending = [(0, np.arange(len(values)), 0)]
    while pending:
        _check_deadline(deadline)
        node_id, rows, depth = pending.pop()
        rows_at_node[node_id] = rows
        depths[node_id] = depth
        node = model.nodes[node_id]
        if node["feature"] >= 0:
            left = values[rows, node["feature"]] <= node["threshold"]
            pending.append((node["right"], rows[~left], depth + 1))
            pending.append((node["left"], rows[left], depth + 1))
    return rows_at_node, depths



def _class_change_coefficients(
    model: Any, reference_predictions: np.ndarray,
    rows_at_node: dict[int, np.ndarray],
    deadline: float | None = None,
) -> list[tuple[int, dict[int, int]]]:
    """Count affected rows per class and pruning node without row membership scans."""
    node_prediction = {
        node_id: model.classes_[np.argmax(node["counts"])]
        for node_id, node in enumerate(model.nodes)
    }
    result: list[tuple[int, dict[int, int]]] = []
    for label in np.unique(reference_predictions):
        _check_deadline(deadline)
        class_mask = reference_predictions == label
        coefficients: dict[int, int] = {}
        for node_id, node_rows in rows_at_node.items():
            _check_deadline(deadline)
            if node_prediction[node_id] == label:
                continue
            count = int(np.count_nonzero(class_mask[node_rows]))
            if count:
                coefficients[node_id] = count
        result.append((int(np.count_nonzero(class_mask)), coefficients))
    return result


def _predicate_options(model: Any, values: np.ndarray,
                       rows_at_node: dict[int, np.ndarray],
                       deadline: float | None = None) -> dict[int, list[tuple[int, float]]]:
    retained: dict[int, set[float]] = {}
    for node in model.nodes:
        if node["feature"] >= 0:
            retained.setdefault(node["feature"], set()).add(float(node["threshold"]))

    options: dict[int, list[tuple[int, float]]] = {}
    for node_id, node in enumerate(model.nodes):
        _check_deadline(deadline)
        if node["feature"] < 0:
            continue
        rows = rows_at_node[node_id]
        original = (int(node["feature"]), float(node["threshold"]))
        choices = {original}
        if len(rows):
            original_left = values[rows, original[0]] <= original[1]
            if original_left.any() and not original_left.all():
                for feature in range(values.shape[1]):
                    _check_deadline(deadline)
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
    """Compact-state width of one feature; mirrors packetdt_state.synthesize_feature_spec."""
    if not thresholds or semantics == "stateless":
        return 0
    if semantics in REGION_SEMANTICS:
        states = len(thresholds) + 1
    else:
        cap = math.floor(max(thresholds)) + 1
        if cap < 0:
            raise ValueError("counter and cumulative thresholds must produce a non-negative cap")
        states = cap + 1
    return logical_bits_for_states(states)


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
    deadline: float | None = None,
) -> tuple[Any, MilpOptimizationReport]:
    """Optimize pruning and route-equivalent predicates until an optional deadline.

    Macro-F1 is checked exactly outside the linear model. An infeasible pruning
    pattern is excluded with a no-good cut; predicate choices need not be cut
    because every generated replacement preserves sample routing.
    """
    started = time.monotonic()
    linear = _LinearModel()
    solves = rejected = 0
    solver_seconds = validation_seconds = assembly_seconds = 0.0
    preparation_finished = None
    best_bound = None
    last_solver_gap = None
    weights = {}

    def cost(tree):
        thresholds: dict[int, set[float]] = {}
        for node in tree.nodes:
            if node["feature"] >= 0:
                thresholds.setdefault(node["feature"], set()).add(node["threshold"])
        bits = sum(_state_bits(semantics[features[f]], list(ts)) for f, ts in thresholds.items())
        return bits, len(tree.nodes), sum(map(len, thresholds.values())), tree.get_depth()

    best_model = model
    best_cost = cost(model)
    returned_reference = True

    def finish(status):
        objective_value = (sum(value * weights[key] for value, key in zip(
            best_cost, ("feature_state_bits", "tree_nodes", "num_thresholds", "depth")))
            if weights else None)
        # Bounds come from relaxations that exclude only F1-invalid patterns.
        # Their gaps must be recomputed against the validated incumbent, never
        # against a rejected solver candidate.
        bound = best_bound
        if bound is not None and objective_value is not None:
            if bound > objective_value + 1e-5:
                raise ValueError("MILP lower bound exceeds validated model objective")
            bound = min(bound, float(objective_value))
        absolute_gap = (max(0., objective_value - bound)
                        if objective_value is not None and bound is not None else None)
        gap = (absolute_gap / max(abs(objective_value), 1.) if absolute_gap is not None else None)
        now = time.monotonic()
        return copy.deepcopy(best_model), MilpOptimizationReport(
            status=status, solves=solves, variables=len(linear.names),
            constraints=len(linear.rows), predicate_options=len(choice) if weights else 0,
            selected_state_bits=best_cost[0], selected_nodes=best_cost[1],
            objective_value=objective_value, objective_bound=bound, mip_gap=gap,
            absolute_gap=absolute_gap, solver_mip_gap=last_solver_gap,
            returned_reference=returned_reference, rejected_f1_patterns=rejected,
            preparation_seconds=(preparation_finished or now) - started,
            matrix_assembly_seconds=assembly_seconds,
            solver_seconds=solver_seconds, validation_seconds=validation_seconds,
            elapsed_seconds=now - started, objective_weights=weights,
        )

    try:
        _check_deadline(deadline)
        X_all = pd.concat([X_fit[features], X_val[features]], ignore_index=True)
        values = X_all.to_numpy(dtype=np.float32).astype(float)
        rows_at_node, depths = _node_rows(model, values, deadline)
        options = _predicate_options(model, values, rows_at_node, deadline)

        active = [linear.variable(f"active[{v}]") for v in range(len(model.nodes))]
        leaf = [linear.variable(f"leaf[{v}]") for v in range(len(model.nodes))]
        choice: dict[tuple[int, int], int] = {}
        for node_id, node_options in options.items():
            _check_deadline(deadline)
            for option_id in range(len(node_options)):
                choice[node_id, option_id] = linear.variable(f"predicate[{node_id},{option_id}]")

        predicate_keys = sorted({option for node_options in options.values() for option in node_options})
        use = {key: linear.variable(f"use[{key[0]},{key[1]:.9g}]") for key in predicate_keys}
        depth_variable = linear.variable(
            "depth", lower=0, upper=max(depths.values(), default=0), integer=True
        )

        linear.constraint({active[0]: 1}, lower=1, upper=1)
        for node_id, node in enumerate(model.nodes):
            _check_deadline(deadline)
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
            _check_deadline(deadline)
            for option_id, key in enumerate(node_options):
                variable = choice[node_id, option_id]
                occurrences[key].append(variable)
                linear.constraint({variable: 1, use[key]: -1}, upper=0)
        for key, variables in occurrences.items():
            _check_deadline(deadline)
            coefficients = {use[key]: 1}
            coefficients.update({variable: -1 for variable in variables})
            linear.constraint(coefficients, upper=0)

        bits_coefficients: dict[int, int] = {}
        keys_by_feature: dict[int, list[tuple[int, float]]] = {}
        for key in predicate_keys:
            keys_by_feature.setdefault(key[0], []).append(key)
        for feature, keys in keys_by_feature.items():
            _check_deadline(deadline)
            keys.sort(key=lambda item: item[1])
            feature_semantics = semantics[features[feature]]
            if feature_semantics in REGION_SEMANTICS:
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
        for class_count, node_counts in _class_change_coefficients(
            model, reference_predictions, rows_at_node, deadline
        ):
            linear.constraint(
                {leaf[node_id]: count for node_id, count in node_counts.items()},
                upper=max_class_change * class_count + 1e-12,
            )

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

        # The unchanged reference is feasible. Its exact objective is an upper
        # bound, so even a time-limited incumbent cannot cost more than it.
        weights = dict(feature_state_bits=weight_bit, tree_nodes=weight_node,
                       num_thresholds=weight_threshold, depth=weight_depth)
        reference_objective = sum(value * weights[key] for value, key in zip(
            best_cost, ("feature_state_bits", "tree_nodes", "num_thresholds", "depth")))
        best_bound = float(weight_node)  # Every feasible tree has at least its root.
        linear.constraint(dict(enumerate(objective)), upper=reference_objective)

    except _OptimizationDeadline:
        return finish("time_limit")
    preparation_finished = time.monotonic()

    internal_nodes = sorted(options)
    while True:
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            return finish("time_limit")
        assembly_started = time.monotonic()
        constraints = linear.scipy_constraints()
        integrality = np.asarray(linear.integrality)
        bounds = Bounds(np.asarray(linear.lower), np.asarray(linear.upper))
        assembly_seconds += time.monotonic() - assembly_started
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            return finish("time_limit")
        solver_options = {"presolve": True, "mip_rel_gap": 0.0}
        if remaining is not None:
            solver_options["time_limit"] = remaining
        solves += 1
        solve_started = time.monotonic()
        result = milp(c=objective, integrality=integrality, bounds=bounds,
                      constraints=constraints, options=solver_options)
        solver_seconds += time.monotonic() - solve_started
        bound = getattr(result, "mip_dual_bound", None)
        if bound is not None and math.isfinite(bound):
            best_bound = max(best_bound, float(bound))
        last_solver_gap = getattr(result, "mip_gap", None)
        if result.x is None or (not result.success and result.status != 1):
            status = "infeasible" if result.status == 2 else (
                "time_limit" if result.status == 1 else "solver_failed")
            return finish(status)

        validation_started = time.monotonic()
        values_solution = result.x
        candidate = copy.deepcopy(model)
        for node_id, node_options in options.items():
            if values_solution[leaf[node_id]] > 0.5:
                candidate.nodes[node_id].update(feature=-2, threshold=-2.0, left=-1, right=-1)
                continue
            selected_option = max(
                range(len(node_options)),
                key=lambda option_id: values_solution[choice[node_id, option_id]])
            feature, threshold = node_options[selected_option]
            candidate.nodes[node_id].update(feature=feature, threshold=threshold)
        candidate.compact()
        fit_f1 = calculate_macro_f1(y_fit, candidate.predict(X_fit[features]))
        validation_f1 = calculate_macro_f1(y_val, candidate.predict(X_val[features]))
        feasible = fit_f1 + 1e-12 >= fit_floor and validation_f1 + 1e-12 >= validation_floor
        if feasible:
            candidate_cost = cost(candidate)
            if candidate_cost <= best_cost:
                best_model, best_cost = candidate, candidate_cost
                returned_reference = False
        else:
            rejected += 1
        validation_seconds += time.monotonic() - validation_started
        print(f"PacketDT MILP solve {solves}: fit_f1={fit_f1:.6f}; "
              f"validation_f1={validation_f1:.6f}; feasible={feasible}; "
              f"rejected_patterns={rejected}", flush=True)
        if feasible:
            status = ("optimal" if result.success
                      and (last_solver_gap is None or last_solver_gap <= 1e-9)
                      else "gap_satisfied" if result.success else "time_limit_feasible")
            return finish(status)
        if not result.success:
            return finish("time_limit" if result.status == 1 else "solver_failed")

        ones = [leaf[n] for n in internal_nodes if values_solution[leaf[n]] > 0.5]
        zeros = [leaf[n] for n in internal_nodes if values_solution[leaf[n]] <= 0.5]
        cut = {variable: -1 for variable in ones}
        cut.update({variable: 1 for variable in zeros})
        linear.constraint(cut, lower=1 - len(ones))
