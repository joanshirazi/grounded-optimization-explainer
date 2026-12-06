from __future__ import annotations

import math
from importlib.metadata import version
from pathlib import Path

import highspy
import numpy as np

from .schemas import (
    CheckResult,
    ConflictAnalysis,
    ConflictTrial,
    ConstraintAudit,
    CounterfactualAnalysis,
    CounterfactualClassification,
    ModelSnapshot,
    NumericalAudit,
    SolverOptions,
    SolverResult,
    VariableDomain,
    VariableAudit,
)


def _solver_bound(value: float | None, infinity: float, lower: bool) -> float:
    if value is not None:
        return value
    return -infinity if lower else infinity


def _require_ok(status: highspy.HighsStatus, operation: str) -> None:
    if status == highspy.HighsStatus.kError:
        raise RuntimeError(f"HiGHS failed during {operation}")


def build_highs(
    snapshot: ModelSnapshot,
    options: SolverOptions,
    active_constraint_ids: list[str] | None = None,
    feasibility_objective: bool = False,
    log_path: Path | None = None,
    variable_bound_overrides: dict[str, tuple[float | None, float | None]] | None = None,
    objective_coefficients: dict[str, float] | None = None,
    objective_sense: str | None = None,
    objective_offset: float | None = None,
    extra_rows: list[tuple[str, dict[str, float], float | None, float | None]] | None = None,
) -> highspy.Highs:
    highs = highspy.Highs()
    infinity = float(highs.getInfinity())
    _require_ok(highs.setOptionValue("threads", options.threads), "setting thread count")
    _require_ok(highs.setOptionValue("random_seed", options.random_seed), "setting random seed")
    _require_ok(highs.setOptionValue("time_limit", options.time_limit_seconds), "setting time limit")
    _require_ok(
        highs.setOptionValue("primal_feasibility_tolerance", options.primal_feasibility_tolerance),
        "setting primal tolerance",
    )
    _require_ok(
        highs.setOptionValue("dual_feasibility_tolerance", options.dual_feasibility_tolerance),
        "setting dual tolerance",
    )
    _require_ok(
        highs.setOptionValue("mip_feasibility_tolerance", options.mip_feasibility_tolerance),
        "setting MIP feasibility tolerance",
    )
    _require_ok(highs.setOptionValue("mip_rel_gap", options.mip_relative_gap), "setting MIP relative gap")
    _require_ok(highs.setOptionValue("mip_abs_gap", options.mip_absolute_gap), "setting MIP absolute gap")
    if log_path is None:
        highs.setOptionValue("output_flag", False)
    else:
        highs.setOptionValue("output_flag", True)
        highs.setOptionValue("log_to_console", False)
        highs.setOptionValue("log_file", str(log_path.resolve()))

    if feasibility_objective:
        costs = np.zeros(len(snapshot.variables), dtype=np.float64)
    elif objective_coefficients is not None:
        costs = np.asarray([objective_coefficients.get(item.id, 0.0) for item in snapshot.variables], dtype=np.float64)
    else:
        costs = np.asarray([item.objective_coefficient for item in snapshot.variables], dtype=np.float64)
    overrides = variable_bound_overrides or {}
    lowers = np.asarray(
        [
            _solver_bound(overrides.get(item.id, (item.lower, item.upper))[0], infinity, True)
            for item in snapshot.variables
        ],
        dtype=np.float64,
    )
    uppers = np.asarray(
        [
            _solver_bound(overrides.get(item.id, (item.lower, item.upper))[1], infinity, False)
            for item in snapshot.variables
        ],
        dtype=np.float64,
    )
    if np.any(lowers > uppers):
        raise ValueError("A variable-bound override has lower greater than upper")
    _require_ok(
        highs.addCols(
            len(snapshot.variables),
            costs,
            lowers,
            uppers,
            0,
            np.asarray([], dtype=np.int32),
            np.asarray([], dtype=np.int32),
            np.asarray([], dtype=np.float64),
        ),
        "adding columns",
    )

    for index, item in enumerate(snapshot.variables):
        highs.passColName(index, item.original_name or item.id)

    integer_indices = [item.index for item in snapshot.variables if item.domain != VariableDomain.CONTINUOUS]
    if integer_indices:
        _require_ok(
            highs.changeColsIntegrality(
                len(integer_indices),
                np.asarray(integer_indices, dtype=np.int32),
                np.asarray([highspy.HighsVarType.kInteger.value] * len(integer_indices), dtype=np.uint8),
            ),
            "setting variable integrality",
        )

    allowed = set(active_constraint_ids) if active_constraint_ids is not None else None
    rows = [item for item in snapshot.constraints if allowed is None or item.id in allowed]
    var_indices = {item.id: item.index for item in snapshot.variables}
    row_lowers: list[float] = []
    row_uppers: list[float] = []
    starts: list[int] = [0]
    indices: list[int] = []
    values: list[float] = []
    for row in rows:
        row_lowers.append(_solver_bound(row.lower, infinity, True))
        row_uppers.append(_solver_bound(row.upper, infinity, False))
        for variable_id, coefficient in sorted(row.coefficients.items(), key=lambda pair: var_indices[pair[0]]):
            indices.append(var_indices[variable_id])
            values.append(coefficient)
        starts.append(len(indices))

    _require_ok(
        highs.addRows(
            len(rows),
            np.asarray(row_lowers, dtype=np.float64),
            np.asarray(row_uppers, dtype=np.float64),
            len(indices),
            np.asarray(starts, dtype=np.int32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(values, dtype=np.float64),
        ),
        "adding rows",
    )
    for index, item in enumerate(rows):
        highs.passRowName(index, item.original_name or item.id)

    for name, coefficients, lower, upper in extra_rows or []:
        ordered = sorted(coefficients.items(), key=lambda pair: var_indices[pair[0]])
        _require_ok(
            highs.addRow(
                _solver_bound(lower, infinity, True),
                _solver_bound(upper, infinity, False),
                len(ordered),
                np.asarray([var_indices[variable_id] for variable_id, _ in ordered], dtype=np.int32),
                np.asarray([coefficient for _, coefficient in ordered], dtype=np.float64),
            ),
            f"adding extra row {name}",
        )
        highs.passRowName(highs.getNumRow() - 1, name)

    if feasibility_objective:
        highs.setMinimize()
        highs.changeObjectiveOffset(0.0)
    else:
        selected_sense = objective_sense or snapshot.objective_sense
        if selected_sense == "minimize":
            highs.setMinimize()
        else:
            highs.setMaximize()
        selected_offset = snapshot.objective_offset if objective_offset is None else objective_offset
        highs.changeObjectiveOffset(selected_offset)
    return highs


def _normal_termination(status: highspy.HighsModelStatus) -> str:
    mapping = {
        highspy.HighsModelStatus.kOptimal: "optimal",
        highspy.HighsModelStatus.kInfeasible: "infeasible",
        highspy.HighsModelStatus.kUnbounded: "unbounded",
        highspy.HighsModelStatus.kUnboundedOrInfeasible: "unbounded_or_infeasible",
        highspy.HighsModelStatus.kTimeLimit: "time_limit",
        highspy.HighsModelStatus.kIterationLimit: "iteration_limit",
        highspy.HighsModelStatus.kSolutionLimit: "solution_limit",
        highspy.HighsModelStatus.kObjectiveBound: "objective_limit",
        highspy.HighsModelStatus.kObjectiveTarget: "objective_limit",
        highspy.HighsModelStatus.kInterrupt: "interrupted",
        highspy.HighsModelStatus.kHighsInterrupt: "interrupted",
        highspy.HighsModelStatus.kMemoryLimit: "interrupted",
        highspy.HighsModelStatus.kModelEmpty: "empty",
        highspy.HighsModelStatus.kLoadError: "error",
        highspy.HighsModelStatus.kModelError: "error",
        highspy.HighsModelStatus.kPresolveError: "error",
        highspy.HighsModelStatus.kSolveError: "error",
        highspy.HighsModelStatus.kPostsolveError: "error",
    }
    return mapping.get(status, "unknown")


def _finite_or_none(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def solve_model(
    snapshot: ModelSnapshot,
    options: SolverOptions,
    log_path: Path | None = None,
    active_constraint_ids: list[str] | None = None,
    feasibility_objective: bool = False,
    variable_bound_overrides: dict[str, tuple[float | None, float | None]] | None = None,
    objective_coefficients: dict[str, float] | None = None,
    objective_sense: str | None = None,
    objective_offset: float | None = None,
    extra_rows: list[tuple[str, dict[str, float], float | None, float | None]] | None = None,
) -> tuple[SolverResult, NumericalAudit]:
    highs = build_highs(
        snapshot,
        options,
        active_constraint_ids=active_constraint_ids,
        feasibility_objective=feasibility_objective,
        log_path=log_path,
        variable_bound_overrides=variable_bound_overrides,
        objective_coefficients=objective_coefficients,
        objective_sense=objective_sense,
        objective_offset=objective_offset,
        extra_rows=extra_rows,
    )
    run_status = highs.run()
    model_status = highs.getModelStatus()
    termination = _normal_termination(model_status)
    solution = highs.getSolution()
    info = highs.getInfo()
    values: dict[str, float] | None = None
    admissible_solution_statuses = {
        "optimal",
        "time_limit",
        "iteration_limit",
        "solution_limit",
        "objective_limit",
        "interrupted",
    }
    # A finite incumbent from a non-optimal termination is retained only as a candidate;
    # the independent audit below decides whether it is a usable feasible incumbent.
    if termination in admissible_solution_statuses and solution.value_valid and len(solution.col_value) == len(snapshot.variables):
        candidate = [float(value) for value in solution.col_value]
        if all(math.isfinite(value) for value in candidate):
            values = {item.id: candidate[item.index] for item in snapshot.variables}

    try:
        basis_available = snapshot.model_class == "LP" and bool(highs.getBasis().valid)
    except RuntimeError:
        basis_available = False

    selected_info = {
        "valid": bool(info.valid),
        "primal_solution_status": int(info.primal_solution_status),
        "dual_solution_status": int(info.dual_solution_status),
        "num_primal_infeasibilities": int(info.num_primal_infeasibilities),
        "max_primal_infeasibility": _finite_or_none(info.max_primal_infeasibility),
        "simplex_iteration_count": int(info.simplex_iteration_count),
        "ipm_iteration_count": int(info.ipm_iteration_count),
        "mip_node_count": int(getattr(info, "mip_node_count", 0)),
        "mip_dual_bound": _finite_or_none(getattr(info, "mip_dual_bound", None)),
        "mip_gap": _finite_or_none(getattr(info, "mip_gap", None)),
        "max_integrality_violation": _finite_or_none(getattr(info, "max_integrality_violation", None)),
    }
    active = set(active_constraint_ids) if active_constraint_ids is not None else None
    reported_objective = _finite_or_none(info.objective_function_value)
    audit = audit_vector(
        snapshot,
        values,
        reported_objective if not feasibility_objective else None,
        options,
        active_constraint_ids=active,
        variable_bound_overrides=variable_bound_overrides,
        objective_coefficients=objective_coefficients,
        objective_offset=objective_offset,
    )
    if values is not None and not (
        audit.solution_available
        and audit.primal_feasible is True
        and (snapshot.model_class == "LP" or audit.integrality_feasible is True)
    ):
        values = None
        audit = NumericalAudit(solution_available=False)
    solution_kind = "none"
    if values is not None:
        solution_kind = "optimal" if termination == "optimal" else "incumbent"

    result = SolverResult(
        solver_version=version("highspy"),
        termination=termination,  # type: ignore[arg-type]
        raw_model_status=model_status.name,
        run_status=run_status.name,
        model_class=snapshot.model_class,
        solution_kind=solution_kind,
        objective_value_reported=reported_objective if values is not None else None,
        variable_values=values,
        solution_value_valid=values is not None,
        basis_available=basis_available,
        info=selected_info,
        options=options,
    )
    return result, audit


def _tolerance(value: float, reference: float, options: SolverOptions) -> float:
    return options.primal_feasibility_tolerance + 1e-9 * max(1.0, abs(value), abs(reference))


def _check(value: float, reference: float, comparator: str, options: SolverOptions) -> CheckResult:
    tolerance = _tolerance(value, reference, options)
    if comparator == ">=":
        residual = value - reference
        passed = residual >= -tolerance
    elif comparator == "<=":
        residual = reference - value
        passed = residual >= -tolerance
    elif comparator == "==":
        residual = value - reference
        passed = abs(residual) <= tolerance
    else:
        raise ValueError(f"Unsupported comparator {comparator}")
    return CheckResult(
        passed=passed,
        value=value,
        comparator=comparator,
        reference=reference,
        residual=residual,
        tolerance=tolerance,
    )


def audit_vector(
    snapshot: ModelSnapshot,
    values: dict[str, float] | None,
    reported_objective: float | None,
    options: SolverOptions,
    active_constraint_ids: set[str] | None = None,
    variable_bound_overrides: dict[str, tuple[float | None, float | None]] | None = None,
    objective_coefficients: dict[str, float] | None = None,
    objective_offset: float | None = None,
) -> NumericalAudit:
    if values is None or set(values) != {item.id for item in snapshot.variables}:
        return NumericalAudit(solution_available=False)
    if any(not math.isfinite(number) for number in values.values()):
        return NumericalAudit(solution_available=False)

    variable_audits: list[VariableAudit] = []
    feasible = True
    integrality_feasible = True
    maximum_violation = 0.0
    maximum_integrality_violation = 0.0
    overrides = variable_bound_overrides or {}
    for variable in snapshot.variables:
        value = values[variable.id]
        lower, upper = overrides.get(variable.id, (variable.lower, variable.upper))
        lower_check = _check(value, lower, ">=", options) if lower is not None else None
        upper_check = _check(value, upper, "<=", options) if upper is not None else None
        integrality_check = None
        if variable.domain != VariableDomain.CONTINUOUS:
            nearest = float(round(value))
            residual = value - nearest
            passed = abs(residual) <= options.mip_feasibility_tolerance
            integrality_check = CheckResult(
                passed=passed,
                value=value,
                comparator="integer",
                reference=nearest,
                residual=residual,
                tolerance=options.mip_feasibility_tolerance,
            )
            maximum_integrality_violation = max(maximum_integrality_violation, abs(residual))
            if not passed:
                integrality_feasible = False
        checks = [item for item in (lower_check, upper_check) if item is not None]
        if any(not item.passed for item in checks):
            feasible = False
        for item in checks:
            maximum_violation = max(maximum_violation, max(0.0, -item.residual - item.tolerance))
        variable_audits.append(
            VariableAudit(
                variable_id=variable.id,
                value=value,
                lower_check=lower_check,
                upper_check=upper_check,
                integrality_check=integrality_check,
                objective_contribution=(
                    (objective_coefficients.get(variable.id, 0.0) if objective_coefficients is not None else variable.objective_coefficient)
                    * value
                ),
            )
        )

    constraint_audits: list[ConstraintAudit] = []
    for constraint in snapshot.constraints:
        if active_constraint_ids is not None and constraint.id not in active_constraint_ids:
            continue
        activity = sum(coefficient * values[variable_id] for variable_id, coefficient in constraint.coefficients.items())
        lower_check = _check(activity, constraint.lower, ">=", options) if constraint.lower is not None else None
        upper_check = _check(activity, constraint.upper, "<=", options) if constraint.upper is not None else None
        checks = [item for item in (lower_check, upper_check) if item is not None]
        if any(not item.passed for item in checks):
            feasible = False
        violation = max([0.0] + [max(0.0, -item.residual) for item in checks])
        maximum_violation = max(maximum_violation, violation)
        lower_slack = activity - constraint.lower if constraint.lower is not None else None
        upper_slack = constraint.upper - activity if constraint.upper is not None else None
        equality_residual = None
        if constraint.lower is not None and constraint.upper is not None and constraint.lower == constraint.upper:
            equality_residual = activity - constraint.lower
        constraint_audits.append(
            ConstraintAudit(
                constraint_id=constraint.id,
                activity=activity,
                lower_slack=lower_slack,
                upper_slack=upper_slack,
                equality_residual=equality_residual,
                lower_check=lower_check,
                upper_check=upper_check,
                violation=violation,
                binding_lower=(
                    lower_check is not None and lower_check.passed and abs(lower_slack or 0.0) <= lower_check.tolerance
                ),
                binding_upper=(
                    upper_check is not None and upper_check.passed and abs(upper_slack or 0.0) <= upper_check.tolerance
                ),
            )
        )

    selected_offset = snapshot.objective_offset if objective_offset is None else objective_offset
    objective_recomputed = selected_offset + sum(
        item.objective_contribution for item in variable_audits
    )
    objective_check = None
    if reported_objective is not None:
        objective_check = _check(objective_recomputed, reported_objective, "==", options)
    return NumericalAudit(
        solution_available=True,
        primal_feasible=feasible,
        integrality_feasible=integrality_feasible,
        objective_recomputed=objective_recomputed,
        objective_check=objective_check,
        variables=variable_audits,
        constraints=constraint_audits,
        maximum_violation=maximum_violation,
        maximum_integrality_violation=maximum_integrality_violation,
    )


def analyze_infeasibility(
    snapshot: ModelSnapshot,
    options: SolverOptions,
    initial_termination: str,
    variable_bound_overrides: dict[str, tuple[float | None, float | None]] | None = None,
) -> ConflictAnalysis:
    scope = (
        "The supplied variable-bound overrides are fixed background conditions; original variable domains are also fixed; only model rows are filtered."
        if variable_bound_overrides
        else "Original variable bounds are fixed background conditions; original variable domains are also fixed; only model rows are filtered."
    )
    if initial_termination != "infeasible":
        return ConflictAnalysis(
            requested=False,
            established=False,
            scope=scope,
            explanation="Row-conflict analysis was not applicable because HiGHS did not report infeasibility.",
        )

    active = [item.id for item in snapshot.constraints]
    trace: list[ConflictTrial] = []
    inconclusive = False
    for candidate in list(active):
        trial_rows = [item for item in active if item != candidate]
        result, audit = solve_model(
            snapshot,
            options,
            active_constraint_ids=trial_rows,
            feasibility_objective=True,
            variable_bound_overrides=variable_bound_overrides,
        )
        witness = result.termination == "optimal" and audit.solution_available and audit.primal_feasible is True
        trace.append(
            ConflictTrial(
                operation="deletion_filter",
                removed_constraint_id=candidate,
                active_constraint_ids=trial_rows,
                termination=result.termination,
                complete_feasible_witness=witness if result.termination == "optimal" else None,
                maximum_violation=audit.maximum_violation,
            )
        )
        if result.termination == "infeasible":
            active = trial_rows
        elif witness:
            continue
        else:
            inconclusive = True

    final_result, _ = solve_model(
        snapshot,
        options,
        active_constraint_ids=active,
        feasibility_objective=True,
        variable_bound_overrides=variable_bound_overrides,
    )
    if final_result.termination != "infeasible":
        inconclusive = True

    witnesses: list[ConflictTrial] = []
    for retained in active:
        trial_rows = [item for item in active if item != retained]
        result, audit = solve_model(
            snapshot,
            options,
            active_constraint_ids=trial_rows,
            feasibility_objective=True,
            variable_bound_overrides=variable_bound_overrides,
        )
        complete = result.termination == "optimal" and audit.solution_available and audit.primal_feasible is True
        witnesses.append(
            ConflictTrial(
                operation="necessity_witness",
                removed_constraint_id=retained,
                active_constraint_ids=trial_rows,
                termination=result.termination,
                complete_feasible_witness=complete,
                maximum_violation=audit.maximum_violation,
            )
        )
        if not complete:
            inconclusive = True

    established = bool(active) and not inconclusive
    if established:
        explanation = (
            "With the original variable bounds fixed, the retained rows are infeasible together, and removing each "
            "retained row produced a complete, "
            "independently audited feasible witness. This is a relative irreducible row conflict, not a unique "
            "or minimum-cardinality conflict and not a business root cause."
        )
    else:
        explanation = (
            "Irreducibility was withheld because at least one required feasibility re-solve was inconclusive "
            "or failed its independent primal audit."
        )
    return ConflictAnalysis(
        requested=True,
        established=established,
        retained_constraint_ids=active,
        deletion_trace=trace,
        necessity_witnesses=witnesses,
        scope=scope,
        explanation=explanation,
    )


def _optimality_band(snapshot: ModelSnapshot, objective: float, options: SolverOptions) -> float:
    numerical = options.primal_feasibility_tolerance + 1e-9 * max(1.0, abs(objective))
    if snapshot.model_class == "MILP":
        return max(
            numerical,
            options.mip_absolute_gap,
            options.mip_relative_gap * max(1.0, abs(objective)),
        )
    return numerical


def _usable_solution(snapshot: ModelSnapshot, result: SolverResult, audit: NumericalAudit) -> bool:
    return bool(
        audit.solution_available
        and audit.primal_feasible is True
        and (snapshot.model_class == "LP" or audit.integrality_feasible is True)
        and result.variable_values is not None
    )


def _changed_variables(
    baseline: dict[str, float] | None,
    candidate: dict[str, float] | None,
    tolerance: float,
) -> dict[str, dict[str, float]]:
    if baseline is None or candidate is None:
        return {}
    return {
        variable_id: {
            "baseline": baseline[variable_id],
            "counterfactual": candidate[variable_id],
            "change": candidate[variable_id] - baseline[variable_id],
        }
        for variable_id in sorted(baseline)
        if abs(candidate[variable_id] - baseline[variable_id]) > tolerance
    }


def _affected_constraints(
    baseline: NumericalAudit,
    candidate: NumericalAudit,
    tolerance: float,
) -> list[str]:
    before = {item.constraint_id: item for item in baseline.constraints}
    after = {item.constraint_id: item for item in candidate.constraints}
    affected: list[str] = []
    for constraint_id in sorted(set(before) & set(after)):
        left = before[constraint_id]
        right = after[constraint_id]
        if (
            abs(left.activity - right.activity) > tolerance
            or left.binding_lower != right.binding_lower
            or left.binding_upper != right.binding_upper
        ):
            affected.append(constraint_id)
    return affected


def analyze_why_not_value(
    snapshot: ModelSnapshot,
    options: SolverOptions,
    baseline_result: SolverResult,
    baseline_audit: NumericalAudit,
    question_id: str,
    variable_id: str,
    target: float,
    *,
    allow_improvement: bool = False,
) -> CounterfactualAnalysis:
    variable = snapshot.variable_by_id[variable_id]
    limitations = [
        "The result is conditional on the supplied model, data, solver settings and numerical tolerances.",
        "The target re-solve is a model counterfactual, not a real-world causal or business recommendation.",
    ]
    invalid_reason = None
    if variable.lower is not None and target < variable.lower - options.primal_feasibility_tolerance:
        invalid_reason = f"The target is below the recorded lower bound {variable.lower}."
    elif variable.upper is not None and target > variable.upper + options.primal_feasibility_tolerance:
        invalid_reason = f"The target is above the recorded upper bound {variable.upper}."
    elif variable.domain != VariableDomain.CONTINUOUS and abs(target - round(target)) > options.mip_feasibility_tolerance:
        invalid_reason = "The target violates the recorded integer or binary domain."
    if invalid_reason:
        return CounterfactualAnalysis(
            question_id=question_id,
            question_type="why_not_value",
            variable_id=variable_id,
            requested_target=target,
            baseline_value=(baseline_result.variable_values or {}).get(variable_id),
            baseline_objective=baseline_audit.objective_recomputed,
            classification=CounterfactualClassification.INVALID_TARGET,
            evidence={"domain": variable.domain.value, "lower": variable.lower, "upper": variable.upper},
            explanation=invalid_reason,
            limitations=limitations,
        )

    if not _usable_solution(snapshot, baseline_result, baseline_audit):
        return CounterfactualAnalysis(
            question_id=question_id, question_type="why_not_value", variable_id=variable_id,
            requested_target=target, classification=CounterfactualClassification.INCONCLUSIVE,
            explanation="An audited feasible baseline is required for this scenario comparison.",
            evidence={"baseline_solution_available": baseline_audit.solution_available,
                      "baseline_primal_feasible": baseline_audit.primal_feasible},
            limitations=limitations,
        )

    result, audit = solve_model(
        snapshot,
        options,
        variable_bound_overrides={variable_id: (target, target)},
    )
    baseline_value = (baseline_result.variable_values or {}).get(variable_id)
    baseline_objective = baseline_audit.objective_recomputed
    tolerance = _optimality_band(snapshot, baseline_objective or 0.0, options)
    changed = _changed_variables(baseline_result.variable_values, result.variable_values, tolerance)
    affected = _affected_constraints(baseline_audit, audit, tolerance) if audit.solution_available else []

    if result.termination == "infeasible":
        classification = CounterfactualClassification.INFEASIBLE
        conflict = analyze_infeasibility(
            snapshot,
            options,
            result.termination,
            variable_bound_overrides={variable_id: (target, target)},
        )
        explanation = (
            f"Fixing {variable_id} to {target} made the recorded model solver-reported infeasible. "
            + (
                "A relative irreducible row conflict was established with the target fixed as a background bound. "
                if conflict.established
                else "No irreducible row conflict was established for the target re-solve. "
            )
            + "This does not identify a unique business cause."
        )
        counterfactual_objective = None
        objective_change = None
    elif result.termination == "optimal" and _usable_solution(snapshot, result, audit):
        counterfactual_objective = audit.objective_recomputed
        if baseline_objective is None or counterfactual_objective is None:
            classification = CounterfactualClassification.INCONCLUSIVE
            objective_change = None
            explanation = "The target solve completed, but an audited objective comparison was unavailable."
        else:
            raw_change = counterfactual_objective - baseline_objective
            objective_change = raw_change if snapshot.objective_sense == "minimize" else -raw_change
            if objective_change > tolerance:
                classification = CounterfactualClassification.WORSE_OBJECTIVE
                explanation = (
                    f"Fixing {variable_id} to {target} remained feasible but worsened the objective by "
                    f"{objective_change:.10g} in the objective sense."
                )
            elif objective_change >= -tolerance:
                classification = CounterfactualClassification.SAME_QUALITY
                explanation = (
                    f"Fixing {variable_id} to {target} produced a feasible solution with no objective difference "
                    "larger than the recorded comparison tolerance."
                )
            elif allow_improvement:
                classification = CounterfactualClassification.IMPROVED_OBJECTIVE
                explanation = (
                    "The target re-solve produced an audited feasible solution that improves on the supplied "
                    f"baseline by {-objective_change:.10g} in the objective sense."
                )
            else:
                classification = CounterfactualClassification.INCONCLUSIVE
                explanation = (
                    "The target solve appears better than the recorded baseline beyond tolerance, so the baseline "
                    "cannot support a definitive why-not explanation."
                )
    else:
        conflict = None
        classification = CounterfactualClassification.INCONCLUSIVE
        counterfactual_objective = audit.objective_recomputed
        objective_change = None
        explanation = (
            f"The target re-solve ended with {result.termination}; a definitive feasibility or objective comparison "
            "was therefore withheld."
        )

    return CounterfactualAnalysis(
        question_id=question_id,
        question_type="why_not_value",
        variable_id=variable_id,
        requested_target=target,
        baseline_value=baseline_value,
        baseline_objective=baseline_objective,
        classification=classification,
        counterfactual_objective=counterfactual_objective,
        objective_change=objective_change,
        changed_variables=changed,
        affected_constraints=affected,
        solver_results=[result],
        audits=[audit],
        conflict_analysis=conflict if result.termination == "infeasible" else None,
        evidence={
            "target_bound_override": [target, target],
            "comparison_tolerance": tolerance,
            "all_other_variables_reoptimized": True,
        },
        explanation=explanation,
        limitations=limitations,
    )


def analyze_why_value(
    snapshot: ModelSnapshot,
    options: SolverOptions,
    baseline_result: SolverResult,
    baseline_audit: NumericalAudit,
    question_id: str,
    variable_id: str,
) -> CounterfactualAnalysis:
    baseline_value = (baseline_result.variable_values or {}).get(variable_id)
    baseline_objective = baseline_audit.objective_recomputed
    limitations = [
        "The tested range is conditional on the supplied model and the recorded optimality band.",
        "A necessary model value is not a real-world causal explanation or importance ranking.",
    ]
    if snapshot.model_class == "MILP":
        limitations.append("The extrema are attainable endpoints; intermediate values need not be feasible in a MILP.")
    if (
        baseline_result.termination != "optimal"
        or baseline_result.solution_kind != "optimal"
        or baseline_value is None
        or baseline_objective is None
        or not _usable_solution(snapshot, baseline_result, baseline_audit)
    ):
        return CounterfactualAnalysis(
            question_id=question_id,
            question_type="why_value",
            variable_id=variable_id,
            baseline_value=baseline_value,
            baseline_objective=baseline_objective,
            classification=CounterfactualClassification.INCONCLUSIVE,
            evidence={"baseline_termination": baseline_result.termination},
            explanation="An audited optimal baseline is required before testing whether a value is necessary.",
            limitations=limitations,
        )

    band = _optimality_band(snapshot, baseline_objective, options)
    objective_row = {item.id: item.objective_coefficient for item in snapshot.variables if item.objective_coefficient}
    rhs = baseline_objective - snapshot.objective_offset
    if snapshot.objective_sense == "minimize":
        row_lower, row_upper = None, rhs + band
    else:
        row_lower, row_upper = rhs - band, None
    extra_rows = [("analysis:retain_objective", objective_row, row_lower, row_upper)]
    objective = {variable_id: 1.0}
    lower_result, lower_audit = solve_model(
        snapshot,
        options,
        objective_coefficients=objective,
        objective_sense="minimize",
        objective_offset=0.0,
        extra_rows=extra_rows,
    )
    upper_result, upper_audit = solve_model(
        snapshot,
        options,
        objective_coefficients=objective,
        objective_sense="maximize",
        objective_offset=0.0,
        extra_rows=extra_rows,
    )
    def original_objective_within_band(result: SolverResult) -> tuple[bool, float | None]:
        if result.variable_values is None:
            return False, None
        value = snapshot.objective_offset + sum(
            item.objective_coefficient * result.variable_values[item.id]
            for item in snapshot.variables
        )
        if snapshot.objective_sense == "minimize":
            return value <= baseline_objective + band + options.primal_feasibility_tolerance, value
        return value >= baseline_objective - band - options.primal_feasibility_tolerance, value

    lower_band_ok, lower_original_objective = original_objective_within_band(lower_result)
    upper_band_ok, upper_original_objective = original_objective_within_band(upper_result)
    if not (
        lower_result.termination == "optimal"
        and upper_result.termination == "optimal"
        and _usable_solution(snapshot, lower_result, lower_audit)
        and _usable_solution(snapshot, upper_result, upper_audit)
        and lower_band_ok
        and upper_band_ok
    ):
        return CounterfactualAnalysis(
            question_id=question_id,
            question_type="why_value",
            variable_id=variable_id,
            baseline_value=baseline_value,
            baseline_objective=baseline_objective,
            classification=CounterfactualClassification.INCONCLUSIVE,
            solver_results=[lower_result, upper_result],
            audits=[lower_audit, upper_audit],
            evidence={
                "objective_band": band,
                "lower_original_objective": lower_original_objective,
                "upper_original_objective": upper_original_objective,
                "lower_objective_band_check": lower_band_ok,
                "upper_objective_band_check": upper_band_ok,
            },
            explanation="At least one optimal-range re-solve was inconclusive, so value necessity was withheld.",
            limitations=limitations,
        )

    lower_value = (lower_result.variable_values or {})[variable_id]
    upper_value = (upper_result.variable_values or {})[variable_id]
    value_tolerance = (
        options.mip_feasibility_tolerance
        if snapshot.variable_by_id[variable_id].domain != VariableDomain.CONTINUOUS
        else options.primal_feasibility_tolerance + 1e-9 * max(1.0, abs(baseline_value))
    )
    necessary = abs(lower_value - baseline_value) <= value_tolerance and abs(upper_value - baseline_value) <= value_tolerance
    classification = (
        CounterfactualClassification.VALUE_NECESSARY
        if necessary
        else CounterfactualClassification.ALTERNATIVE_OPTIMUM
    )
    if necessary:
        explanation = (
            f"Within the recorded objective band, minimizing and maximizing {variable_id} both retained its value "
            f"at {baseline_value:.10g} within tolerance."
        )
    else:
        explanation = (
            f"Within the recorded objective band, {variable_id} can range from {lower_value:.10g} to "
            f"{upper_value:.10g}; the reported value is therefore not uniquely required."
        )
    return CounterfactualAnalysis(
        question_id=question_id,
        question_type="why_value",
        variable_id=variable_id,
        baseline_value=baseline_value,
        baseline_objective=baseline_objective,
        classification=classification,
        lower_optimal_value=lower_value,
        upper_optimal_value=upper_value,
        solver_results=[lower_result, upper_result],
        audits=[lower_audit, upper_audit],
        evidence={
            "objective_band": band,
            "value_tolerance": value_tolerance,
            "all_other_variables_reoptimized": True,
            "lower_original_objective": lower_original_objective,
            "upper_original_objective": upper_original_objective,
            "lower_objective_band_check": lower_band_ok,
            "upper_objective_band_check": upper_band_ok,
        },
        explanation=explanation,
        limitations=limitations,
    )
