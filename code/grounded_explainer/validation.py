from __future__ import annotations

from .model_io import InputValidationError, resolve_identifier
from .schemas import (
    CheckResult,
    ModelSnapshot,
    NumericalAudit,
    SolverOptions,
    SolverResult,
    ValidationAssessment,
    ValidationCheckType,
    ValidationDocument,
    VariableDomain,
)
from .solver import solve_model


def _interval_check(
    value: float,
    minimum: float | None,
    maximum: float | None,
    tolerance: float,
) -> CheckResult:
    lower_ok = minimum is None or value >= minimum - tolerance
    upper_ok = maximum is None or value <= maximum + tolerance
    if not lower_ok:
        reference = float(minimum)
        residual = value - reference
    elif not upper_ok:
        reference = float(maximum)
        residual = float(maximum) - value
    else:
        reference = value
        residual = 0.0
    left = "-infinity" if minimum is None else f"{minimum:.10g}"
    right = "infinity" if maximum is None else f"{maximum:.10g}"
    return CheckResult(
        passed=lower_ok and upper_ok,
        value=value,
        comparator=f"in [{left}, {right}]",
        reference=reference,
        residual=residual,
        tolerance=tolerance,
    )


def _status(check: CheckResult) -> str:
    return "verified" if check.passed else "contradicted"


def _base_evidence(assertion: object) -> dict[str, object]:
    return {
        "source": getattr(assertion, "source"),
        "description": getattr(assertion, "description"),
        "assumptions": list(getattr(assertion, "assumptions")),
    }


def evaluate_validation(
    document: ValidationDocument | None,
    snapshot: ModelSnapshot,
    solver_result: SolverResult,
    audit: NumericalAudit,
    options: SolverOptions,
    *,
    attributable_termination: str | None = None,
) -> list[ValidationAssessment]:
    if document is None:
        return []
    results: list[ValidationAssessment] = []
    variable_audits = {item.variable_id: item for item in audit.variables}
    constraint_audits = {item.constraint_id: item for item in audit.constraints}

    for assertion in document.assertions:
        evidence = _base_evidence(assertion)
        if assertion.type == ValidationCheckType.EXPECTED_TERMINATION:
            expected = str(assertion.expected_text).strip().lower()
            observed = attributable_termination if attributable_termination is not None else solver_result.termination
            passed = observed.strip().lower() == expected
            evidence.update({"expected": expected, "actual": observed})
            if attributable_termination is not None:
                evidence["termination_source"] = "supplied solver record"
            results.append(
                ValidationAssessment(
                    assertion_id=assertion.id,
                    status="verified" if passed else "contradicted",
                    explanation=(
                        "The recorded solver termination matched the supplied expectation."
                        if passed
                        else "The recorded solver termination did not match the supplied expectation."
                    ),
                    evidence=evidence,
                )
            )
            continue

        if assertion.type == ValidationCheckType.EXPECTED_MODEL_CLASS:
            expected = str(assertion.expected_text).strip().upper()
            passed = snapshot.model_class == expected
            evidence.update({"expected": expected, "actual": snapshot.model_class})
            results.append(
                ValidationAssessment(
                    assertion_id=assertion.id,
                    status="verified" if passed else "contradicted",
                    explanation=(
                        "The parsed model class matched the supplied expectation."
                        if passed
                        else "The parsed model class did not match the supplied expectation."
                    ),
                    evidence=evidence,
                )
            )
            continue

        if assertion.type == ValidationCheckType.OBJECTIVE_INTERVAL:
            if (audit.objective_recomputed is None or
                (attributable_termination is None and solver_result.solution_kind != "optimal")):
                results.append(
                    ValidationAssessment(
                        assertion_id=assertion.id,
                        status="unavailable",
                        explanation="An audited optimal objective was unavailable for the interval check.",
                        evidence={**evidence, "termination": solver_result.termination},
                    )
                )
                continue
            check = _interval_check(
                audit.objective_recomputed,
                assertion.minimum,
                assertion.maximum,
                assertion.tolerance,
            )
            results.append(
                ValidationAssessment(
                    assertion_id=assertion.id,
                    status=_status(check),
                    explanation=(
                        "The audited objective lies within the supplied interval."
                        if check.passed
                        else "The audited objective lies outside the supplied interval."
                    ),
                    evidence=evidence,
                    check=check,
                )
            )
            continue

        if assertion.type in {
            ValidationCheckType.VARIABLE_INTERVAL,
            ValidationCheckType.CONSTRAINT_ACTIVITY_INTERVAL,
        }:
            items = snapshot.variables if assertion.type == ValidationCheckType.VARIABLE_INTERVAL else snapshot.constraints
            try:
                entity_id = resolve_identifier(assertion.entity or "", items, "validation entity")
            except InputValidationError as exc:
                raise InputValidationError(f"Validation assertion {assertion.id}: {exc}") from exc
            value = (
                variable_audits.get(entity_id).value
                if entity_id in variable_audits
                else constraint_audits.get(entity_id).activity
                if entity_id in constraint_audits
                else None
            )
            if value is None:
                results.append(
                    ValidationAssessment(
                        assertion_id=assertion.id,
                        status="unavailable",
                        explanation="The requested audited value was unavailable.",
                        evidence={**evidence, "entity_id": entity_id},
                    )
                )
                continue
            check = _interval_check(value, assertion.minimum, assertion.maximum, assertion.tolerance)
            results.append(
                ValidationAssessment(
                    assertion_id=assertion.id,
                    status=_status(check),
                    explanation=(
                        "The audited entity value lies within the supplied interval."
                        if check.passed
                        else "The audited entity value lies outside the supplied interval."
                    ),
                    evidence={**evidence, "entity_id": entity_id},
                    check=check,
                )
            )
            continue

        overrides: dict[str, tuple[float | None, float | None]] = {}
        invalid: str | None = None
        for change in assertion.scenario_changes:
            try:
                variable_id = resolve_identifier(change.variable, snapshot.variables, "scenario variable")
            except InputValidationError as exc:
                raise InputValidationError(f"Validation assertion {assertion.id}: {exc}") from exc
            variable = snapshot.variable_by_id[variable_id]
            lower = change.fixed_value if change.fixed_value is not None else change.lower
            upper = change.fixed_value if change.fixed_value is not None else change.upper
            if lower is None:
                lower = variable.lower
            if upper is None:
                upper = variable.upper
            if lower is not None and upper is not None and lower > upper:
                invalid = f"Scenario bounds for {variable_id} are inconsistent."
                break
            if variable.domain != VariableDomain.CONTINUOUS:
                for value in (lower, upper):
                    if value is not None and abs(value - round(value)) > options.mip_feasibility_tolerance:
                        invalid = f"Scenario bounds for {variable_id} violate integrality."
                        break
            overrides[variable_id] = (lower, upper)
        if invalid:
            results.append(
                ValidationAssessment(
                    assertion_id=assertion.id,
                    status="unavailable",
                    explanation=invalid,
                    evidence=evidence,
                )
            )
            continue
        scenario_result, scenario_audit = solve_model(snapshot, options, variable_bound_overrides=overrides)
        if scenario_result.solution_kind != "optimal" or scenario_audit.objective_recomputed is None:
            results.append(
                ValidationAssessment(
                    assertion_id=assertion.id,
                    status="unavailable",
                    explanation="The scenario did not produce an audited optimal objective.",
                    evidence={**evidence, "overrides": overrides, "termination": scenario_result.termination},
                    scenario_solver_result=scenario_result,
                    scenario_audit=scenario_audit,
                )
            )
            continue
        check = _interval_check(
            scenario_audit.objective_recomputed,
            assertion.minimum,
            assertion.maximum,
            assertion.tolerance,
        )
        results.append(
            ValidationAssessment(
                assertion_id=assertion.id,
                status=_status(check),
                explanation=(
                    "The audited scenario objective lies within the supplied interval."
                    if check.passed
                    else "The audited scenario objective lies outside the supplied interval."
                ),
                evidence={**evidence, "overrides": overrides},
                check=check,
                scenario_solver_result=scenario_result,
                scenario_audit=scenario_audit,
            )
        )
    return results
