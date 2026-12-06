from __future__ import annotations

from .model_io import resolve_external_vector
from .schemas import (
    CheckResult,
    ExternalComparison,
    ExternalResults,
    ModelSnapshot,
    NumericalAudit,
    SolverOptions,
    SolverResult,
    SuppliedSolutionAudit,
    EvidenceBundle,
)
from .solver import audit_vector


def audit_supplied_solution(external, snapshot, independent_result, independent_audit):
    """Audit the uploaded vector independently of its reported solver status."""
    options = independent_result.options
    empty = NumericalAudit(solution_available=False)
    if external.model_sha256 != snapshot.source.sha256:
        return SuppliedSolutionAudit(reported=external, status="contradicted", audit=empty,
                                     explanation="The uploaded result belongs to a different model hash.")
    values, errors = resolve_external_vector(external, snapshot)
    missing = sorted(set(snapshot.variable_by_id) - set(values))
    if errors or missing:
        detail = "; ".join([*errors, *(f"Missing {item}" for item in missing)])
        return SuppliedSolutionAudit(reported=external, status="unavailable", audit=empty,
                                     explanation=f"The submitted decision vector is incomplete or unresolved. {detail}")
    audit = audit_vector(snapshot, values, external.objective_value, options)
    failures = []
    if audit.primal_feasible is not True:
        failures.append("a variable bound or constraint failed")
    if snapshot.model_class == "MILP" and audit.integrality_feasible is not True:
        failures.append("an integer or binary value failed")
    if not audit.objective_check or not audit.objective_check.passed:
        failures.append("the stated objective disagreed with the recomputed value")
    if failures:
        return SuppliedSolutionAudit(reported=external, status="contradicted", resolved_values=values, audit=audit,
                                     explanation="The submitted solution failed its audit: " + "; ".join(failures) + ".")
    if external.termination.strip().lower() == "infeasible":
        return SuppliedSolutionAudit(
            reported=external, status="contradicted", resolved_values=values, audit=audit,
            explanation="The uploaded status reports infeasibility, but its decision vector passes the feasibility audit.",
        )
    supplied_obj = audit.objective_recomputed
    independent_obj = independent_audit.objective_recomputed
    agrees = (
        independent_result.termination == "optimal" and independent_result.solution_kind == "optimal"
        and independent_audit.primal_feasible is True and independent_audit.integrality_feasible is not False
        and independent_audit.objective_check is not None and independent_audit.objective_check.passed
        and supplied_obj is not None and independent_obj is not None
        and _objective_check(supplied_obj, independent_obj, options).passed
    )
    return SuppliedSolutionAudit(
        reported=external, status="accepted", resolved_values=values, audit=audit,
        agrees_with_independent_optimum=agrees,
        explanation="The submitted decisions passed the bounds, row, integrality and objective checks.",
    )


def selected_audit(supplied: SuppliedSolutionAudit | None, independent: NumericalAudit) -> NumericalAudit:
    if supplied is None:
        return independent
    return supplied.audit if supplied.status == "accepted" else NumericalAudit(solution_available=False)


def analysis_baseline(independent: SolverResult, evidence: EvidenceBundle) -> SolverResult:
    """Adapt the selected vector to the existing analysis operations without changing the saved solver result."""
    supplied = evidence.supplied_solution
    if supplied is None:
        return independent
    accepted = supplied.status == "accepted"
    agrees = accepted and supplied.agrees_with_independent_optimum
    return independent.model_copy(update={
        "solver_name": supplied.reported.solver.name,
        "solution_kind": "optimal" if agrees else "incumbent" if accepted else "none",
        "termination": "optimal" if agrees else "unknown",
        "variable_values": supplied.resolved_values if accepted else None,
        "objective_value_reported": supplied.reported.objective_value if accepted else None,
        "solution_value_valid": accepted,
    })


def _objective_check(value: float, reference: float, options: SolverOptions) -> CheckResult:
    tolerance = options.primal_feasibility_tolerance + 1e-9 * max(1.0, abs(value), abs(reference))
    residual = value - reference
    return CheckResult(
        passed=abs(residual) <= tolerance,
        value=value,
        comparator="==",
        reference=reference,
        residual=residual,
        tolerance=tolerance,
    )


def compare_external_results(
    external: ExternalResults,
    snapshot: ModelSnapshot,
    independent_audit: NumericalAudit,
    options: SolverOptions,
    *,
    independent_result: SolverResult | None = None,
) -> ExternalComparison:
    if external.model_sha256 != snapshot.source.sha256:
        return ExternalComparison(
            supplied=True,
            model_hash_matches=False,
            explanation=(
                "The supplied result names a different model hash, so no numerical values were admitted as "
                "evidence for this run."
            ),
            evidence={
                "expected_model_sha256": snapshot.source.sha256,
                "supplied_model_sha256": external.model_sha256,
            },
        )

    resolved, errors = resolve_external_vector(external, snapshot)
    expected_ids = {item.id for item in snapshot.variables}
    complete = not errors and set(resolved) == expected_ids
    if not complete:
        missing = sorted(expected_ids - set(resolved))
        return ExternalComparison(
            supplied=True,
            model_hash_matches=True,
            vector_complete=False,
            identifiers_resolved=not errors,
            explanation=(
                "The supplied decision vector could not be assessed because it was incomplete or contained "
                "unresolved identifiers."
            ),
            evidence={"resolution_errors": errors, "missing_variable_ids": missing},
        )

    external_audit = audit_vector(snapshot, resolved, external.objective_value, options)
    termination_consistent = external.termination.strip().lower() == "optimal"
    supplied_objective_check = external_audit.objective_check
    optimum_check = None
    optimal = independent_result is None or (
        independent_result.termination == "optimal" and independent_result.solution_kind == "optimal"
    )
    if (optimal and independent_audit.primal_feasible is True
            and independent_audit.integrality_feasible is not False
            and independent_audit.objective_check is not None and independent_audit.objective_check.passed
            and independent_audit.objective_recomputed is not None and external_audit.objective_recomputed is not None):
        optimum_check = _objective_check(
            external_audit.objective_recomputed,
            independent_audit.objective_recomputed,
            options,
        )
    agrees = (
        termination_consistent
        and external_audit.solution_available
        and external_audit.primal_feasible is True
        and (snapshot.model_class == "LP" or external_audit.integrality_feasible is True)
        and supplied_objective_check is not None
        and supplied_objective_check.passed
        and optimum_check is not None
        and optimum_check.passed
    )
    if agrees:
        explanation = (
            "The supplied vector is complete and feasible, its stated objective matches the recomputed objective, "
            "and that objective agrees with the independently obtained HiGHS optimum. This does not certify the "
            "external solver or require the decision vectors to be identical."
        )
    elif optimum_check is None and external_audit.primal_feasible is True and supplied_objective_check and supplied_objective_check.passed:
        explanation = "The submitted vector passed the primal and objective checks. An independent optimum comparison is unavailable."
    else:
        explanation = (
            "The supplied result conflicts with at least one independent check: its stated termination, vector "
            "feasibility, stated objective, or the independently obtained HiGHS optimum."
        )
    return ExternalComparison(
        supplied=True,
        model_hash_matches=True,
        termination_consistent=termination_consistent,
        vector_complete=True,
        identifiers_resolved=True,
        primal_feasible=external_audit.primal_feasible,
        integrality_feasible=external_audit.integrality_feasible,
        objective_recomputed=external_audit.objective_recomputed,
        supplied_objective_check=supplied_objective_check,
        optimum_objective_check=optimum_check,
        explanation=explanation,
        evidence={
            "external_solver": external.solver.model_dump(mode="json"),
            "external_termination": external.termination,
            "maximum_primal_violation": external_audit.maximum_violation,
            "maximum_integrality_violation": external_audit.maximum_integrality_violation,
        },
    )
