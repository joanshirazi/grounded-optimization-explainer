from __future__ import annotations

from copy import deepcopy
from typing import Any

from .model_io import try_resolve_identifier
from .evidence import analysis_baseline
from .schemas import (
    ClaimAssessment,
    ClaimStatus,
    EvidenceBundle,
    ModelSnapshot,
    Question,
    QuestionsDocument,
    QuestionType,
    SolverOptions,
    SolverResult,
)


RULE_VERSIONS = {
    "model_structure": "2.0.0",
    "solver_termination": "2.0.0",
    "audited_optimal_solution": "2.0.0",
    "variable_value": "2.0.0",
    "constraint_activity": "2.0.0",
    "constraint_slack": "2.0.0",
    "binding_status": "2.0.0",
    "external_result_comparison": "2.0.0",
    "relative_irreducible_row_conflict": "2.0.0",
    "entity_resolution": "1.0.0",
    "capability_availability": "1.0.0",
    "semantic_metadata": "1.0.0",
    "importance_requires_criterion": "2.0.0",
    "variable_domain": "2.0.0",
    "counterfactual_resolve": "2.0.0",
    "validation_assertion": "2.0.0",
    "supplied_solution_audit": "1.0.0",
    "linear_definition": "1.0.0",
    "supplied_context": "1.0.0",
}


def _claim(
    *,
    run_id: str,
    claim_id: str,
    claim_type: str,
    specification: dict[str, Any],
    status: ClaimStatus,
    explanation: str,
    evidence: list[str],
    rule: str,
    checks: dict[str, Any],
    options: SolverOptions,
    limitations: list[str],
    entities: list[str] | None = None,
    assumptions: list[str] | None = None,
    question_id: str | None = None,
) -> ClaimAssessment:
    return ClaimAssessment(
        claim_id=claim_id,
        run_id=run_id,
        claim_type=claim_type,
        entity_ids=entities or [],
        specification=specification,
        status=status,
        explanation=explanation,
        evidence_references=evidence,
        verification_rule_id=rule,
        verification_rule_version=RULE_VERSIONS[rule],
        actual_checks=checks,
        absolute_tolerance=options.primal_feasibility_tolerance,
        relative_tolerance=1e-9,
        assumptions=assumptions or [],
        limitations=limitations,
        question_id=question_id,
    )


def _solution_status(
    result: SolverResult,
    evidence: EvidenceBundle,
    *,
    require_optimal: bool,
) -> tuple[ClaimStatus, str]:
    audit = evidence.numerical_audit
    supplied = evidence.supplied_solution
    if supplied is not None:
        if supplied.status != "accepted":
            status = ClaimStatus.CONTRADICTED if supplied.status == "contradicted" else ClaimStatus.UNAVAILABLE
            return status, supplied.explanation
        if require_optimal and not supplied.agrees_with_independent_optimum:
            return ClaimStatus.UNAVAILABLE, "The supplied solution passed feasibility checks. Agreement with the independent optimum was not established."
        return ClaimStatus.VERIFIED, supplied.explanation
    if not audit.solution_available:
        return ClaimStatus.UNAVAILABLE, "HiGHS did not provide a complete finite decision vector."
    if audit.primal_feasible is not True:
        return ClaimStatus.CONTRADICTED, "The returned vector failed the independent variable-bound or row-feasibility audit."
    if snapshot_model_class(result) == "MILP" and audit.integrality_feasible is not True:
        return ClaimStatus.CONTRADICTED, "The returned vector failed the independent integrality audit."
    if audit.objective_check is None or not audit.objective_check.passed:
        return ClaimStatus.CONTRADICTED, "The recomputed objective did not match the solver-reported objective within tolerance."
    if require_optimal and (result.termination != "optimal" or result.solution_kind != "optimal"):
        return ClaimStatus.UNAVAILABLE, (
            f"HiGHS terminated with {result.termination}; the audited vector is not treated as an optimum."
        )
    if result.solution_kind == "incumbent":
        return ClaimStatus.VERIFIED, (
            "The feasible incumbent passed independent bounds, row, integrality and objective checks; it is not "
            "claimed to be optimal."
        )
    return ClaimStatus.VERIFIED, "The complete solution passed independent bounds, row, integrality and objective checks."


def snapshot_model_class(result: SolverResult) -> str:
    return result.model_class


def build_claims_legacy(
    run_id: str,
    snapshot: ModelSnapshot,
    result: SolverResult,
    evidence: EvidenceBundle,
    questions: QuestionsDocument | None = None,
) -> list[ClaimAssessment]:
    options = result.options
    limitations = [
        "Verification is conditional on the supplied model, data and tolerances; it does not establish real-world validity."
    ]
    claims: list[ClaimAssessment] = []
    claims.append(
        _claim(
            run_id=run_id,
            claim_id="claim:input-provenance",
            claim_type="input_provenance",
            specification=snapshot.source.model_dump(mode="json"),
            status=ClaimStatus.VERIFIED,
            explanation="The path, format, byte size and SHA-256 digest were recorded from the admitted model file.",
            evidence=["model_snapshot.json#/source"],
            rule="model_structure",
            checks={"sha256": snapshot.source.sha256, "size_bytes": snapshot.source.size_bytes},
            options=options,
            limitations=["The hash identifies the supplied bytes; it does not establish semantic correctness."],
        )
    )
    claims.append(
        _claim(
            run_id=run_id,
            claim_id="claim:model-structure",
            claim_type="model_structure",
            specification={
                "variable_count": len(snapshot.variables),
                "constraint_count": len(snapshot.constraints),
                "objective_sense": snapshot.objective_sense,
                "model_class": snapshot.model_class,
                "variable_domains": sorted({item.domain.value for item in snapshot.variables}),
            },
            status=ClaimStatus.VERIFIED,
            explanation="Counts, objective sense and variable domains were read from the normalized admitted model.",
            evidence=["model_snapshot.json#/variables", "model_snapshot.json#/constraints", "model_snapshot.json#/objective_sense"],
            rule="model_structure",
            checks={
                "model_class": snapshot.model_class,
                "all_domains_supported": all(item.domain.value in {"continuous", "integer", "binary"} for item in snapshot.variables),
                "parser_status": snapshot.parser_status,
            },
            options=options,
            limitations=limitations,
        )
    )
    claims.append(
        _claim(
            run_id=run_id,
            claim_id="claim:solver-termination",
            claim_type="solver_termination",
            specification={
                "termination": result.termination,
                "solver": result.solver_name,
                "model_class": result.model_class,
                "solution_kind": result.solution_kind,
                "mip_gap": result.info.get("mip_gap"),
            },
            status=ClaimStatus.VERIFIED,
            explanation="This claim reports the recorded HiGHS termination state without promoting it to a broader model-validity claim.",
            evidence=["solver_result.json#/termination", "solver_result.json#/raw_model_status"],
            rule="solver_termination",
            checks={"termination": result.termination, "raw_model_status": result.raw_model_status},
            options=options,
            limitations=limitations + ["A solver status alone does not establish that the model represents reality."],
        )
    )

    solution_status, solution_reason = _solution_status(
        result, evidence, require_optimal=evidence.supplied_solution is None
    )
    feasible_status, feasible_reason = _solution_status(result, evidence, require_optimal=False)
    objective_value = evidence.numerical_audit.objective_recomputed
    claims.append(
        _claim(
            run_id=run_id,
            claim_id="claim:objective-value",
            claim_type="objective_value",
            specification={
                "value": objective_value,
                "unit": evidence.metadata.model.objective_unit,
                "sense": snapshot.objective_sense,
            },
            status=solution_status,
            explanation=solution_reason,
            evidence=["evidence.json#/numerical_audit/objective_recomputed", "evidence.json#/numerical_audit/objective_check"],
                rule="supplied_solution_audit" if evidence.supplied_solution else "audited_optimal_solution",
            checks={
                "termination": result.termination,
                "primal_feasible": evidence.numerical_audit.primal_feasible,
                "objective_check": (
                    evidence.numerical_audit.objective_check.model_dump(mode="json")
                    if evidence.numerical_audit.objective_check
                    else None
                ),
            },
            options=options,
            limitations=limitations
            + (["No objective unit was supplied; no unit is inferred."] if evidence.metadata.model.objective_unit is None else []),
        )
    )

    variable_audits = {item.variable_id: item for item in evidence.numerical_audit.variables}
    for index, variable in enumerate(snapshot.variables):
        metadata = evidence.metadata.variables.get(variable.id)
        semantic_complete = bool(metadata and metadata.description and metadata.unit)
        claims.append(
            _claim(
                run_id=run_id,
                claim_id=f"claim:variable-definition:{variable.id}",
                claim_type="variable_definition",
                specification={
                    "name": variable.original_name,
                    "label": metadata.label if metadata else None,
                    "description": metadata.description if metadata else None,
                    "unit": metadata.unit if metadata else None,
                    "lower": variable.lower,
                    "upper": variable.upper,
                    "domain": variable.domain.value,
                },
                status=ClaimStatus.VERIFIED if semantic_complete else ClaimStatus.UNAVAILABLE,
                explanation=(
                    "The semantic description and unit were supplied explicitly in validated metadata."
                    if semantic_complete
                    else "A semantic variable explanation was withheld because a description or unit was not supplied."
                ),
                evidence=[
                    f"model_snapshot.json#/variables/{index}",
                    (
                        f"evidence.json#/metadata/variables/{variable.id}"
                        if metadata
                        else "evidence.json#/metadata/variables"
                    ),
                ],
                rule="semantic_metadata",
                checks={
                    "description_supplied": bool(metadata and metadata.description),
                    "unit_supplied": bool(metadata and metadata.unit),
                },
                options=options,
                entities=[variable.id],
                limitations=limitations + ["Metadata is treated as supplied context; the system does not infer domain meaning from names."],
            )
        )
        audit = variable_audits.get(variable.id)
        status = feasible_status if audit is not None else ClaimStatus.UNAVAILABLE
        explanation = feasible_reason if audit is not None else "No complete audited solution value is available for this variable."
        claims.append(
            _claim(
                run_id=run_id,
                claim_id=f"claim:variable:{variable.id}",
                claim_type="variable_value",
                specification={
                    "value": audit.value if audit else None,
                    "name": variable.original_name,
                    "label": metadata.label if metadata else None,
                    "unit": metadata.unit if metadata else None,
                    "lower": variable.lower,
                    "upper": variable.upper,
                    "objective_contribution": audit.objective_contribution if audit else None,
                    "domain": variable.domain.value,
                    "solution_kind": analysis_baseline(result, evidence).solution_kind,
                },
                status=status,
                explanation=explanation,
                evidence=[
                    f"model_snapshot.json#/variables/{index}",
                    (
                        f"evidence.json#/numerical_audit/variables/{index}"
                        if audit
                        else "evidence.json#/numerical_audit/variables"
                    ),
                ],
                rule="variable_value",
                checks={
                    "lower_check": audit.lower_check.model_dump(mode="json") if audit and audit.lower_check else None,
                    "upper_check": audit.upper_check.model_dump(mode="json") if audit and audit.upper_check else None,
                    "integrality_check": (
                        audit.integrality_check.model_dump(mode="json") if audit and audit.integrality_check else None
                    ),
                },
                options=options,
                entities=[variable.id],
                limitations=limitations + (["No variable unit was supplied; no unit is inferred."] if not metadata or not metadata.unit else []),
            )
        )

    constraint_audits = {item.constraint_id: item for item in evidence.numerical_audit.constraints}
    for index, constraint in enumerate(snapshot.constraints):
        metadata = evidence.metadata.constraints.get(constraint.id)
        semantic_complete = bool(metadata and metadata.description and metadata.activity_unit)
        claims.append(
            _claim(
                run_id=run_id,
                claim_id=f"claim:constraint-definition:{constraint.id}",
                claim_type="constraint_definition",
                specification={
                    "name": constraint.original_name,
                    "label": metadata.label if metadata else None,
                    "description": metadata.description if metadata else None,
                    "unit": metadata.activity_unit if metadata else None,
                    "lower": constraint.lower,
                    "upper": constraint.upper,
                },
                status=ClaimStatus.VERIFIED if semantic_complete else ClaimStatus.UNAVAILABLE,
                explanation=(
                    "The semantic description and activity unit were supplied explicitly in validated metadata."
                    if semantic_complete
                    else "A semantic constraint explanation was withheld because a description or activity unit was not supplied."
                ),
                evidence=[
                    f"model_snapshot.json#/constraints/{index}",
                    (
                        f"evidence.json#/metadata/constraints/{constraint.id}"
                        if metadata
                        else "evidence.json#/metadata/constraints"
                    ),
                ],
                rule="semantic_metadata",
                checks={
                    "description_supplied": bool(metadata and metadata.description),
                    "activity_unit_supplied": bool(metadata and metadata.activity_unit),
                },
                options=options,
                entities=[constraint.id],
                limitations=limitations + ["Metadata is treated as supplied context; the system does not infer domain meaning from names."],
            )
        )
        audit = constraint_audits.get(constraint.id)
        status = feasible_status if audit is not None else ClaimStatus.UNAVAILABLE
        explanation = feasible_reason if audit is not None else "No complete audited solution activity is available for this constraint."
        common_evidence = [
            f"model_snapshot.json#/constraints/{index}",
            (
                f"evidence.json#/numerical_audit/constraints/{index}"
                if audit
                else "evidence.json#/numerical_audit/constraints"
            ),
        ]
        claims.append(
            _claim(
                run_id=run_id,
                claim_id=f"claim:activity:{constraint.id}",
                claim_type="constraint_activity",
                specification={
                    "activity": audit.activity if audit else None,
                    "name": constraint.original_name,
                    "label": metadata.label if metadata else None,
                    "unit": metadata.activity_unit if metadata else None,
                    "lower": constraint.lower,
                    "upper": constraint.upper,
                },
                status=status,
                explanation=explanation,
                evidence=common_evidence,
                rule="constraint_activity",
                checks={
                    "lower_check": audit.lower_check.model_dump(mode="json") if audit and audit.lower_check else None,
                    "upper_check": audit.upper_check.model_dump(mode="json") if audit and audit.upper_check else None,
                },
                options=options,
                entities=[constraint.id],
                limitations=limitations + (["No activity unit was supplied; no unit is inferred."] if not metadata or not metadata.activity_unit else []),
            )
        )
        claims.append(
            _claim(
                run_id=run_id,
                claim_id=f"claim:slack:{constraint.id}",
                claim_type="constraint_slack",
                specification={
                    "lower_slack": audit.lower_slack if audit else None,
                    "upper_slack": audit.upper_slack if audit else None,
                    "equality_residual": audit.equality_residual if audit else None,
                    "name": constraint.original_name,
                },
                status=status,
                explanation=explanation,
                evidence=common_evidence,
                rule="constraint_slack",
                checks={"violation": audit.violation if audit else None},
                options=options,
                entities=[constraint.id],
                limitations=limitations,
            )
        )
        claims.append(
            _claim(
                run_id=run_id,
                claim_id=f"claim:binding:{constraint.id}",
                claim_type="constraint_status",
                specification={
                    "binding_lower": audit.binding_lower if audit else None,
                    "binding_upper": audit.binding_upper if audit else None,
                    "name": constraint.original_name,
                },
                status=status,
                explanation=(
                    explanation
                    + " Binding means activity is within the stated feasibility tolerance of a finite bound."
                ),
                evidence=common_evidence,
                rule="binding_status",
                checks={
                    "lower_slack": audit.lower_slack if audit else None,
                    "upper_slack": audit.upper_slack if audit else None,
                    "lower_tolerance": audit.lower_check.tolerance if audit and audit.lower_check else None,
                    "upper_tolerance": audit.upper_check.tolerance if audit and audit.upper_check else None,
                },
                options=options,
                entities=[constraint.id],
                limitations=limitations + ["Binding status does not establish importance, causality or business priority."],
            )
        )

    conflict = evidence.conflict_analysis
    if result.termination == "infeasible" and conflict and conflict.established:
        conflict_status = ClaimStatus.VERIFIED
    else:
        conflict_status = ClaimStatus.UNAVAILABLE
    claims.append(
        _claim(
            run_id=run_id,
            claim_id="claim:relative-conflict",
            claim_type="relative_irreducible_conflict",
            specification={"constraint_ids": conflict.retained_constraint_ids if conflict else []},
            status=conflict_status,
            explanation=(conflict.explanation if conflict else "No conflict analysis is available."),
            evidence=["evidence.json#/conflict_analysis"],
            rule="relative_irreducible_row_conflict",
            checks={
                "solver_termination": result.termination,
                "established": conflict.established if conflict else False,
                "necessity_witness_count": len(conflict.necessity_witnesses) if conflict else 0,
            },
            options=options,
            entities=conflict.retained_constraint_ids if conflict else [],
            assumptions=[conflict.scope] if conflict else [],
            limitations=limitations
            + ["The conflict need not be unique or minimum-cardinality and is not a business root cause."],
        )
    )

    if evidence.external_comparison is not None:
        comparison = evidence.external_comparison
        complete_checks = (
            comparison.model_hash_matches is True
            and comparison.termination_consistent is True
            and comparison.vector_complete is True
            and comparison.identifiers_resolved is True
        )
        agrees = (
            complete_checks
            and comparison.primal_feasible is True
            and (snapshot.model_class == "LP" or comparison.integrality_feasible is True)
            and comparison.supplied_objective_check is not None
            and comparison.supplied_objective_check.passed
            and comparison.optimum_objective_check is not None
            and comparison.optimum_objective_check.passed
        )
        if agrees:
            external_status = ClaimStatus.VERIFIED
        elif comparison.model_hash_matches is False or (
            complete_checks and not agrees and (
                evidence.supplied_solution is None or comparison.optimum_objective_check is not None
                or evidence.supplied_solution.status == "contradicted"
            )
        ):
            external_status = ClaimStatus.CONTRADICTED
        else:
            external_status = ClaimStatus.UNAVAILABLE
        claims.append(
            _claim(
                run_id=run_id,
                claim_id="claim:external-agreement",
                claim_type="external_result_agreement",
                specification={"agrees": agrees},
                status=external_status,
                explanation=comparison.explanation,
                evidence=["external_comparison.json#"],
                rule="external_result_comparison",
                checks=comparison.model_dump(mode="json"),
                options=options,
                limitations=limitations
                + ["Agreement checks the supplied vector and objective, not the external solver implementation."],
            )
        )

    for index, assessment in enumerate(evidence.validation_assessments):
        claims.append(
            _claim(
                run_id=run_id,
                claim_id=f"claim:validation:{assessment.assertion_id}",
                claim_type="validation_result",
                specification={
                    "assertion_id": assessment.assertion_id,
                    "assessment_status": assessment.status,
                    "explanation": assessment.explanation,
                },
                status={
                    "verified": ClaimStatus.VERIFIED,
                    "contradicted": ClaimStatus.CONTRADICTED,
                    "unavailable": ClaimStatus.UNAVAILABLE,
                }[assessment.status],
                explanation=assessment.explanation,
                evidence=[f"evidence.json#/validation_assessments/{index}"],
                rule="validation_assertion",
                checks=assessment.evidence,
                options=options,
                limitations=limitations + ["A supplied validation expectation is evidence only for the check it defines."],
            )
        )

    for index, analysis in enumerate(evidence.counterfactual_analyses):
        status = (
            ClaimStatus.UNAVAILABLE
            if analysis.classification.value == "inconclusive"
            else ClaimStatus.VERIFIED
        )
        claims.append(
            _claim(
                run_id=run_id,
                claim_id=f"claim:counterfactual:{analysis.question_id}",
                claim_type=analysis.question_type,
                specification={
                    "question_id": analysis.question_id,
                    "classification": analysis.classification.value,
                    "variable_id": analysis.variable_id,
                    "baseline_value": analysis.baseline_value,
                    "target_value": analysis.requested_target,
                    "baseline_objective": analysis.baseline_objective,
                    "counterfactual_objective": analysis.counterfactual_objective,
                    "objective_change": analysis.objective_change,
                    "lower_optimal_value": analysis.lower_optimal_value,
                    "upper_optimal_value": analysis.upper_optimal_value,
                    "changed_variables": analysis.changed_variables,
                    "affected_constraints": analysis.affected_constraints,
                    "variable_unit": (
                        evidence.metadata.variables.get(analysis.variable_id).unit
                        if analysis.variable_id and evidence.metadata.variables.get(analysis.variable_id)
                        else None
                    ),
                    "objective_unit": evidence.metadata.model.objective_unit,
                },
                status=status,
                explanation=analysis.explanation,
                evidence=[f"evidence.json#/counterfactual_analyses/{index}"],
                rule="counterfactual_resolve",
                checks=analysis.evidence,
                options=options,
                entities=[analysis.variable_id] if analysis.variable_id else [],
                limitations=analysis.limitations,
                question_id=analysis.question_id,
            )
        )

    if questions:
        base_claims = list(claims)
        for question in questions.questions:
            claims.append(_answer_question(question, base_claims, snapshot, run_id, options, limitations))
    return claims


def build_claims(run_id, snapshot, result, evidence, questions=None):
    """Current catalogue; retain the original rules for historical replay."""
    claims = build_claims_legacy(run_id, snapshot, result, evidence, questions)
    limitations = ["Verification is conditional on the supplied model, data and tolerances; it does not establish real-world validity."]
    context_limit = "Descriptions and units are supplied context, not independently established business meaning."
    supplied = evidence.supplied_solution
    if supplied is not None:
        analyses = {item.question_id: item for item in evidence.counterfactual_analyses}
        for claim in claims:
            if claim.claim_type in {"objective_value", "variable_value", "constraint_activity", "constraint_status", "constraint_slack"}:
                claim.specification["baseline_source"] = "supplied"
                claim.evidence_references.append("evidence.json#/supplied_solution")
                if claim.claim_type == "objective_value":
                    claim.actual_checks.pop("termination", None)
                    claim.actual_checks["matches_independent_optimum"] = supplied.agrees_with_independent_optimum
                    claim.specification["matches_independent_optimum"] = supplied.agrees_with_independent_optimum
                    claim.specification["termination"] = "optimal" if supplied.agrees_with_independent_optimum else "unknown"
                if not supplied.agrees_with_independent_optimum:
                    claim.limitations.append("Independent evidence has not established optimality for the supplied vector.")
                if supplied.status != "accepted":
                    claim.status = ClaimStatus.CONTRADICTED if supplied.status == "contradicted" else ClaimStatus.UNAVAILABLE
                    claim.explanation = supplied.explanation
            if claim.claim_type in {"why_value", "why_not_value"}:
                analysis = analyses[claim.question_id]
                variable = snapshot.variable_by_id.get(analysis.variable_id)
                if variable:
                    claim.specification["name"] = variable.original_name or variable.id
                    claim.evidence_references.append(f"model_snapshot.json#/variables/{variable.index}")
                claim.specification["baseline_source"] = "supplied"
                claim.evidence_references.append("evidence.json#/supplied_solution")
                if analysis.conflict_analysis and analysis.conflict_analysis.established:
                    claim.specification["conflict_rows"] = [
                        snapshot.constraint_by_id[row].original_name or row
                        for row in analysis.conflict_analysis.retained_constraint_ids
                    ]
                    claim.evidence_references.append("model_snapshot.json#/constraints")
                if analysis.changed_variables:
                    changes = []
                    for identifier, change in analysis.changed_variables.items():
                        item = snapshot.variable_by_id[identifier]
                        changes.append({"name": item.original_name or identifier, **change,
                                        "objective_contribution_change": item.objective_coefficient * change["change"]})
                    claim.specification["decision_changes"] = changes
                    claim.evidence_references.append("model_snapshot.json#/variables")
        claims.append(_claim(
            run_id=run_id, claim_id="claim:supplied-solution", claim_type="supplied_solution_audit",
            specification={"solver": supplied.reported.solver.name, "reported_termination": supplied.reported.termination,
                           "matches_independent_optimum": supplied.agrees_with_independent_optimum},
            status={"accepted": ClaimStatus.VERIFIED, "contradicted": ClaimStatus.CONTRADICTED,
                    "unavailable": ClaimStatus.UNAVAILABLE}[supplied.status],
            explanation=supplied.explanation,
            evidence=["evidence.json#/supplied_solution", "evidence.json#/independent_audit", "solver_result.json#"],
            rule="supplied_solution_audit",
            checks={"model_hash_matches": supplied.reported.model_sha256 == snapshot.source.sha256,
                    "bounds_and_rows_pass": supplied.audit.primal_feasible,
                    "integrality_pass": supplied.audit.integrality_feasible,
                    "objective_check": supplied.audit.objective_check.model_dump(mode="json") if supplied.audit.objective_check else None,
                    "matches_independent_optimum": supplied.agrees_with_independent_optimum},
            options=result.options, limitations=limitations + ["The uploaded termination is attributed to the supplied solver record."],
        ))
    for claim in claims:
        if claim.claim_type not in {"variable_definition", "constraint_definition"}:
            continue
        entity_id = claim.entity_ids[0]
        entity = (snapshot.variable_by_id if claim.claim_type == "variable_definition" else snapshot.constraint_by_id)[entity_id]
        claim.status = ClaimStatus.VERIFIED
        claim.verification_rule_id = "linear_definition"
        claim.verification_rule_version = RULE_VERSIONS["linear_definition"]
        claim.explanation = "Domain/bounds or linear coefficients and row bounds match the normalized model. Optional metadata is attributed supplied context."
        if claim.claim_type == "constraint_definition":
            claim.specification["coefficients"] = dict(entity.coefficients)
            claim.entity_ids += list(entity.coefficients)
        claim.actual_checks.update({"mathematical_definition_available": True, "model_entity_id": entity_id})
        claim.limitations = limitations + [context_limit]
        if not claim.specification.get("description"):
            claim.limitations.append("No semantic description was supplied; no business meaning is inferred.")
        if not claim.specification.get("unit"):
            claim.limitations.append("No unit was supplied; no unit is inferred.")
    objective = {"sense": snapshot.objective_sense, "constant": snapshot.objective_offset,
                 "coefficients": {v.id: v.objective_coefficient for v in snapshot.variables},
                 "unit": evidence.metadata.model.objective_unit}
    claims.append(_claim(run_id=run_id, claim_id="claim:objective-definition", claim_type="objective_definition",
                         specification=objective, status=ClaimStatus.VERIFIED,
                         explanation="Objective sense, constant and coefficient vector match the normalized linear objective.",
                         evidence=["model_snapshot.json#/objective_sense", "model_snapshot.json#/objective_offset", "model_snapshot.json#/variables"],
                         rule="linear_definition", checks={"sense": snapshot.objective_sense, "coefficient_count": len(snapshot.variables),
                                                          "constant": snapshot.objective_offset}, options=result.options,
                         entities=[v.id for v in snapshot.variables],
                         limitations=limitations + (["No objective unit was supplied; no unit is inferred."] if not objective["unit"] else [])))
    context = evidence.metadata.model
    claims.append(_claim(run_id=run_id, claim_id="claim:model-context", claim_type="model_context",
                         specification={"title": context.title, "description": context.description},
                         status=ClaimStatus.VERIFIED if context.title or context.description else ClaimStatus.UNAVAILABLE,
                         explanation=("The title/description is present in supplied validated metadata; its presence, not its real-world truth, is verified."
                                      if context.title or context.description else "No model title or domain description was supplied. A mathematical overview is still available."),
                         evidence=["evidence.json#/metadata/model"], rule="supplied_context",
                         checks={"title_supplied": bool(context.title), "description_supplied": bool(context.description)},
                         options=result.options, assumptions=list(context.assumptions), limitations=[context_limit]))
    for claim in claims:
        if claim.claim_type == "variable_value":
            claim.specification["objective_unit"] = context.objective_unit
        if claim.claim_type == "solver_termination":
            claim.specification.update({"dual_bound": result.info.get("mip_dual_bound"),
                                        "node_count": result.info.get("mip_node_count"),
                                        "mip_relative_gap_tolerance": result.options.mip_relative_gap})
            claim.evidence_references += ["solver_result.json#/info", "solver_result.json#/options"]
    # Recreate routed question copies after updating mathematical definitions.
    claims = [c for c in claims if c.claim_type != "question_answer"]
    if questions:
        base = list(claims)
        claims += [_answer_question(q, base, snapshot, run_id, result.options, limitations) for q in questions.questions]
    return claims


def _answer_question(
    question: Question,
    claims: list[ClaimAssessment],
    snapshot: ModelSnapshot,
    run_id: str,
    options: SolverOptions,
    limitations: list[str],
) -> ClaimAssessment:
    target: ClaimAssessment | None = None
    resolution_error: str | None = None
    if question.type in {QuestionType.MODEL_STRUCTURE, QuestionType.MODEL_OVERVIEW}:
        target = next(item for item in claims if item.claim_type == "model_structure")
    elif question.type == QuestionType.OBJECTIVE:
        target = next(item for item in claims if item.claim_type == "objective_value")
    elif question.type == QuestionType.INFEASIBILITY:
        target = next(item for item in claims if item.claim_type == "relative_irreducible_conflict")
    elif question.type == QuestionType.VARIABLE_VALUE:
        entity_id, resolution_error = try_resolve_identifier(question.entity or "", snapshot.variables)
        if entity_id:
            target = next(item for item in claims if item.claim_type == "variable_value" and entity_id in item.entity_ids)
    elif question.type in {QuestionType.CONSTRAINT_ACTIVITY, QuestionType.CONSTRAINT_STATUS}:
        entity_id, resolution_error = try_resolve_identifier(question.entity or "", snapshot.constraints)
        desired_type = "constraint_activity" if question.type == QuestionType.CONSTRAINT_ACTIVITY else "constraint_status"
        if entity_id:
            target = next(item for item in claims if item.claim_type == desired_type and entity_id in item.entity_ids)
    elif question.type in {QuestionType.WHY_VALUE, QuestionType.WHY_NOT_VALUE}:
        target = next(
            (
                item
                for item in claims
                if item.claim_type == question.type.value and item.question_id == question.id
            ),
            None,
        )

    if target is None:
        return _claim(
            run_id=run_id,
            claim_id=f"question:{question.id}",
            claim_type="question_answer",
            specification={"question": question.text, "answer": None},
            status=ClaimStatus.UNAVAILABLE,
            explanation=resolution_error or "No recorded evidence rule can answer this question.",
            evidence=["questions.json#", "model_snapshot.json#"],
            rule="entity_resolution" if resolution_error else "capability_availability",
            checks={"entity": question.entity, "resolution_error": resolution_error},
            options=options,
            limitations=limitations,
            question_id=question.id,
        )
    copied = target.model_copy(deep=True)
    copied.claim_id = f"question:{question.id}"
    copied.claim_type = "question_answer"
    copied.question_id = question.id
    copied.specification = {"question": question.text, "answer_claim_type": target.claim_type, **deepcopy(target.specification)}
    return copied


def assess_importance_request(
    run_id: str,
    entity_id: str,
    available_evidence: list[str],
    options: SolverOptions,
) -> ClaimAssessment:
    """Bounded rule used when zero slack is offered as proof of 'importance'."""
    binding_available = any("#/numerical_audit/constraints/" in reference for reference in available_evidence)
    return _claim(
        run_id=run_id,
        claim_id=f"claim:importance:{entity_id}",
        claim_type="importance",
        specification={"entity_id": entity_id, "requested_inference": "important"},
        status=ClaimStatus.UNSUPPORTED,
        explanation=(
            ("The available activity or slack evidence can establish binding status but not importance. A defined " if binding_available else
             "No audited activity or slack evidence was available for binding. Even binding would not establish importance. A defined ")
            + "importance criterion and corresponding analysis, such as an admissible perturbation or value measure, "
            "would be needed."
        ),
        evidence=available_evidence,
        rule="importance_requires_criterion",
        checks={"binding_evidence_available": binding_available, "importance_criterion_available": False},
        options=options,
        entities=[entity_id],
        limitations=["Binding is a mathematical status, not a measure of causal or business importance."],
    )
