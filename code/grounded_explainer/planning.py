from __future__ import annotations

import json
import os
from typing import Any, Protocol

from .schemas import (
    ClaimAssessment,
    ClaimStatus,
    DetailLevel,
    ExplanationPlan,
    ProviderRecord,
    SectionPlan,
    SectionType,
)


GLOSSARY = {
    "activity": "The value of a constraint's left-hand side at the reported solution.",
    "binding": "A constraint whose activity is within tolerance of one of its finite bounds.",
    "slack": "The numerical distance from a constraint activity to a finite bound.",
    "relative_irreducible_row_conflict": (
        "A row set that remains infeasible with the original variable bounds fixed, while removing any retained row "
        "produces an audited feasible witness. It need not be unique or smallest."
    ),
    "primal_feasible": "A decision vector that satisfies the recorded variable bounds and row bounds within tolerance.",
    "integrality": "A requirement that an integer or binary decision takes a whole-number value within the recorded tolerance.",
    "mip_gap": (
        "The relative difference between the best feasible integer objective and the solver's best bound. "
        "A nonzero gap means optimality has not been established exactly."
    ),
    "counterfactual_resolve": (
        "A controlled re-solve in which one decision or condition is changed while all other decisions are optimized again."
    ),
}


class ExplanationProvider(Protocol):
    def plan(
        self,
        audience_profile: str,
        question_texts: list[str],
        allowed_claim_catalog: list[dict[str, Any]],
    ) -> tuple[ExplanationPlan, dict[str, Any]]: ...


class OpenAIExplanationProvider:
    def __init__(self, model: str) -> None:
        self.model = model

    def plan(
        self,
        audience_profile: str,
        question_texts: list[str],
        allowed_claim_catalog: list[dict[str, Any]],
    ) -> tuple[ExplanationPlan, dict[str, Any]]:
        from openai import OpenAI

        client = OpenAI()
        payload = {
            "audience": audience_profile,
            "questions": question_texts,
            "allowed_claims": allowed_claim_catalog,
            "allowed_glossary_entries": sorted(GLOSSARY),
        }
        response = client.responses.parse(
            model=self.model,
            instructions=(
                "Plan a practitioner-facing optimization report. Return only the strict structured plan. "
                "Use only supplied claim IDs and glossary IDs. Do not calculate, paraphrase facts, add prose, "
                "or include any claim not present in the allowed catalogue."
            ),
            input=json.dumps(payload, sort_keys=True),
            text_format=ExplanationPlan,
            store=False,
        )
        if getattr(response, "status", None) != "completed":
            raise ValueError(f"OpenAI response did not complete: {getattr(response, 'status', None)}")
        parsed = response.output_parsed
        if parsed is None:
            raise ValueError("OpenAI response contained no parsed explanation plan")
        record = {
            "schema_version": 1,
            "provider": "openai",
            "model": self.model,
            "prompt_version": "explanation-planner/1.0.0",
            "schema_name": "ExplanationPlan",
            "request_id": getattr(response, "id", None),
            "response_status": getattr(response, "status", None),
            "selected_claim_ids": [claim_id for section in parsed.sections for claim_id in section.claim_ids],
        }
        return parsed, record


def deterministic_plan(claims: list[ClaimAssessment]) -> ExplanationPlan:
    verified = [item for item in claims if item.status == ClaimStatus.VERIFIED]
    groups: list[tuple[SectionType, set[str], list[str]]] = [
        (SectionType.PROVENANCE, {"input_provenance"}, []),
        (SectionType.MODEL_OVERVIEW, {"model_context", "model_structure", "objective_definition", "variable_definition", "constraint_definition"}, []),
        (SectionType.SOLVER_OUTCOME, {"solver_termination", "supplied_solution_audit"}, ["primal_feasible"]),
        (SectionType.SOLUTION, {"objective_value", "variable_value"}, []),
        (
            SectionType.CONSTRAINTS,
            {"constraint_activity", "constraint_slack", "constraint_status"},
            ["activity", "slack", "binding"],
        ),
        (
            SectionType.ANALYSIS,
            {"why_value", "why_not_value"},
            ["counterfactual_resolve", "integrality", "mip_gap"],
        ),
        (
            SectionType.VALIDATION,
            {"validation_result"},
            [],
        ),
        (
            SectionType.INFEASIBILITY,
            {"relative_irreducible_conflict"},
            ["relative_irreducible_row_conflict"],
        ),
        (SectionType.EXTERNAL_RESULTS, {"external_result_agreement"}, []),
        (SectionType.QUESTIONS, {"question_answer"}, []),
    ]
    sections: list[SectionPlan] = []
    for section_type, claim_types, glossary in groups:
        ids = [item.claim_id for item in verified if item.claim_type in claim_types]
        if ids:
            sections.append(
                SectionPlan(
                    section_type=section_type,
                    claim_ids=ids,
                    detail_level=DetailLevel.STANDARD,
                    glossary_entries=glossary,
                )
            )
    return ExplanationPlan(sections=sections)


def validate_plan(plan: ExplanationPlan, claims: list[ClaimAssessment], run_id: str) -> None:
    catalog = {item.claim_id: item for item in claims}
    selected: list[str] = []
    for section in plan.sections:
        for glossary_id in section.glossary_entries:
            if glossary_id not in GLOSSARY:
                raise ValueError(f"Unknown glossary entry: {glossary_id}")
        for claim_id in section.claim_ids:
            if claim_id not in catalog:
                raise ValueError(f"Unknown claim ID: {claim_id}")
            claim = catalog[claim_id]
            if claim.run_id != run_id:
                raise ValueError(f"Claim belongs to another run: {claim_id}")
            if claim.status != ClaimStatus.VERIFIED:
                raise ValueError(f"Non-verified claim cannot be presented as established: {claim_id}")
            selected.append(claim_id)
    if len(selected) != len(set(selected)):
        raise ValueError("Explanation plan contains duplicated claim IDs")


def create_plan(
    claims: list[ClaimAssessment],
    run_id: str,
    question_texts: list[str],
    requested_provider: str,
    requested_model: str | None,
) -> tuple[ExplanationPlan, ProviderRecord, dict[str, Any] | None]:
    fallback = deterministic_plan(claims)
    validate_plan(fallback, claims, run_id)
    if requested_provider == "none":
        return (
            fallback,
            ProviderRecord(requested_provider="none", used_provider="deterministic"),
            None,
        )
    if not requested_model:
        raise ValueError("--llm-model is required when --llm-provider openai is selected")

    record: dict[str, Any] = {
        "schema_version": 1,
        "provider": "openai",
        "model": requested_model,
        "prompt_version": "explanation-planner/1.0.0",
        "schema_name": "ExplanationPlan",
    }
    if not os.environ.get("OPENAI_API_KEY"):
        reason = "OPENAI_API_KEY is not set"
        record.update({"response_status": "fallback", "fallback_reason": reason, "selected_claim_ids": []})
        return (
            fallback,
            ProviderRecord(
                requested_provider="openai",
                requested_model=requested_model,
                used_provider="deterministic",
                fallback_reason=reason,
            ),
            record,
        )

    allowed = [
        {
            "claim_id": item.claim_id,
            "claim_type": item.claim_type,
            "entity_ids": item.entity_ids,
            "status": item.status.value,
        }
        for item in claims
        if item.status == ClaimStatus.VERIFIED
    ]
    try:
        plan, record = OpenAIExplanationProvider(requested_model).plan("practitioner", question_texts, allowed)
        validate_plan(plan, claims, run_id)
        return (
            plan,
            ProviderRecord(
                requested_provider="openai",
                requested_model=requested_model,
                used_provider="openai",
            ),
            record,
        )
    except Exception as exc:  # provider errors must not block deterministic reporting
        reason = f"{type(exc).__name__}: {exc}"
        record.update({"response_status": "fallback", "fallback_reason": reason, "selected_claim_ids": []})
        return (
            fallback,
            ProviderRecord(
                requested_provider="openai",
                requested_model=requested_model,
                used_provider="deterministic",
                fallback_reason=reason,
            ),
            record,
        )
