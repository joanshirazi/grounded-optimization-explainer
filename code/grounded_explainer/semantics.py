"""Bounded, versioned consistency checks. Not an unrestricted prose truth prover."""
from __future__ import annotations

import math
import re
from typing import Any

from .schemas import AtomicExplanationUnit, ClaimAssessment


def numeric_fields(claim: ClaimAssessment) -> list[dict[str, Any]]:
    """Only declared semantic fields, never arbitrary numbers buried in audit checks."""
    result = []
    objective = {"baseline_objective", "counterfactual_objective", "objective_change"}
    excluded = {"changed_variables", "affected_constraints"}
    for field, value in claim.specification.items():
        if field in excluded or isinstance(value, bool) or not isinstance(value, (float, int)):
            continue
        if not math.isfinite(value):
            continue
        spec = claim.specification
        unit = (spec.get("objective_unit") if field in objective or (field == 'objective_contribution' and 'objective_unit' in spec) else
                spec.get("variable_unit", spec.get("unit")))
        if field in {"variable_count", "constraint_count", "size_bytes"}:
            unit = None
        result.append({"source_field": f"specification.{field}", "semantic_role": field,
                       "value": float(value), "unit": unit})
    return result


def checks(unit: AtomicExplanationUnit, claim: ClaimAssessment) -> list[str]:
    reasons = []
    fields = {f["source_field"]: f for f in numeric_fields(claim)}
    for mention in unit.numeric_mentions:
        field = fields.get(mention.source_field)
        if field is None or mention.semantic_role != field["semantic_role"]:
            reasons.append("numeric assertion lacks an exact source field and semantic role")
            continue
        tolerance = claim.absolute_tolerance + claim.relative_tolerance * max(1.0, abs(field["value"]))
        if abs(mention.value - field["value"]) > tolerance or mention.unit != field["unit"]:
            reasons.append("numeric assertion conflicts with its designated evidence field")
    text = unit.text.casefold()
    for mention in unit.numeric_mentions:
        literal = re.escape(mention.text.casefold())
        if mention.semantic_role in {"lower", "lower_optimal_value"} and re.search(r"(?:at most|no more than|below)\s+" + literal, text):
            reasons.append("lower-bound evidence expressed with an upper-bound comparison")
        if mention.semantic_role in {"upper", "upper_optimal_value"} and re.search(r"(?:at least|no less than|above)\s+" + literal, text):
            reasons.append("upper-bound evidence expressed with a lower-bound comparison")
        if mention.semantic_role == "value" and re.search(r"(?:is|was|equals?)\s+(?:not|never)\s+(?:equal to\s+)?" + literal, text):
            reasons.append("verified value is negated in prose")
    spec = claim.specification
    sense = spec.get("sense", spec.get("objective_sense"))
    if sense == "maximize" and re.search(r"\bminimi[sz](?:e[sd]?|ing|ation)\b", text):
        reasons.append("objective sense contradicts maximize")
    if sense == "minimize" and re.search(r"\bmaximi[sz](?:e[sd]?|ing|ation)\b", text):
        reasons.append("objective sense contradicts minimize")
    # Entity-like tokens must identify this claim, not just some entity in the model.
    for entity in re.findall(r"\b(?:var|row):\d+\b", unit.text):
        if entity not in claim.entity_ids:
            reasons.append("prose names an entity outside the cited claim")
    name = spec.get("name")
    if name and claim.claim_type in {"variable_value", "variable_definition"}:
        if re.search(r"\b(?:variable|decision)\s+([A-Za-z_]\w*)\s+(?:is|was|equals)", unit.text, re.I):
            stated = re.search(r"\b(?:variable|decision)\s+([A-Za-z_]\w*)\s+(?:is|was|equals)", unit.text, re.I)[1]
            if stated.casefold() != name.casefold():
                reasons.append("named variable differs from the cited variable")
    classification = spec.get("classification")
    if classification == "worse_objective" and re.search(r"\b(?:improv\w*|better|same[- ]quality|unchanged objective)\b", text):
        reasons.append("counterfactual direction contradicts worse objective")
    if classification == "improved_objective" and re.search(r"\b(?:worse|worsen\w*|same[- ]quality|unchanged objective|infeasible)\b", text):
        reasons.append("counterfactual direction contradicts improved objective")
    if classification == "same_quality" and re.search(r"\b(?:worse|worsen\w*|infeasible)\b", text):
        reasons.append("counterfactual classification contradicts same quality")
    if classification == "invalid_target" and re.search(r"\b(?:valid target|target is valid|target is feasible)\b", text):
        reasons.append("invalid target described as valid")
    if classification == "infeasible" and re.search(r"\b(?:remains? feasible|is feasible|was feasible|feasible solution)\b", text):
        reasons.append("infeasible target described as feasible")
    if classification == "alternative_optimum" and re.search(r"\b(?:uniquely required|only possible|must equal)\b", text):
        if not re.search(r"\bnot\b[^.!?]{0,40}\buniquely required\b", text):
            reasons.append("alternative optimum described as uniquely necessary")
    if claim.claim_type == "constraint_status":
        binding = bool(spec.get("binding_lower") or spec.get("binding_upper"))
        if binding and re.search(r"\b(?:not binding|nonbinding|non-binding)\b", text):
            reasons.append("binding constraint described as nonbinding")
        if not binding and re.search(r"\b(?:is|was) binding\b", text):
            reasons.append("nonbinding constraint described as binding")
    termination = spec.get("termination")
    if termination and termination != "optimal" and re.search(r"\b(?:is optimal|was optimal|proven optimal|optimal solution was found)\b", text):
        reasons.append("solver termination does not support optimality")
    if termination == "optimal" and re.search(r"\b(?:is infeasible|was infeasible|not optimal)\b", text):
        reasons.append("solver status prose contradicts the recorded termination")
    return reasons
