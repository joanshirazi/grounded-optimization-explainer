from __future__ import annotations

import json
from typing import Any

from .planning import GLOSSARY
from .schemas import (
    ClaimAssessment,
    ClaimStatus,
    ExplanationPlan,
    ModelSnapshot,
    ReleasedExplanationBundle,
    ResolvedMetadata,
)


def render_released_explanations_legacy(bundle: ReleasedExplanationBundle) -> str:
    """Render only units that have already passed the deterministic release gate."""
    heading = ("LLM paraphrases passing registered checks (not unrestricted semantic verification)"
               if bundle.release_gate_version == "atomic-gate/3.0.0" and bundle.generated_by != "deterministic"
               else "Released grounded explanations")
    if not bundle.units:
        return (
            f"## {heading}\n\n"
            "No generated explanation unit passed the release gate. Consult the deterministic sections and "
            "recorded release decisions.\n"
        )
    lines = [f"## {heading}", ""]
    for unit in bundle.units:
        if bundle.generated_by not in {"deterministic", "deterministic-fallback"} and unit.unit_id.startswith("deterministic:"):
            continue
        claim_refs = ", ".join(f"`{claim_id}`" for claim_id in unit.claim_ids)
        evidence_refs = ", ".join(f"`{reference}`" for reference in unit.evidence_references)
        lines.append(f"- {unit.text} [claims: {claim_refs}; evidence: {evidence_refs}]")
    lines.extend(
        [
            "",
            f"Generation source: `{bundle.generated_by}`. Only release-gate-accepted units are shown.",
            "",
        ]
    )
    return "\n".join(lines)


def render_released_explanations(bundle):
    if bundle.release_gate_version not in {'atomic-gate/4.0.0', 'atomic-gate/4.1.0', 'atomic-gate/4.2.0'}:
        return render_released_explanations_legacy(bundle)
    if bundle.generated_by in {'deterministic', 'deterministic-fallback'}:
        return ("## Explanation source\n\n" + ("Verified fallback—not AI-generated." if bundle.generated_by == 'deterministic-fallback'
                else "Deterministic baseline—not AI-generated.") + " See the mathematical documentation below.\n")
    lines = ["## LLM paraphrases passing registered checks", "", "These are not unrestricted semantically verified prose.", ""]
    for unit in bundle.units:
        if not unit.unit_id.startswith('deterministic:'):
            lines += [unit.text + " [claims: " + ', '.join(unit.claim_ids) + "; evidence: " + ', '.join(unit.evidence_references) + "]", "",
                      "Limitations: " + ' '.join(unit.limitations), ""]
    return '\n'.join(lines)


SECTION_TITLES = {
    "provenance": "Input provenance and limitations",
    "model_overview": "Model overview",
    "solver_outcome": "Solver outcome",
    "solution": "Solution and objective",
    "constraints": "Constraint activity and binding",
    "analysis": "Why and why-not analysis",
    "validation": "Supplied validation checks",
    "infeasibility": "Infeasibility analysis",
    "external_results": "External-result comparison",
    "questions": "Answers to supplied questions",
}


def _number(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.10g}"


def _entity_label(entity_id: str, snapshot: ModelSnapshot, metadata: ResolvedMetadata) -> str:
    if entity_id.startswith("var:"):
        entity = snapshot.variable_by_id[entity_id]
        meta = metadata.variables.get(entity_id)
    else:
        entity = snapshot.constraint_by_id[entity_id]
        meta = metadata.constraints.get(entity_id)
    return (meta.label if meta and meta.label else None) or entity.original_name or entity_id


def _citation(claim: ClaimAssessment) -> str:
    return f"[claim `{claim.claim_id}`; evidence: {', '.join(claim.evidence_references)}]"


def _fact_text_legacy(
    claim: ClaimAssessment,
    snapshot: ModelSnapshot,
    metadata: ResolvedMetadata,
) -> str:
    spec = claim.specification
    claim_type = claim.claim_type
    question_prefix = ""
    if claim_type == "question_answer":
        question_prefix = f"**{spec['question']}** "
        claim_type = str(spec["answer_claim_type"])
    if claim_type == "input_provenance":
        text = (
            f"The admitted `{spec['format'].upper()}`-format model file is `{spec['path']}` "
            f"({spec['size_bytes']} bytes; SHA-256 `{spec['sha256']}`)."
        )
    elif claim_type == "model_structure":
        variable_word = "variable" if spec["variable_count"] == 1 else "variables"
        constraint_word = "constraint" if spec["constraint_count"] == 1 else "constraints"
        text = (
            f"The admitted {spec.get('model_class', 'LP')} has {spec['variable_count']} {variable_word} and "
            f"{spec['constraint_count']} {constraint_word} with a {spec['objective_sense']} objective."
        )
    elif claim_type == "solver_termination":
        text = (
            f"{spec['solver']} reported **{spec['termination']}** for this recorded {spec.get('model_class', 'LP')} "
            f"run; the recorded solution kind is **{spec.get('solution_kind', 'none')}**."
        )
        if spec.get("mip_gap") is not None and spec.get("model_class") == "MILP":
            text += f" The recorded relative MIP gap is {_number(spec['mip_gap'])}."
    elif claim_type == "variable_definition":
        entity_id = claim.entity_ids[0]
        label = _entity_label(entity_id, snapshot, metadata)
        bounds = f"[{_number(spec['lower']) if spec['lower'] is not None else '-infinity'}, {_number(spec['upper']) if spec['upper'] is not None else 'infinity'}]"
        domain = spec.get("domain", "continuous")
        article = "an" if domain == "integer" else "a"
        text = (
            f"{label} (`{entity_id}`) is {article} {domain} variable measured in {spec['unit']}, "
            f"with bounds {bounds}. "
            f"Supplied description: {spec['description']}"
        )
    elif claim_type == "constraint_definition":
        entity_id = claim.entity_ids[0]
        label = _entity_label(entity_id, snapshot, metadata)
        text = (
            f"{label} (`{entity_id}`) is measured in {spec['unit']}. "
            f"Supplied description: {spec['description']}"
        )
    elif claim_type == "objective_value":
        unit = f" {spec['unit']}" if spec.get("unit") else " (unit not supplied)"
        source = " for the supplied solution" if spec.get("baseline_source") == "supplied" else ""
        text = f"The independently recomputed objective value{source} is **{_number(spec['value'])}{unit}**."
    elif claim_type == "supplied_solution_audit":
        agreement = ("Its objective agrees numerically with the independent HiGHS optimum."
                     if spec["matches_independent_optimum"] else
                     "Agreement with the independent optimum was not established.")
        text = (f"The uploaded vector passed its audit and is the explanation baseline. "
                f"Supplied solver: {spec['solver']}. Reported termination: {spec['reported_termination']}. {agreement}")
    elif claim_type == "variable_value":
        entity_id = claim.entity_ids[0]
        label = _entity_label(entity_id, snapshot, metadata)
        unit = f" {spec['unit']}" if spec.get("unit") else " (unit not supplied)"
        qualifier = "feasible-incumbent " if spec.get("solution_kind") == "incumbent" else ""
        text = f"{label} (`{entity_id}`) has {qualifier}value **{_number(spec['value'])}{unit}**."
    elif claim_type == "constraint_activity":
        entity_id = claim.entity_ids[0]
        label = _entity_label(entity_id, snapshot, metadata)
        unit = f" {spec['unit']}" if spec.get("unit") else " (unit not supplied)"
        text = f"{label} (`{entity_id}`) has activity **{_number(spec['activity'])}{unit}**."
    elif claim_type == "constraint_slack":
        entity_id = claim.entity_ids[0]
        label = _entity_label(entity_id, snapshot, metadata)
        parts = []
        if spec.get("lower_slack") is not None:
            parts.append(f"lower slack {_number(spec['lower_slack'])}")
        if spec.get("upper_slack") is not None:
            parts.append(f"upper slack {_number(spec['upper_slack'])}")
        if spec.get("equality_residual") is not None:
            parts.append(f"equality residual {_number(spec['equality_residual'])}")
        text = f"{label} (`{entity_id}`) has {', '.join(parts) if parts else 'no finite-bound slack to report'}."
    elif claim_type == "constraint_status":
        entity_id = claim.entity_ids[0]
        label = _entity_label(entity_id, snapshot, metadata)
        if spec.get("binding_lower") and spec.get("binding_upper"):
            status = "binding at its equality/fixed range"
        elif spec.get("binding_lower"):
            status = "binding at its lower bound"
        elif spec.get("binding_upper"):
            status = "binding at its upper bound"
        else:
            status = "nonbinding at the audited solution"
        text = f"{label} (`{entity_id}`) is **{status}** within the recorded tolerance."
    elif claim_type == "relative_irreducible_conflict":
        labels = [_entity_label(entity_id, snapshot, metadata) for entity_id in spec["constraint_ids"]]
        text = (
            "With the original variable bounds fixed, the row-deletion audit established a relative irreducible "
            "conflict containing: "
            + ", ".join(labels)
            + ". This conflict is not claimed to be unique, minimum-cardinality or a business root cause."
        )
    elif claim_type == "external_result_agreement":
        text = (
            "The supplied solution is feasible and its recomputed objective agrees with the independently obtained "
            "HiGHS optimum; identical decision vectors are not required."
        )
    elif claim_type in {"why_value", "why_not_value"}:
        entity_id = str(spec["variable_id"])
        label = _entity_label(entity_id, snapshot, metadata)
        classification = spec["classification"]
        variable_unit = f" {spec['variable_unit']}" if spec.get("variable_unit") else ""
        objective_unit = f" {spec['objective_unit']}" if spec.get("objective_unit") else ""
        if classification == "value_necessary":
            text = (
                f"Within the recorded objective band, {label} (`{entity_id}`) remained at "
                f"{_number(spec['baseline_value'])}{variable_unit} when separately minimized and maximized; its reported value "
                "is necessary within that tested set."
            )
        elif classification == "alternative_optimum":
            text = (
                f"{label} (`{entity_id}`) is not uniquely fixed by optimality: its tested range within the recorded "
                f"objective band is {_number(spec['lower_optimal_value'])}{variable_unit} to "
                f"{_number(spec['upper_optimal_value'])}{variable_unit}."
            )
        elif classification == "same_quality":
            text = (
                f"Fixing {label} (`{entity_id}`) to {_number(spec['target_value'])}{variable_unit} produced an audited solution with "
                "no objective difference beyond the recorded tolerance."
            )
        elif classification == "worse_objective":
            text = (
                f"Fixing {label} (`{entity_id}`) to {_number(spec['target_value'])}{variable_unit} remained feasible but worsened "
                f"the objective by {_number(spec['objective_change'])}{objective_unit} in the objective sense."
            )
        elif classification == "improved_objective":
            text = (
                f"Fixing {label} (`{entity_id}`) to {_number(spec['target_value'])}{variable_unit} produced an "
                f"audited feasible solution that improves on the supplied solution by "
                f"{_number(-spec['objective_change'])}{objective_unit} in the objective sense."
            )
        elif classification == "infeasible":
            text = (
                f"Fixing {label} (`{entity_id}`) to {_number(spec['target_value'])}{variable_unit} made the supplied model "
                "solver-reported infeasible."
            )
        elif classification == "invalid_target":
            text = (
                f"The requested target {_number(spec['target_value'])}{variable_unit} for {label} (`{entity_id}`) violates its "
                "recorded bounds or variable domain."
            )
        else:
            raise ValueError(f"No verified counterfactual template exists for classification {classification}")
        if spec.get("conflict_rows"):
            text += " Conflicting rows with the target fixed: " + ", ".join(spec["conflict_rows"]) + "."
        if spec.get("decision_changes") and spec.get("counterfactual_objective") is not None:
            text += " Main changes: " + "; ".join(
                f"{item['name']} {_number(item['baseline'])} to {_number(item['counterfactual'])}"
                for item in sorted(spec["decision_changes"], key=lambda item: -abs(item["objective_contribution_change"]))[:3]
            ) + "."
    elif claim_type == "validation_result":
        text = (
            f"Validation assertion `{spec['assertion_id']}` was **{spec['assessment_status']}**: "
            f"{spec['explanation']}"
        )
    else:
        raise ValueError(f"No verified template exists for claim type {claim_type}")
    return f"{question_prefix}{text} {_citation(claim)}"


def render_report_legacy(
    run_id: str,
    snapshot: ModelSnapshot,
    metadata: ResolvedMetadata,
    claims: list[ClaimAssessment],
    plan: ExplanationPlan,
) -> str:
    title = metadata.model.title or snapshot.model_name or f"Grounded {snapshot.model_class} explanation"
    catalog = {item.claim_id: item for item in claims}
    lines = [f"# {title}", "", f"Recorded run: `{run_id}`", ""]
    used_glossary: list[str] = []
    for section in plan.sections:
        lines.extend([f"## {SECTION_TITLES[section.section_type.value]}", ""])
        for claim_id in section.claim_ids:
            claim = catalog[claim_id]
            lines.extend([_fact_text_legacy(claim, snapshot, metadata), ""])
        for glossary_id in section.glossary_entries:
            if glossary_id not in used_glossary:
                used_glossary.append(glossary_id)

    rejected = [item for item in claims if item.status != ClaimStatus.VERIFIED]
    if rejected:
        lines.extend(["## Unsupported, contradicted and unavailable claims", ""])
        for claim in rejected:
            checks = json.dumps(claim.actual_checks, sort_keys=True, ensure_ascii=False)
            lines.extend(
                [
                    f"- **`{claim.claim_id}` — {claim.status.value}.** {claim.explanation} "
                    f"Evidence: {', '.join(claim.evidence_references)}. Rule: "
                    f"`{claim.verification_rule_id}@{claim.verification_rule_version}`. Checks: `{checks}`",
                    "",
                ]
            )

    if used_glossary:
        lines.extend(["## Glossary", ""])
        for glossary_id in used_glossary:
            lines.append(
                f"- **{glossary_id.replace('_', ' ').title()}:** {GLOSSARY[glossary_id]} "
                f"[evidence: glossary.json#/{glossary_id}]"
            )
        lines.append("")

    lines.extend(
        [
            "## Evidence appendix",
            "",
            "| Claim | Status | Rule | Evidence |",
            "| --- | --- | --- | --- |",
        ]
    )
    for claim in claims:
        refs = "<br>".join(claim.evidence_references)
        lines.append(
            f"| `{claim.claim_id}` | {claim.status.value} | "
            f"`{claim.verification_rule_id}@{claim.verification_rule_version}` | {refs} |"
        )
    lines.extend(
        [
            "",
            "## Scope limitation",
            "",
            "All assessments are conditional on the supplied LP/MILP, data, solver execution and recorded tolerances. "
            "Mathematical feasibility or optimality does not establish that the model accurately represents reality. "
            "No recommendation or business acceptability judgment is made. "
            "[evidence: claim_assessments.json#]",
            "",
        ]
    )
    return "\n".join(lines)


def _linear_expression(coefficients, snapshot, constant=0.0):
    terms = [f"({_number(value)}) * `{snapshot.variable_by_id[key].original_name or key}`"
             for key, value in coefficients.items() if value != 0]
    if constant != 0 or not terms:
        terms.append(_number(constant))
    return " + ".join(terms)


def constraint_cards(claims):
    """Render the row's meaning and each separately assessed numerical fact."""
    rows = {}
    types = {"constraint_definition", "constraint_activity", "constraint_slack", "constraint_status"}
    for claim in claims:
        if claim["claim_type"] in types and claim["entity_ids"]:
            row = rows.setdefault(claim["entity_ids"][0], {})
            row[claim["claim_type"]] = claim
    for identifier, row in rows.items():
        names = [c["specification"].get("name") for c in row.values()]
        name = next((name for name in names if name), identifier)
        lines = []
        definition = row.get("constraint_definition")
        if definition and definition["status"] == "verified":
            spec = definition["specification"]
            lines.append("Supplied description: " + spec["description"] if spec.get("description")
                         else "This constraint limits a linear combination of model variables.")
            if spec["lower"] is not None:
                lines.append(f"Lower bound {_number(spec['lower'])}.")
            if spec["upper"] is not None:
                lines.append(f"Upper bound {_number(spec['upper'])}.")
        activity = row.get("constraint_activity")
        if activity and activity["status"] == "verified":
            spec = activity["specification"]
            unit = " " + spec["unit"] if spec.get("unit") else ""
            lines.append(f"Row activity at the audited solution is {_number(spec['activity'])}{unit}.")
        slack = row.get("constraint_slack")
        if slack and slack["status"] == "verified":
            for key, label in (("lower_slack", "Lower slack"), ("upper_slack", "Upper slack"),
                               ("equality_residual", "Equality residual")):
                if slack["specification"].get(key) is not None:
                    lines.append(f"{label} is {_number(slack['specification'][key])}.")
        binding = row.get("constraint_status")
        if binding and binding["status"] == "verified":
            spec = binding["specification"]
            sides = [side for side in ("lower", "upper") if spec[f"binding_{side}"]]
            lines.append(f"Binding at the {' and '.join(sides)} bound within tolerance." if sides
                         else "Nonbinding at the audited solution.")
        for claim in row.values():
            if claim["status"] != "verified" and claim["explanation"] not in lines:
                lines.append(claim["explanation"])
        yield {"name": name, "summary": " ".join(lines)}


def counterfactual_details(claim):
    """Render recorded decision changes beside either released wording or a template."""
    spec = claim["specification"]
    if claim["status"] != "verified":
        return []
    details = []
    if spec.get("conflict_rows"):
        details.append("With the target fixed, the recorded conflict includes " + ", ".join(spec["conflict_rows"]) + ".")
    if spec.get("decision_changes") and spec.get("counterfactual_objective") is not None:
        unit = f" {spec['objective_unit']}" if spec.get("objective_unit") else ""
        details.append(f"Audited objective changes from {_number(spec['baseline_objective'])} to "
                       f"{_number(spec['counterfactual_objective'])}{unit}.")
        for item in sorted(spec["decision_changes"], key=lambda item: -abs(item["objective_contribution_change"]))[:3]:
            details.append(f"{item['name']} changes from {_number(item['baseline'])} to {_number(item['counterfactual'])}. "
                           f"Its objective contribution changes by {_number(item['objective_contribution_change'])}{unit}.")
    return details


def _fact_text(claim, snapshot, metadata):
    spec = claim.specification
    kind = spec.get("answer_claim_type", claim.claim_type)
    if kind == "model_context":
        text = f"Supplied model context: {spec.get('title') or ''}. {spec.get('description') or ''}"
    elif kind == "objective_definition":
        text = f"The model seeks to {spec['sense']} {_linear_expression(spec['coefficients'], snapshot, spec['constant'])}."
        text += f" Objective unit: {spec.get('unit') or 'not supplied'}."
    elif kind == "variable_definition":
        entity = claim.entity_ids[0]
        text = (f"{_entity_label(entity, snapshot, metadata)} (`{entity}`) is a {spec['domain']} variable with bounds "
                f"[{_number(spec['lower']) if spec['lower'] is not None else '-infinity'}, "
                f"{_number(spec['upper']) if spec['upper'] is not None else 'infinity'}]. "
                f"Unit: {spec.get('unit') or 'not supplied'}.")
        if spec.get("description"):
            text += f" Supplied description: {spec['description']}"
    elif kind == "constraint_definition":
        entity = claim.entity_ids[0]
        expression = _linear_expression(spec['coefficients'], snapshot)
        text = (f"{_entity_label(entity, snapshot, metadata)} (`{entity}`): "
                f"{_number(spec['lower']) if spec['lower'] is not None else '-infinity'} <= "
                f"{expression} <= {_number(spec['upper']) if spec['upper'] is not None else 'infinity'}. "
                f"Activity unit: {spec.get('unit') or 'not supplied'}.")
        if spec.get('description'):
            text += f" Supplied description: {spec['description']}"
    else:
        return _fact_text_legacy(claim, snapshot, metadata)
    return f"{text} {_citation(claim)}"


def render_report(run_id, snapshot, metadata, claims, plan):
    """Readable current report, with a complete inspectable audit appendix."""
    title = metadata.model.title or snapshot.model_name or f"Grounded {snapshot.model_class} explanation"
    lines = [f"# {title}", "", f"Recorded run: `{run_id}`", "", "## Verified mathematical facts and attributed context", ""]
    supplied = next((claim for claim in claims if claim.claim_type == "supplied_solution_audit"), None)
    if supplied is not None and supplied.status != ClaimStatus.VERIFIED:
        lines += ["**Supplied solution unavailable for explanation.** " + supplied.explanation + " " + _citation(supplied), ""]
    catalogue = {c.claim_id: c for c in claims}
    for section in plan.sections:
        lines += [f"## {SECTION_TITLES[section.section_type.value]}", ""]
        for identifier in section.claim_ids:
            lines += [_fact_text(catalogue[identifier], snapshot, metadata), ""]
    lines += ["## Audited decision table", "", "| Variable | Value | Objective contribution | Evidence |",
              "| --- | ---: | ---: | --- |"]
    for c in claims:
        if c.claim_type == 'variable_value' and c.status == ClaimStatus.VERIFIED:
            s = c.specification
            lines.append(f"| `{s.get('name') or c.entity_ids[0]}` | {_number(s['value'])} {s.get('unit') or '(unit not supplied)'} | "
                         f"{_number(s['objective_contribution'])} {s.get('objective_unit') or '(unit not supplied)'} | `{c.claim_id}` |")
    lines += ["", "## Evidence and assessment details", ""]
    for c in claims:
        lines += [f"<details><summary>{c.claim_id} — {c.status.value}</summary>", "", c.explanation, "",
                  f"Rule: `{c.verification_rule_id}@{c.verification_rule_version}`. "
                  f"Absolute tolerance: `{c.absolute_tolerance}`; relative tolerance: `{c.relative_tolerance}`.", "",
                  "Evidence: " + ", ".join(c.evidence_references), "", "Actual checks (full recorded precision):", "```json",
                  json.dumps(c.actual_checks, indent=2, sort_keys=True, ensure_ascii=False), "```", "",
                  "Assumptions: " + (" ".join(c.assumptions) or "None recorded."), "",
                  "Limitations: " + " ".join(c.limitations), "", "</details>", ""]
    lines += ["## Glossary", ""] + [f"- **{key.replace('_', ' ')}:** {value} [evidence: glossary.json#/{key}]" for key, value in GLOSSARY.items()]
    lines += ["", "## Scope limitation", "", "All mathematical assessments are conditional on the supplied model, data, solver execution and tolerances. "
              "Supplied context is not independently validated against reality. Binding is not importance. "
              "LP shadow-price interpretations are not applied to MILP optima. Displayed numbers are rounded; JSON retains full precision. "
              "[evidence: claim_assessments.json#]", ""]
    return "\n".join(lines)
