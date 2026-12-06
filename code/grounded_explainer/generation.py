from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Protocol

from .reporting import _fact_text
from .drafts import DRAFT_INSTRUCTIONS, canonical_units, compile_document, compile_draft
from .semantics import numeric_fields, checks as semantic_checks
from .credentials import load_key
from .llm_runtime import GENERATION_MODEL, LLMConfig, ProviderFailure, StructuredClient, load_config, safe_error
from .schemas import (
    AtomicExplanationDocument,
    ExplanationDraftDocument,
    AtomicExplanationUnit,
    ClaimAssessment,
    ClaimStatus,
    ExplanationStance,
    ModelSnapshot,
    NumericMention,
    ProviderRecord,
    ReleaseDecision,
    ReleasedExplanationBundle,
    ResolvedMetadata,
)


PROMPT_VERSION = "evidence-draft/4.2.0"
RELEASE_GATE_VERSION = "atomic-gate/4.2.0"
_NUMBER = re.compile(r"(?<![\w:-])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w:])")


class AtomicExplanationProvider(Protocol):
    def generate(
        self,
        audience: str,
        claim_catalog: list[dict[str, Any]],
    ) -> tuple[AtomicExplanationDocument, dict[str, Any]]: ...


class OpenAIAtomicExplanationProvider:
    def __init__(self, model: str = GENERATION_MODEL, config: LLMConfig | None = None) -> None:
        self.config = config or load_config()
        self.model = model

    def generate(
        self,
        audience: str,
        claim_catalog: list[dict[str, Any]],
    ) -> tuple[AtomicExplanationDocument, dict[str, Any]]:
        parsed, record = StructuredClient(self.config).parse(
            operation="generate",
            model=self.model,
            instructions=DRAFT_INSTRUCTIONS,
            payload={"audience": audience, "claims": claim_catalog},
            output_type=ExplanationDraftDocument,
            effort=self.config.generation_reasoning,
            max_output_tokens=self.config.generation_max_output_tokens,
        )
        record.update({"schema_version": 1, "prompt_version": PROMPT_VERSION,
                       "generated_unit_ids": [item.unit_id for item in parsed.units]})
        return parsed, record


def _numbers(value: Any) -> list[float]:
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        number = float(value)
        return [number] if math.isfinite(number) else []
    if isinstance(value, dict):
        return [number for item in value.values() for number in _numbers(item)]
    if isinstance(value, list):
        return [number for item in value for number in _numbers(item)]
    return []


def _unit_for_deterministic_mention(claim: ClaimAssessment, position: int) -> str | None:
    specification = claim.specification
    claim_type = str(specification.get("answer_claim_type", claim.claim_type))
    if claim_type in {"why_value", "why_not_value"}:
        if specification.get("classification") == "worse_objective" and position > 0:
            return specification.get("objective_unit")
        return specification.get("variable_unit")
    return specification.get("unit")


def _supported_units(value: float, claim: ClaimAssessment) -> set[str | None]:
    specification = claim.specification
    output: set[str | None] = set()
    variable_fields = {
        "value",
        "baseline_value",
        "target_value",
        "lower_optimal_value",
        "upper_optimal_value",
        "lower",
        "upper",
    }
    objective_fields = {"baseline_objective", "counterfactual_objective", "objective_change"}
    for key, candidate in specification.items():
        if isinstance(candidate, bool) or not isinstance(candidate, (int, float)):
            continue
        tolerance = claim.absolute_tolerance + claim.relative_tolerance * max(1.0, abs(value))
        if abs(float(candidate) - value) > tolerance:
            continue
        if key in objective_fields:
            output.add(specification.get("objective_unit"))
        elif key in variable_fields and ("variable_unit" in specification or "unit" in specification):
            output.add(specification.get("variable_unit", specification.get("unit")))
        else:
            output.add(specification.get("unit"))
    return output or {None}


def _claim_units(claims: list[ClaimAssessment], snapshot: ModelSnapshot, metadata: ResolvedMetadata) -> list[AtomicExplanationUnit]:
    units: list[AtomicExplanationUnit] = []
    for index, claim in enumerate(claims):
        if claim.status != ClaimStatus.VERIFIED or claim.claim_type == "question_answer":
            continue
        try:
            text = _fact_text(claim, snapshot, metadata)
        except ValueError:
            text = claim.explanation
        if " [claim `" in text:
            text = text.rsplit(" [claim `", 1)[0]
        # Human labels may contain digit tokens (e.g. 'produce 0') that are identifiers,
        # not mathematical values. Use an original name that the number lexer recognizes
        # as an identifier, otherwise the stable ID. Do not weaken the LLM numeric gate.
        for entity_id in claim.entity_ids:
            entities = snapshot.variable_by_id if entity_id.startswith("var:") else snapshot.constraint_by_id
            metadata_entities = metadata.variables if entity_id.startswith("var:") else metadata.constraints
            entity = entities.get(entity_id)
            meta = metadata_entities.get(entity_id)
            if entity and meta and meta.label:
                replacement = entity.original_name or entity_id
                if _NUMBER.search(replacement): replacement = entity_id
                text = text.replace(meta.label, replacement)
        candidates = _numbers(claim.specification) + _numbers(claim.actual_checks)
        numeric_mentions: list[NumericMention] = []
        claim_type = claim.specification.get("answer_claim_type", claim.claim_type)
        role_sequence = {"objective_value": ["value"], "variable_value": ["value"],
                         "constraint_activity": ["activity"], "model_structure": ["variable_count", "constraint_count"]}.get(claim_type, [])
        if claim_type == "why_value":
            role_sequence = ["baseline_value"] if claim.specification.get("classification") == "value_necessary" else ["lower_optimal_value", "upper_optimal_value"]
        elif claim_type == "why_not_value":
            role_sequence = ["target_value", "objective_change"]
        for position, match in enumerate(_NUMBER.finditer(text)):
            token = match.group(0)
            parsed = float(token)
            matching = next(
                (value for value in candidates if abs(value - parsed) <= 1e-9 * max(1.0, abs(value), abs(parsed))),
                None,
            )
            if matching is not None:
                fields = numeric_fields(claim)
                designated = next((f for f in fields if position < len(role_sequence) and f["semantic_role"] == role_sequence[position]
                                   and abs(f["value"] - matching) < 1e-8 * max(1, abs(matching))), None)
                designated = designated or next((f for f in fields if abs(f["value"] - matching) < 1e-8 * max(1, abs(matching))), None)
                numeric_mentions.append(
                    NumericMention(
                        text=token,
                        value=matching,
                        unit=designated["unit"] if designated else None,
                        claim_id=claim.claim_id,
                        source_field=designated["source_field"] if designated else None,
                        semantic_role=designated["semantic_role"] if designated else None,
                    )
                )
        units.append(
            AtomicExplanationUnit(
                unit_id=f"deterministic:{index:04d}",
                text=text,
                stance=ExplanationStance.FACT,
                claim_ids=[claim.claim_id],
                evidence_references=list(claim.evidence_references),
                entity_ids=list(claim.entity_ids),
                numeric_mentions=numeric_mentions,
                assumptions=list(claim.assumptions),
                limitations=list(claim.limitations),
            )
        )
    return units


def _number_supported(value: float, claim: ClaimAssessment) -> bool:
    values = _numbers(claim.specification) + _numbers(claim.actual_checks)
    tolerance = claim.absolute_tolerance + claim.relative_tolerance * max(1.0, abs(value))
    return any(abs(value - candidate) <= tolerance for candidate in values)


def validate_atomic_units_legacy(
    document: AtomicExplanationDocument,
    claims: list[ClaimAssessment],
    run_id: str,
) -> tuple[list[AtomicExplanationUnit], list[ReleaseDecision]]:
    catalog = {item.claim_id: item for item in claims}
    accepted: list[AtomicExplanationUnit] = []
    decisions: list[ReleaseDecision] = []
    seen: set[str] = set()
    for unit in document.units:
        reasons: list[str] = []
        if unit.unit_id in seen:
            reasons.append("duplicate unit ID")
        seen.add(unit.unit_id)
        if not unit.claim_ids:
            reasons.append("no claim IDs")
        if len(unit.claim_ids) != 1:
            reasons.append("an atomic unit must cite exactly one claim ID")
        selected: list[ClaimAssessment] = []
        for claim_id in unit.claim_ids:
            claim = catalog.get(claim_id)
            if claim is None:
                reasons.append(f"unknown claim ID {claim_id}")
                continue
            if claim.run_id != run_id:
                reasons.append(f"cross-run claim ID {claim_id}")
                continue
            selected.append(claim)
        if len(unit.claim_ids) != len(set(unit.claim_ids)):
            reasons.append("duplicate claim IDs")
        if unit.stance == ExplanationStance.FACT and any(item.status != ClaimStatus.VERIFIED for item in selected):
            reasons.append("fact unit cites a non-verified claim")
        allowed_evidence = {reference for item in selected for reference in item.evidence_references}
        if not unit.evidence_references or not set(unit.evidence_references).issubset(allowed_evidence):
            reasons.append("evidence references are missing or not allowlisted")
        if unit.stance == ExplanationStance.FACT and set(unit.evidence_references) != allowed_evidence:
            reasons.append("fact unit omits required evidence references")
        allowed_entities = {entity for item in selected for entity in item.entity_ids}
        if not set(unit.entity_ids).issubset(allowed_entities):
            reasons.append("entity IDs are not allowlisted")
        if unit.stance == ExplanationStance.FACT and set(unit.entity_ids) != allowed_entities:
            reasons.append("fact unit omits required entity IDs")
        allowed_assumptions = {value for item in selected for value in item.assumptions}
        allowed_limitations = {value for item in selected for value in item.limitations}
        if not set(unit.assumptions).issubset(allowed_assumptions):
            reasons.append("unit introduces an unrecorded assumption")
        if not set(unit.limitations).issubset(allowed_limitations):
            reasons.append("unit introduces an unrecorded limitation")
        if unit.stance == ExplanationStance.FACT and set(unit.assumptions) != allowed_assumptions:
            reasons.append("fact unit omits required assumptions")
        if unit.stance == ExplanationStance.FACT and set(unit.limitations) != allowed_limitations:
            reasons.append("fact unit omits required limitations")
        lowered_text = unit.text.casefold()
        unsupported_inferences = {
            "most important": "importance is not established by the admitted claim types",
            "business priority": "business priority is outside the admitted mathematical evidence",
            "root cause": "a business root cause is not established",
            "caused by": "causality is not established by model counterfactuals",
            "we recommend": "recommendations are outside the current claim catalogue",
            "you should": "recommendations are outside the current claim catalogue",
        }
        if unit.stance == ExplanationStance.FACT:
            for phrase, reason in unsupported_inferences.items():
                if phrase in lowered_text:
                    if phrase == "root cause" and re.search(r"\bnot\b[^.!?]{0,100}\broot cause\b", lowered_text):
                        continue
                    reasons.append(reason)
        declared_tokens: list[str] = []
        for mention in unit.numeric_mentions:
            if mention.text not in unit.text:
                reasons.append(f"numeric token {mention.text!r} is absent from text")
            try:
                matches = list(_NUMBER.finditer(mention.text))
                if len(matches) != 1:
                    raise ValueError("A numeric mention must contain exactly one literal number.")
                match = matches[0]
                residue = (mention.text[:match.start()] + mention.text[match.end():]).strip()
                if residue and residue != mention.unit:
                    raise ValueError("Numeric mention suffix does not match its declared unit.")
                # Admit '10.0 EUR/week' only when its literal and declared unit are both independently checked.
                declared_tokens.append(match.group(0))
                visible_value = float(match.group(0))
                if not math.isfinite(visible_value) or not math.isfinite(mention.value):
                    reasons.append("numeric mention is nonfinite")
                elif abs(visible_value - mention.value) > 1e-9 * max(1.0, abs(visible_value), abs(mention.value)):
                    reasons.append("displayed numeric token differs from its declared value")
            except ValueError:
                reasons.append("numeric mention text is not a numeric token")
            claim = catalog.get(mention.claim_id)
            if mention.claim_id not in unit.claim_ids or claim is None:
                reasons.append(f"numeric mention cites unavailable claim {mention.claim_id}")
            elif not _number_supported(mention.value, claim):
                reasons.append(f"numeric value {mention.value} is unsupported")
            else:
                supported_units = _supported_units(mention.value, claim)
                if mention.unit not in supported_units:
                    reasons.append(f"numeric unit {mention.unit!r} is unsupported for value {mention.value}")
        visible_numbers = Counter(match.group(0) for match in _NUMBER.finditer(unit.text))
        declared_numbers = Counter(declared_tokens)
        if any(count > declared_numbers[token] for token, count in visible_numbers.items()):
            reasons.append("text contains an undeclared numeric token")
        accepted_flag = not reasons
        decisions.append(ReleaseDecision(unit_id=unit.unit_id, accepted=accepted_flag, reasons=reasons))
        if accepted_flag:
            accepted.append(unit)
    return accepted, decisions


def validate_atomic_units(document, claims, run_id, *, gate_version=RELEASE_GATE_VERSION):
    if gate_version in {"atomic-gate/4.0.0", "atomic-gate/4.1.0", "atomic-gate/4.2.0"}:
        catalog = {c.claim_id: c for c in claims}
        valid, decisions, seen = [], [], set()
        for unit in document.units:
            reasons = []
            if unit.unit_id in seen:
                reasons.append("duplicate unit ID")
            seen.add(unit.unit_id)
            claim = catalog.get(unit.claim_ids[0]) if len(unit.claim_ids) == 1 else None
            if unit.draft is not None:
                try:
                    if claim is None or compile_draft(unit.draft, claim, run_id, revision=gate_version.split('/')[1]) != unit:
                        raise ValueError("Compiled explanation differs from its evidence-bound draft")
                    # Draft compilation accounts for every inserted value and source string.
                    masked = unit.model_copy(update={"text": _NUMBER.sub("N", unit.text), "numeric_mentions": []})
                    _, checks = validate_atomic_units_legacy(AtomicExplanationDocument(audience=document.audience, units=[masked]), claims, run_id)
                    reasons += checks[0].reasons
                    reasons += semantic_checks(unit, claim)
                except ValueError as exc:
                    reasons.append(str(exc))
            else:
                # Backward-compatible injected providers are subject to the full v3 contract.
                _, checks = validate_atomic_units(AtomicExplanationDocument(audience=document.audience, units=[unit]), claims, run_id,
                                                  gate_version="atomic-gate/3.0.0")
                reasons += checks[0].reasons
            decision = ReleaseDecision(unit_id=unit.unit_id, accepted=not reasons, reasons=sorted(set(reasons)))
            decisions.append(decision)
            if decision.accepted:
                valid.append(unit)
        return valid, decisions
    accepted, decisions = validate_atomic_units_legacy(document, claims, run_id)
    if gate_version != "atomic-gate/3.0.0":
        if gate_version not in {"atomic-gate/2.2.0", "atomic-gate/2.1.0", "atomic-gate/2.0.0"}:
            raise ValueError("Unrecognized historical release gate")
        return accepted, decisions
    catalog = {c.claim_id: c for c in claims}
    valid = []
    for unit, decision in zip(document.units, decisions):
        reasons = list(decision.reasons)
        if decision.accepted:
            reasons.extend(semantic_checks(unit, catalog[unit.claim_ids[0]]))
        decision.reasons = sorted(set(reasons))
        decision.accepted = not decision.reasons
        if decision.accepted:
            valid.append(unit)
    return valid, decisions


def release_document(document, claims, run_id):
    """Compile provider drafts then assess; malformed units do not erase accepted units."""
    failures = []
    if isinstance(document, ExplanationDraftDocument):
        document, failures = compile_document(document, claims, run_id)
    accepted, decisions = validate_atomic_units(document, claims, run_id)
    return document, accepted, decisions + [ReleaseDecision.model_validate(f) for f in failures]


def bounded_generation(call, claims, run_id):
    """At most two calls. Provider errors never trigger a retry. Keep valid first-attempt units."""
    attempts, accepted, covered, feedback = [], [], set(), None
    for attempt in range(2):
        try:
            raw, provider_record = call(feedback)
            document, released, decisions = release_document(raw, claims, run_id)
            attempts.append({"attempt": attempt + 1, "provider": provider_record,
                             "raw_document": raw.model_dump(mode='json'),
                             "generated_document": document.model_dump(mode='json'),
                             "release_decisions": [d.model_dump(mode='json') for d in decisions]})
            for unit in released:
                if not set(unit.claim_ids) & covered:
                    # Distinguish repair identifiers without overwriting an accepted unit.
                    if attempt:
                        unit = unit.model_copy(deep=True)
                        unit.unit_id = 'repair:' + unit.unit_id
                        if unit.draft:
                            unit.draft.unit_id = unit.unit_id
                    accepted.append(unit)
                    covered.update(unit.claim_ids)
            rejected = [d.model_dump(mode='json') for d in decisions if not d.accepted]
            if not rejected and released:
                break
            feedback = {"instruction": "Repair rejected units only. Use the same allowlisted catalogue and typed references. No new analysis.",
                        "rejections": rejected, "already_accepted_claim_ids": sorted(covered)}
        except Exception as exc:
            details = dict(exc.record) if isinstance(exc, ProviderFailure) else {"failure_reason": safe_error(exc)}
            attempts.append({"attempt": attempt + 1, "provider": details,
                             "error": details.get('failure_category', details.get('failure_reason', safe_error(exc)))})
            if attempt == 0 and details.get('failure_category') == 'schema_invalid' and details.get('response_status') == 'completed':
                feedback = {'instruction': 'Repair the invalid schema using the same typed draft catalogue; no new facts.', 'category': 'schema_invalid'}
                continue
            break
    diagnostics = [reason for a in attempts for d in a.get('release_decisions', []) for reason in d['reasons']]
    diagnostics += [a['error'] for a in attempts if 'error' in a]
    record = {"release_gate_version": RELEASE_GATE_VERSION, "attempts": attempts,
              "repair_attempts": max(0, len(attempts) - 1), "diagnostics": diagnostics,
              "response_status": "completed" if accepted else "unavailable",
              "accepted_unit_ids": [u.unit_id for u in accepted]}
    if attempts:
        record['generated_document'] = attempts[0].get('generated_document')
        record['returned_model'] = attempts[-1].get('provider', {}).get('returned_model')
        record['release_decisions'] = [d for a in attempts for d in a.get('release_decisions', [])]
    return accepted, record


def create_atomic_explanations(
    claims: list[ClaimAssessment],
    snapshot: ModelSnapshot,
    metadata: ResolvedMetadata,
    run_id: str,
    mode: str,
    model: str = GENERATION_MODEL,
    provider: AtomicExplanationProvider | None = None,
    config: LLMConfig | None = None,
) -> tuple[ReleasedExplanationBundle, ProviderRecord, dict[str, Any] | None]:
    deterministic = AtomicExplanationDocument(
        audience="practitioner",
        units=canonical_units(claims, run_id, include_abstentions=True),
    )
    if mode == "deterministic":
        accepted, decisions = validate_atomic_units(deterministic, claims, run_id)
        return (
            ReleasedExplanationBundle(
                run_id=run_id,
                release_gate_version=RELEASE_GATE_VERSION,
                generated_by="deterministic",
                units=accepted,
                decisions=decisions,
            ),
            ProviderRecord(requested_provider="none", used_provider="deterministic"),
            None,
        )

    record: dict[str, Any] = {
        "schema_version": 1,
        "provider": "openai",
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "schema_name": "ExplanationDraftDocument",
    }
    try:
        credential_missing = provider is None and not load_key()
    except (RuntimeError, OSError):
        credential_missing = True
    if credential_missing:
        reason = "OpenAI API credential is unavailable"
        accepted, decisions = validate_atomic_units(deterministic, claims, run_id)
        record.update({"response_status": "unavailable", "fallback_reason": reason, "generated_unit_ids": []})
        return (
            ReleasedExplanationBundle(
                run_id=run_id,
                release_gate_version=RELEASE_GATE_VERSION,
                generated_by="deterministic-fallback",
                units=accepted,
                decisions=decisions,
            ),
            ProviderRecord(
                requested_provider="openai",
                requested_model=model,
                used_provider="deterministic",
                fallback_reason=reason,
            ),
            record,
        )

    # Bound the prose workload for the small-credit pilot while retaining the complete deterministic audit.
    priority = {name: index for index, name in enumerate([
        "model_context", "model_structure", "objective_definition", "why_value", "why_not_value", "relative_irreducible_conflict", "solver_termination",
        "objective_value", "variable_value", "constraint_status", "model_structure",
        "variable_definition", "constraint_definition", "constraint_activity", "constraint_slack",
    ])}
    eligible = [item for item in claims if item.claim_type != "question_answer"]
    selected_claims = sorted(
        (item for item in eligible if item.status == ClaimStatus.VERIFIED),
        key=lambda item: (priority.get(item.claim_type, 99), item.claim_id),
    )[:10]
    selected_claims += [item for item in eligible if item.status != ClaimStatus.VERIFIED][:2]
    catalog = [
        {
            "claim_id": item.claim_id,
            "claim_type": item.claim_type,
            "status": item.status.value,
            "entity_ids": item.entity_ids,
            "specification": item.specification,
            "numeric_fields": numeric_fields(item),
            "explanation": item.explanation,
            "evidence_references": item.evidence_references,
            "assumptions": item.assumptions,
            "limitations": item.limitations,
        }
        for item in selected_claims
    ]
    selected_provider = provider or OpenAIAtomicExplanationProvider(model, config)
    try:
        def call(feedback):
            request_catalog = [dict(item, repair_feedback=feedback) for item in catalog] if feedback else catalog
            return selected_provider.generate("practitioner", request_catalog)
        accepted, record = bounded_generation(call, selected_claims, run_id)
        record["allowed_claim_ids"] = [item.claim_id for item in selected_claims]
        decisions = [ReleaseDecision.model_validate(d) for a in record['attempts'] for d in a.get('release_decisions', [])]
        if not accepted:
            raise ValueError("The release gate rejected every generated explanation unit")
        record["accepted_unit_ids"] = [item.unit_id for item in accepted]
        record["rejected_unit_ids"] = [d.unit_id for d in decisions if not d.accepted]
        covered = {claim_id for item in accepted for claim_id in item.claim_ids}
        canonical = [item for item in deterministic.units if not set(item.claim_ids) & covered]
        canonical, _ = validate_atomic_units(AtomicExplanationDocument(audience="practitioner", units=canonical), claims, run_id)
        record["canonical_template_fill_claim_ids"] = [claim_id for item in canonical for claim_id in item.claim_ids]
        accepted += canonical
        return (
            ReleasedExplanationBundle(
                run_id=run_id,
                release_gate_version=RELEASE_GATE_VERSION,
                generated_by=model,
                units=accepted,
                decisions=decisions,
            ),
            ProviderRecord(
                requested_provider="openai",
                requested_model=model,
                used_provider="openai",
            ),
            record,
        )
    except Exception as exc:
        if isinstance(exc, ProviderFailure):
            record.update(exc.record)
        reason = "; ".join(record.get("diagnostics", [])) or safe_error(exc)
        accepted, decisions = validate_atomic_units(deterministic, claims, run_id)
        record.update({"response_status": "unavailable", "fallback_reason": reason, "generated_unit_ids": []})
        return (
            ReleasedExplanationBundle(
                run_id=run_id,
                release_gate_version=RELEASE_GATE_VERSION,
                generated_by="deterministic-fallback",
                units=accepted,
                decisions=decisions,
            ),
            ProviderRecord(
                requested_provider="openai",
                requested_model=model,
                used_provider="deterministic",
                fallback_reason=reason,
            ),
            record,
        )
