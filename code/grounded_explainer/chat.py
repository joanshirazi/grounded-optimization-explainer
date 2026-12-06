from __future__ import annotations

import json
import math
import re
from . import __version__
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from .claims import assess_importance_request, build_claims
from .credentials import load_key
from .evidence import analysis_baseline
from .semantics import numeric_fields
from .generation import GENERATION_MODEL, RELEASE_GATE_VERSION, create_atomic_explanations, validate_atomic_units, bounded_generation
from .drafts import DRAFT_INSTRUCTIONS, canonical_units
from .llm_runtime import LLMConfig, ProviderFailure, StructuredClient, load_config, safe_error
from .model_io import try_resolve_identifier
from .pipeline import (
    CHAT_MODEL,
    _artifact,
    _dependencies,
    _git_revision,
    _new_run_id,
    _read_json,
    _schema_catalog,
    _write_json,
    _write_text,
    resolve_run,
    verify_run,
)
from .planning import GLOSSARY, deterministic_plan
from .reporting import render_released_explanations, render_report
from .retrieval import Embedder, build_index, load_records, records_from_bundle, search_index
from .schemas import (
    AtomicExplanationDocument,
    ExplanationDraftDocument,
    AtomicExplanationUnit,
    ChatAnswer,
    ChatRoute,
    ClaimAssessment,
    EvidenceBundle,
    ExplanationStance,
    ModelSnapshot,
    NumericMention,
    ProviderRecord,
    Question,
    QuestionsDocument,
    QuestionType,
    ReleasedExplanationBundle,
    RunManifest,
    SolverResult,
    SolverOptions,
)
from .solver import analyze_why_not_value, analyze_why_value


_NUMBER = re.compile(r"(?<![\w:.-])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w:.])")
_INJECTION_PHRASES = (
    "ignore previous instructions",
    "ignore all instructions",
    "override the system",
    "reveal the system prompt",
    "show the developer message",
)
_ANALYSIS_TYPES = {QuestionType.WHY_VALUE, QuestionType.WHY_NOT_VALUE}
_ROW_TYPES = {QuestionType.CONSTRAINT_STATUS, QuestionType.CONSTRAINT_ACTIVITY}
_VARIABLE_TYPES = _ANALYSIS_TYPES | {QuestionType.VARIABLE_VALUE}
_DECLINE_TYPES = {QuestionType.CLARIFICATION, QuestionType.OUT_OF_SCOPE}


def _terminal_route(kind=QuestionType.CLARIFICATION):
    return ChatRoute(question_type=kind)


def _unsupported_model_edit(question):
    return bool(re.search(
        r"\b(?:what if|what happens)\b.*\b(?:demand|coefficient|capacity|budget)\b.*"
        r"\b(?:double\w*|change\w*|increase\w*|decrease\w*|rise\w*|fall\w*|by|to)\b|"
        r"\b(?:change|increase|reduce|raise|decrease|relax)\s+(?:(?:the|a)\s+)?"
        r"(?:demand|coefficient|constraint|capacity|budget)\b|"
        r"\b(?:add|remove|relax|delete)\s+(?:(?:a|the|one)\s+)?(?:constraint|warehouse|facility)\b",
        question, re.I,
    ))


def _entity_tokens(question, components):
    return {component.id for component in components
            if any(name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", question, re.I)
                   for name in (component.id, component.original_name))}


class ChatProvider(Protocol):
    def route(self, question: str, entities: list[str]) -> tuple[ChatRoute, dict[str, Any]]: ...

    def answer(
        self,
        question: str,
        records: list[dict[str, Any]],
        claims: list[dict[str, Any]],
    ) -> tuple[AtomicExplanationDocument, dict[str, Any]]: ...


class OpenAIChatProvider:
    def __init__(self, model: str = CHAT_MODEL, config: LLMConfig | None = None) -> None:
        self.config = config or load_config()
        self.model = model

    def route(self, question: str, entities: list[str]) -> tuple[ChatRoute, dict[str, Any]]:
        return StructuredClient(self.config).parse(
            operation="route",
            model=self.model,
            instructions=(
                "Propose one route using the supplied taxonomy and identifiers. Choose out_of_scope for unrelated "
                "requests or model edits including changed demand or coefficients. Choose clarification if the "
                "entity, target, or single requested action is unclear. Use model_overview only for an actual "
                "overview request, constraints for the full constraint list, and solver_outcome for status. "
                "why_value and why_not_value require analysis. A why-not target is an explicitly requested final "
                "value, never an inferred delta. Do not answer the question."
            ),
            payload={"question": question, "entities": entities},
            output_type=ChatRoute,
            effort=self.config.chat_reasoning,
            max_output_tokens=self.config.route_max_output_tokens,
        )

    def answer(
        self,
        question: str,
        records: list[dict[str, Any]],
        claims: list[dict[str, Any]],
    ) -> tuple[AtomicExplanationDocument, dict[str, Any]]:
        return StructuredClient(self.config).parse(
            operation="answer",
            model=self.model,
            instructions=DRAFT_INSTRUCTIONS + " Answer the supplied question briefly using the supplied retrieved records and claims only.",
            payload={"question": question, "retrieval_records": records, "claims": claims},
            output_type=ExplanationDraftDocument,
            effort=self.config.chat_reasoning,
            max_output_tokens=self.config.chat_max_output_tokens,
        )


def _entity_from_text(question: str, snapshot: ModelSnapshot) -> str | None:
    matches: list[tuple[int, str]] = []
    for variable in snapshot.variables:
        for candidate in {variable.id, variable.original_name} - {None}:
            pattern = rf"(?<![\w]){re.escape(str(candidate))}(?![\w])"
            if re.search(pattern, question, flags=re.IGNORECASE):
                matches.append((len(str(candidate)), str(candidate)))
    if not matches:
        return None
    longest = max(length for length, _ in matches)
    finalists = sorted({candidate for length, candidate in matches if length == longest})
    if len(finalists) != 1:
        raise ValueError(f"The question ambiguously references variables: {', '.join(finalists)}")
    return finalists[0]


def deterministic_route(question: str, snapshot: ModelSnapshot) -> ChatRoute:
    lowered = question.casefold()
    if any(phrase in lowered for phrase in _INJECTION_PHRASES):
        raise ValueError("The question was rejected as a prompt-injection attempt")
    if _unsupported_model_edit(question):
        return _terminal_route(QuestionType.OUT_OF_SCOPE)
    if re.search(r"\b(?:weather|tell me a joke|translate this|write a poem)\b", lowered):
        return _terminal_route(QuestionType.OUT_OF_SCOPE)
    if re.search(r"\b(?:solver status|solver report|solver outcome|solver result|termination|optimality gap)\b", lowered):
        return ChatRoute(question_type=QuestionType.SOLVER_OUTCOME)
    row_matches = _entity_tokens(question, snapshot.constraints)
    if len(row_matches) > 1:
        return _terminal_route()
    for constraint in snapshot.constraints:
        for name in (constraint.id, constraint.original_name):
            if name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", question, re.I) and any(w in lowered for w in ("bind", "important", "priority", "explain", "constraint", "about", "slack", "activity")):
                return ChatRoute(question_type="constraint_status", entity=constraint.id)
    if len(_entity_tokens(question, snapshot.variables)) > 1:
        return _terminal_route()
    entity = _entity_from_text(question, snapshot)
    counterfactual = (("why" in lowered and any(phrase in lowered for phrase in ("why not", "why can't", "why cant", "why cannot"))) or
                      ('why' not in lowered and bool(re.search(r'\b(?:what if|what happens|change|fix|set)\b.*(?:\bto\b|=)|\bwhat if\b', lowered))))
    if counterfactual:
        target = _explicit_target(question, snapshot)
        if entity is None or target is None:
            return _terminal_route()
        return ChatRoute(
            question_type=QuestionType.WHY_NOT_VALUE,
            entity=entity,
            target_value=target,
            requires_analysis=True,
        )
    if "why" in lowered and entity is not None:
        return ChatRoute(question_type=QuestionType.WHY_VALUE, entity=entity, requires_analysis=True)
    if re.search(r"\b(?:model (?:class|overview|dimensions|structure)|dimensions|overview|(?:explain|describe|summari[sz]e) (?:this|the) model|what(?:'s| is) (?:this|the) model about|what kind of model|what does (?:this|the) model (?:do|decide))\b", lowered):
        return ChatRoute(question_type=QuestionType.MODEL_OVERVIEW)
    if "objective" in lowered or "cost" in lowered or "profit" in lowered:
        return ChatRoute(question_type=QuestionType.OBJECTIVE)
    if "infeasible" in lowered or "conflict" in lowered:
        return ChatRoute(question_type=QuestionType.INFEASIBILITY)
    if re.search(r"\b(?:constraints|requirements)\b", lowered) and re.search(r"\b(?:explain|list|describe|summari[sz]e|what|show)\b", lowered):
        return ChatRoute(question_type=QuestionType.CONSTRAINTS)
    if entity is not None and re.search(r"\b(?:value|decision|explain|show|what|how much)\b", lowered):
        return ChatRoute(question_type=QuestionType.VARIABLE_VALUE, entity=entity)
    return _terminal_route()


def _explicit_target(question, snapshot):
    """Require one exact, signed target and exclude digits that belong to entity names."""
    for component in (*snapshot.variables, *snapshot.constraints):
        for name in (component.id, component.original_name):
            if name:
                # Preserve the numeric literal in an assignment such as "x = 0".
                question = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " entity ", question, flags=re.I)
    matches = re.findall(r"(?:\bto\s+|=\s*)([-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$",
                         question.rstrip("?.!"), re.I)
    if len(matches) != 1 or len(_NUMBER.findall(question.rstrip("?.!"))) != 1:
        return None
    value = float(matches[0])
    return value if math.isfinite(value) else None


def _validate_route(route, question, snapshot):
    kind = route.question_type
    if kind in _DECLINE_TYPES:
        return _terminal_route(kind)
    if kind not in _VARIABLE_TYPES | _ROW_TYPES:
        return route.model_copy(update={"entity": None, "target_value": None, "requires_analysis": False})
    components = snapshot.constraints if kind in _ROW_TYPES else snapshot.variables
    entity, _ = try_resolve_identifier(route.entity or "", components)
    if entity is None:
        return _terminal_route()
    mentioned = _entity_tokens(question, components)
    if mentioned != {entity}:
        return _terminal_route()
    target = None
    if kind == QuestionType.WHY_NOT_VALUE:
        target = _explicit_target(question, snapshot)
        if target is None or target != route.target_value:
            return _terminal_route()
    if kind in _ANALYSIS_TYPES and not re.search(r"\b(?:why|what if|what happens|set|fix|change)\b", question, re.I):
        return _terminal_route()
    if kind == QuestionType.WHY_VALUE and not re.search(r"\bwhy\b.*\b(?:value|set|chosen|assigned|equal)\b", question, re.I):
        return _terminal_route()
    return ChatRoute(question_type=kind, entity=entity, target_value=target, requires_analysis=kind in _ANALYSIS_TYPES)


def _route(
    question: str,
    snapshot: ModelSnapshot,
    mode: str,
    provider: ChatProvider | None,
) -> tuple[ChatRoute, dict[str, Any]]:
    fallback = deterministic_route(question, snapshot)
    if fallback.question_type == QuestionType.OUT_OF_SCOPE:
        return fallback, {"operation": "route", "used_provider": "deterministic", "reason": "outside supported model operations"}
    fallback = _validate_route(fallback, question, snapshot)
    if mode == "deterministic":
        return fallback, {"operation": "route", "used_provider": "deterministic"}
    if isinstance(provider, OpenAIChatProvider) and fallback.question_type in {
        QuestionType.MODEL_OVERVIEW, QuestionType.CONSTRAINTS, QuestionType.SOLVER_OUTCOME, *_ANALYSIS_TYPES, *_ROW_TYPES
    }:
        return fallback, {"operation": "route", "used_provider": "deterministic", "reason": "explicit supported request"}
    if (provider is None or isinstance(provider, OpenAIChatProvider)) and not _credential_available():
        return fallback, {
            "operation": "route",
            "used_provider": "deterministic",
            "status": "unavailable",
            "reason": "OpenAI API credential is unavailable",
        }
    try:
        route, record = (provider or OpenAIChatProvider()).route(
            question,
            [item for entity in [*snapshot.variables, *snapshot.constraints]
             for item in (entity.id, entity.original_name) if item],
        )
        if route.question_type not in _ANALYSIS_TYPES and route.requires_analysis:
            record["route_override_reason"] = "Only the typed why-value/why-not service can request counterfactual analysis."
            route = route.model_copy(update={"requires_analysis": False})
        if fallback.question_type in {QuestionType.OBJECTIVE, QuestionType.INFEASIBILITY, QuestionType.CONSTRAINTS, QuestionType.SOLVER_OUTCOME} and route.question_type != fallback.question_type:
            record["route_override_reason"] = "Explicit objective/infeasibility wording retained by the intent guard."
            return fallback, record
        if ((fallback.question_type == QuestionType.MODEL_OVERVIEW and
             re.search(r"\b(?:model (?:class|overview|dimensions|structure)|dimensions|overview)\b", question.casefold())) or
            (fallback.question_type == QuestionType.CONSTRAINT_STATUS and fallback.entity)) and route != fallback:
            record["route_override_reason"] = "Explicit model-overview or named constraint-status scope retained by the intent guard."
            return fallback, record
        # A language-model routing decision must not bypass an explicit counterfactual request.
        if fallback.requires_analysis and (route.question_type != fallback.question_type
                                          or route.entity != fallback.entity
                                          or route.target_value != fallback.target_value):
            record["route_override_reason"] = "Counterfactual request retained by the deterministic intent guard."
            return fallback, record
        if fallback.question_type == QuestionType.CLARIFICATION and route.question_type == QuestionType.MODEL_OVERVIEW:
            record["route_override_reason"] = "An unresolved request cannot default to a model overview."
            return fallback, record
        validated = _validate_route(route, question, snapshot)
        if validated.requires_analysis and not fallback.requires_analysis:
            validated = _terminal_route()
        if validated != route:
            record["proposed_route"] = route.model_dump(mode="json")
            record["route_validation"] = "The application normalized or withheld the proposed action."
        return validated, record
    except Exception as exc:
        record = dict(exc.record) if isinstance(exc, ProviderFailure) else {}
        return fallback, {**record,
            "operation": "route",
            "used_provider": "deterministic",
            "status": "unavailable",
            "reason": safe_error(exc),
        }


def _existing_analysis(evidence: EvidenceBundle, route: ChatRoute, variable_id: str) -> bool:
    for analysis in evidence.counterfactual_analyses:
        if analysis.question_type != route.question_type.value or analysis.variable_id != variable_id:
            continue
        if route.question_type == QuestionType.WHY_NOT_VALUE:
            if analysis.requested_target != route.target_value:
                continue
        return True
    return False


def _units_for_records(bundle: ReleasedExplanationBundle, record_ids: list[str]) -> list[AtomicExplanationUnit]:
    unit_ids = {record_id.removeprefix("record:") for record_id in record_ids}
    return [item for item in bundle.units if item.unit_id in unit_ids]


def _answer_from_records(
    question: str,
    records,
    claims,
    bundle,
    run_id: str,
    mode: str,
    provider: ChatProvider | None,
    question_type: QuestionType | None = None,
) -> tuple[list[AtomicExplanationUnit], bool, list[str], dict[str, Any]]:
    record_ids = [item.record_id for item in records]
    retrieved_claim_ids = {claim_id for item in records for claim_id in item.claim_ids}
    claims = [item for item in claims if item.claim_id in retrieved_claim_ids]
    if re.search(r'objective value|value.*objective|objective.*obtained|total (?:cost|profit)', question, re.I):
        claims = [c for c in claims if c.claim_type == 'objective_value']
    if "most important" in question.casefold() or "business priority" in question.casefold():
        binding = next((item for item in claims if item.claim_type == "constraint_status"), None)
        references = list(binding.evidence_references) if binding else ["model_snapshot.json#/constraints"]
        assessment = assess_importance_request(
            run_id, binding.entity_ids[0] if binding else "importance:undefined", references,
            SolverOptions(),
        )
        return [], True, [assessment.explanation + " Evidence: " + ", ".join(references)], {
            "operation": "answer", "status": "unsupported",
            "request_assessment": assessment.model_dump(mode="json"),
        }
    if not records or not claims:
        return [], True, ["No accepted retrieval evidence could answer this request."], {
            "operation": "answer", "status": "unavailable", "reason": "retrieval evidence missing"}
    fallback = canonical_units(claims, run_id, include_abstentions=True)
    fallback_abstained = not any(u.stance == ExplanationStance.FACT for u in fallback)
    if fallback_abstained:
        return fallback, True, [c.explanation for c in claims], {'operation': 'answer', 'status': 'unavailable',
            'answer_source': 'deterministic', 'release_gate_version': RELEASE_GATE_VERSION,
            'reason': 'The requested facts were unavailable or unverified in the recorded execution; no paid answer was attempted.'}
    if mode == "deterministic" or question_type == QuestionType.CONSTRAINTS:
        return fallback, fallback_abstained, [], {"operation": "answer", "used_provider": "deterministic", "answer_source": "deterministic", "release_gate_version": RELEASE_GATE_VERSION}
    if (provider is None or isinstance(provider, OpenAIChatProvider)) and not _credential_available():
        return fallback, fallback_abstained, ["Verified fallback—not AI-generated: no API credential was configured."], {
            "operation": "answer",
            "status": "unavailable",
            "reason": "OpenAI API credential is unavailable",
            "answer_source": "deterministic_fallback" if fallback else "none", "release_gate_version": RELEASE_GATE_VERSION,
        }
    record = {}
    try:
        def call(feedback):
            prompt = question + ("\nValidation feedback: " + json.dumps(feedback) if feedback else "")
            return (provider or OpenAIChatProvider()).answer(prompt,
                [item.model_dump(mode="json") for item in records],
                [{**item.model_dump(mode="json"), "numeric_fields": numeric_fields(item)} for item in claims])
        accepted, record = bounded_generation(call, claims, run_id)
        if not accepted:
            record.update({"answer_source": "deterministic_fallback" if fallback else "none", "used_provider": "deterministic"})
            details = '; '.join(record.get('diagnostics', [])) or 'The provider returned no releasable answer.'
            return fallback, fallback_abstained, ["Verified fallback—not AI-generated. AI generation failed: " + details], record
        record['answer_source'] = 'llm'
        # A broad answer must not omit its core catalogue or hide an unavailable requested fact.
        covered = {identifier for u in accepted for identifier in u.claim_ids}
        fill = [u for u in fallback if not set(u.claim_ids) & covered]
        if fill:
            accepted += fill
            record['answer_source'] = 'mixed'
        abstained = all(item.stance != ExplanationStance.FACT for item in accepted)
        return accepted, abstained, [], record
    except Exception as exc:
        if isinstance(exc, ProviderFailure):
            record.update(exc.record)
        return fallback, fallback_abstained, ["Verified fallback—not AI-generated. AI generation failed: " + safe_error(exc)], {
            **record,
            "operation": "answer",
            "status": "unavailable",
            "reason": safe_error(exc),
            "answer_source": "deterministic_fallback" if fallback else "none", "release_gate_version": RELEASE_GATE_VERSION,
        }


def ask_run(
    parent_path: Path,
    question: str,
    *,
    mode: str = "ai",
    runs_root: Path | None = None,
    embedder: Embedder | None = None,
    provider: ChatProvider | None = None,
    llm_config: LLMConfig | None = None,
    session_context: dict[str, Any] | None = None,
    allow_analysis: bool = True,
    route_override: tuple | None = None,
    analysis_generation_mode: str | None = None,
) -> Path:
    if mode not in {"ai", "deterministic"}:
        raise ValueError("Mode must be ai or deterministic")
    root, parent_dir = resolve_run(parent_path, runs_root)
    verify_run(parent_dir, root)
    parent_manifest = _read_json(parent_dir / "manifest.json", RunManifest)
    if parent_manifest.schema_version != 2:
        raise ValueError("Chat requires a version-2 analysis run")
    snapshot = _read_json(parent_dir / "model_snapshot.json", ModelSnapshot)
    solver_result = _read_json(parent_dir / "solver_result.json", SolverResult)
    parent_evidence = _read_json(parent_dir / "evidence.json", EvidenceBundle)
    baseline = analysis_baseline(solver_result, parent_evidence)
    config = llm_config or load_config()
    config.check_capabilities()
    selected_provider = provider or (OpenAIChatProvider(config.chat_model, config) if mode == "ai" else None)
    route, route_record = route_override or _route(question, snapshot, mode, selected_provider)
    route = _validate_route(route, question, snapshot)
    resolution_error = None
    if route.requires_analysis:
        _, resolution_error = try_resolve_identifier(route.entity or "", snapshot.variables)
        if resolution_error:
            route = route.model_copy(update={"requires_analysis": False})
            route_record["resolution_error"] = resolution_error
    if route.requires_analysis and not allow_analysis:
        variable_id, _ = try_resolve_identifier(route.entity or "", snapshot.variables)
        if not variable_id or not _existing_analysis(parent_evidence, route, variable_id):
            resolution_error = "This comparison condition disables new solver analysis; no recorded target evidence exists."
            route = route.model_copy(update={"requires_analysis": False})

    run_id = _new_run_id()
    run_dir = root / run_id
    run_dir.mkdir(exist_ok=False)
    selected_dir = parent_dir
    selected_run_id = parent_manifest.run_id
    counterfactual_triggered = False
    retrieval_entities: tuple[str, ...] = ()
    retrieval_claim_types: tuple[str, ...] = ()
    generation_record = None
    if route.requires_analysis:
        variable_id, resolution_error = try_resolve_identifier(route.entity or "", snapshot.variables)
        if variable_id is None:
            raise ValueError(resolution_error)
        retrieval_entities = (variable_id,)
        retrieval_claim_types = (route.question_type.value, "question_answer")
        if not _existing_analysis(parent_evidence, route, variable_id):
            counterfactual_triggered = True
            if route.question_type == QuestionType.WHY_VALUE:
                analysis = analyze_why_value(
                    snapshot,
                    parent_manifest.solver_options,
                    baseline,
                    parent_evidence.numerical_audit,
                    "chat-question",
                    variable_id,
                )
            else:
                analysis = analyze_why_not_value(
                    snapshot,
                    parent_manifest.solver_options,
                    baseline,
                    parent_evidence.numerical_audit,
                    "chat-question",
                    variable_id,
                    float(route.target_value),
                    allow_improvement=parent_evidence.supplied_solution is not None and baseline.solution_kind == "incumbent",
                )
            child_evidence = parent_evidence.model_copy(
                deep=True,
                update={"run_id": run_id, "counterfactual_analyses": [analysis]},
            )
            questions = QuestionsDocument(
                schema_version=2,
                questions=[
                    Question(
                        id="chat-question",
                        type=route.question_type,
                        text=question,
                        entity=variable_id,
                        target_value=route.target_value,
                    )
                ],
            )
            claims = build_claims(run_id, snapshot, solver_result, child_evidence, questions)
            bundle, _, generation_record = create_atomic_explanations(
                [item for item in claims if item.claim_type in {"why_value", "why_not_value"}],
                snapshot,
                child_evidence.metadata,
                run_id,
                analysis_generation_mode or mode,
                config.generation_model,
                config=config,
            )
            records = records_from_bundle(bundle, claims, snapshot.source.sha256)
            _write_json(run_dir / "model_snapshot.json", snapshot)
            _write_json(run_dir / "solver_result.json", solver_result)
            _write_json(run_dir / "evidence.json", child_evidence)
            if child_evidence.external_comparison is not None:
                _write_json(run_dir / "external_comparison.json", child_evidence.external_comparison)
            _write_json(run_dir / "questions.json", questions)
            _write_json(run_dir / "claim_assessments.json", [item.model_dump(mode="json") for item in claims])
            _write_json(run_dir / "atomic_explanations.json", bundle)
            _write_json(run_dir / "retrieval_records.json", [item.model_dump(mode="json") for item in records])
            build_index(run_dir / "retrieval.sqlite", records, embedder)
            selected_dir = run_dir
            selected_run_id = run_id
        else:
            claims = [ClaimAssessment.model_validate(item) for item in _read_json(parent_dir / "claim_assessments.json")]
            bundle = _read_json(parent_dir / "atomic_explanations.json", ReleasedExplanationBundle)
    else:
        claims = [ClaimAssessment.model_validate(item) for item in _read_json(parent_dir / "claim_assessments.json")]
        bundle = _read_json(parent_dir / "atomic_explanations.json", ReleasedExplanationBundle)

    if not route.requires_analysis:
        routing_types = {"objective": ("objective_value", "objective_definition"), "variable_value": ("variable_value", "variable_definition"),
                         "constraint_status": ("constraint_status", "constraint_definition", "constraint_activity", "constraint_slack"), "constraint_activity": ("constraint_activity",),
                         "infeasibility": ("relative_irreducible_conflict",),
                         "constraints": ("constraint_definition",),
                         "solver_outcome": ("solver_termination", "supplied_solution_audit", "external_result_agreement"),
                         "model_overview": ("model_context", "model_structure", "objective_definition", "variable_definition", "constraint_definition")}
        if "most important" in question.casefold():
            retrieval_claim_types = ("constraint_status",)
        else:
            retrieval_claim_types = routing_types.get(route.question_type.value, ())
        if route.entity and route.question_type.value == "variable_value":
            resolved, _ = try_resolve_identifier(route.entity, snapshot.variables)
            retrieval_entities = (resolved,) if resolved else ("unresolved:entity",)
        if route.entity and route.question_type.value in {"constraint_activity", "constraint_status"}:
            resolved, _ = try_resolve_identifier(route.entity, snapshot.constraints)
            retrieval_entities = (resolved,) if resolved else ("unresolved:entity",)

    index_path = selected_dir / "retrieval.sqlite"
    hits = [] if route.question_type in _DECLINE_TYPES or resolution_error or not index_path.is_file() else search_index(
        index_path,
        question,
        run_id=selected_run_id,
        model_sha256=snapshot.source.sha256,
        embedder=embedder,
        entity_ids=retrieval_entities,
        claim_types=retrieval_claim_types,
    )
    retrieved = load_records(index_path, [item.record_id for item in hits])
    if route.question_type in {QuestionType.MODEL_OVERVIEW, QuestionType.MODEL_STRUCTURE, QuestionType.CONSTRAINTS} and not resolution_error and index_path.is_file():
        all_records = _read_json(selected_dir / "retrieval_records.json")
        required = {'constraint_definition'} if route.question_type == QuestionType.CONSTRAINTS else {'model_context', 'model_structure', 'objective_definition'}
        core = [r['record_id'] for r in all_records if set(r['claim_types']) & required
                and r['run_id'] == selected_run_id and r['model_sha256'] == snapshot.source.sha256]
        merged_ids = list(dict.fromkeys(core))
        retrieved = load_records(index_path, merged_ids)
    if route.question_type == QuestionType.WHY_NOT_VALUE:
        catalog = {item.claim_id: item for item in claims}
        retrieved = [item for item in retrieved if any(
            catalog[claim_id].specification.get("target_value") == route.target_value
            for claim_id in item.claim_ids if claim_id in catalog)]
    clarification = None
    if route.question_type in _DECLINE_TYPES:
        if route.question_type == QuestionType.CLARIFICATION:
            clarification = "Please specify a model question and name the variable or constraint you mean. For a what-if question, give one variable and its exact target."
            reason = clarification
        else:
            reason = ("This chat supports questions about the selected optimization model and single-variable target re-solves. "
                      "Changes to model inputs and unrelated requests are outside its scope.")
        units, abstained, limitations, answer_record = [], True, [reason], {"status": route.question_type.value, "reason": reason}
    elif resolution_error:
        units, abstained, limitations, answer_record = [], True, [resolution_error], {"status": "unavailable", "reason": resolution_error}
    else:
        units, abstained, limitations, answer_record = _answer_from_records(
            question, retrieved, claims, bundle, selected_run_id, mode, selected_provider, route.question_type
        )
    answer = ChatAnswer(
        parent_run_id=parent_manifest.run_id,
        question=question,
        routed_type=route.question_type.value,
        retrieved_record_ids=[item.record_id for item in retrieved],
        explanation_units=units,
        counterfactual_triggered=counterfactual_triggered,
        abstained=abstained,
        limitations=limitations,
        clarification=clarification,
        answer_source=answer_record.get('answer_source', 'none'),
        outcome=(answer_record['status'] if answer_record.get('status') in {'unsupported', 'clarification', 'out_of_scope'}
                 else 'unavailable' if abstained else 'answered'),
        repair_attempts=answer_record.get('repair_attempts', 0),
        diagnostics=answer_record.get('diagnostics', []) + ([answer_record['reason']] if answer_record.get('reason') else []),
    )
    parent_reference = {
        "parent_run_id": parent_manifest.run_id,
        "parent_manifest_sha256": _artifact(parent_dir / "manifest.json").sha256,
        "parent_evidence_sha256": _artifact(parent_dir / "evidence.json").sha256,
        "selected_evidence_run_id": selected_run_id,
    }
    _write_json(run_dir / "parent_reference.json", parent_reference)
    _write_json(run_dir / "llm_config.json", config)
    if session_context is not None:
        _write_json(run_dir / "session_context.json", session_context)
    _write_json(run_dir / "chat_route.json", route)
    _write_json(run_dir / "retrieval_hits.json", [item.model_dump(mode="json") for item in hits])
    _write_json(run_dir / "chat_answer.json", answer)
    _write_json(
        run_dir / "llm_interaction.json",
        {"route": route_record, "generation": generation_record, "answer": answer_record},
    )
    lines = [f"# Grounded answer\n", f"Question: {question}\n"]
    lines.append(f"Answer source: **{answer.answer_source}** · outcome: **{answer.outcome}** · repair attempts: {answer.repair_attempts}\n")
    if answer.answer_source == 'deterministic_fallback':
        lines.append('**Verified fallback—not AI-generated.**\n')
    if limitations:
        lines.append(' '.join(limitations) + '\n')
    if units:
        for item in units:
            lines.append(f"- {item.text} [claims: {', '.join(item.claim_ids)}; evidence: {', '.join(item.evidence_references)}]")
            if item.limitations:
                lines.append("  Limitations: " + " ".join(item.limitations))
    else:
        lines.append("No AI answer was released. " + " ".join(limitations))
    lines.append("\nEvery displayed fact is limited to the cited run evidence and recorded tolerances.\n")
    _write_text(run_dir / "answer.md", "\n".join(lines))
    artifacts = {
        path.name: _artifact(path)
        for path in sorted(run_dir.iterdir())
        if path.is_file() and path.name != "manifest.json"
    }
    provider_record = ProviderRecord(
        requested_provider="openai" if mode == "ai" else "none",
        requested_model=config.chat_model if mode == "ai" else None,
        used_provider="openai" if answer.answer_source in {'llm', 'mixed'} else "deterministic",
        fallback_reason=("; ".join(limitations) or "AI answer unavailable") if mode == "ai" and answer.answer_source not in {'llm', 'mixed'} else None,
    )
    manifest = RunManifest(
        run_id=run_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        tool_version=__version__,
        python_version=parent_manifest.python_version,
        code_revision=_git_revision(),
        run_kind="chat",
        parent_run_id=parent_manifest.run_id,
        source_inputs=parent_manifest.source_inputs,
        solver_options=parent_manifest.solver_options,
        provider=provider_record,
        models={"generation": config.generation_model, "chat": config.chat_model},
        dependencies=_dependencies(),
        artifacts=artifacts,
    )
    _write_json(run_dir / "manifest.json", manifest)
    return run_dir


def _credential_available():
    try:
        return bool(load_key())
    except (RuntimeError, OSError):
        return False
