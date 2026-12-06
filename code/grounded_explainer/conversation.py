"""Run-scoped conversational context; every turn is an immutable execution."""
from __future__ import annotations

import math
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

from . import __version__
from .chat import ask_run, deterministic_route, _existing_analysis, _route, OpenAIChatProvider, _unsupported_model_edit
from .llm_runtime import load_config
from .model_io import try_resolve_identifier
from .pipeline import (_read_json, _write_json, _write_text, _new_run_id, _artifact,
                       _git_revision, _dependencies, verify_run, resolve_run)
from .schemas import (ModelSnapshot, EvidenceBundle, RunManifest, ChatAnswer, ChatRoute, QuestionType,
                      ProviderRecord)


def lineage(root: Path, previous: str | None, root_id: str) -> list[Path]:
    result, seen = [], set()
    while previous:
        if previous in seen:
            raise ValueError("Conversation lineage contains a cycle")
        seen.add(previous)
        turn = root / previous
        verify_run(turn, root)
        context = _read_json(turn / "session_context.json")
        if context["root_analysis_run_id"] != root_id:
            raise ValueError("Conversation cannot cross root model runs")
        if context.get("previous_turn_id"):
            if _artifact(root / context["previous_turn_id"] / "manifest.json").sha256 != context["previous_manifest_sha256"]:
                raise ValueError("Previous conversation turn hash mismatch")
        result.append(turn)
        previous = context.get("previous_turn_id")
    return result


def resolve_question(question, snapshot, evidence, prior_route=None):
    if _unsupported_model_edit(question):
        return question, ChatRoute(question_type="out_of_scope"), None
    action_question = re.fullmatch(r"\s*(?:what if (?:we |i )?|what happens if (?:we |i )?|why not )(.+?)[?.!]?", question, re.I)
    if action_question:
        action = action_question[1].strip().casefold()
        targets = [(variable.id, value) for variable in snapshot.variables
                   if variable.domain == "binary" and (meta := evidence.metadata.variables.get(variable.id))
                   for value, phrase in ((0, meta.zero_action), (1, meta.one_action))
                   if phrase and phrase.strip().casefold() == action]
        if len(targets) > 1:
            return question, None, "That action names multiple binary decisions. Please use one exact variable name."
        if targets:
            entity, target = targets[0]
            question = f"Why not set {entity} to {target}?"
    matches = []
    for variable in snapshot.variables:
        for name in (variable.id, variable.original_name):
            if name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", question, re.I):
                matches.append(variable.id)
    matches = sorted(set(matches))
    if len(matches) > 1:
        return question, None, "Please select one variable for this question."
    entity = matches[0] if matches else None
    text = question.casefold()
    relative = re.search(r"\b(increase|decrease|raise|reduce)\b.*?\bby\s+(-?\d+(?:\.\d+)?|one|two|three)\b", text)
    followup = bool(re.search(r"\b(it|that variable|this variable)\b", text))
    if entity is None and followup and prior_route and prior_route.get("entity"):
        entity, _ = try_resolve_identifier(prior_route["entity"], snapshot.variables)
    if (relative or followup or "why not" in text) and entity is None:
        return question, None, "Which variable do you mean? Select its exact model name or stable ID."
    if relative:
        audit = next((a for a in evidence.numerical_audit.variables if a.variable_id == entity), None)
        metadata = evidence.metadata.variables.get(entity)
        if audit is None or evidence.numerical_audit.primal_feasible is not True:
            return question, None, "No audited baseline value is available for a relative change."
        if not metadata or not metadata.unit:
            return question, None, "Supply a variable unit before requesting a relative change."
        suffix = text[relative.end():].strip(" ?.!")
        if suffix and suffix not in {"units", metadata.unit.casefold()}:
            return question, None, f"Use the recorded unit {metadata.unit}; unit conversion is not implemented."
        words = {"one": 1.0, "two": 2.0, "three": 3.0}
        token = relative[2]
        delta = words[token] if token in words else float(token)
        delta *= -1 if relative[1] in {"decrease", "reduce"} else 1
        target = audit.value + delta
        if not math.isfinite(target):
            return question, None, "Provide one finite change amount."
        route = ChatRoute(question_type="why_not_value", entity=entity, target_value=target, requires_analysis=True)
        return f"Why not set {entity} to {target:.17g}?", route, None
    if followup and entity:
        question = re.sub(r"\b(it|that variable|this variable)\b", entity, question, flags=re.I)
    try:
        route = deterministic_route(question, snapshot)
    except ValueError as exc:
        return question, None, str(exc)
    return question, route, None


def ask_conversation(root_path: Path, question: str, *, previous_turn: Path | None = None, **kwargs) -> Path:
    root, analysis_dir = resolve_run(root_path, kwargs.get("runs_root"))
    verify_run(analysis_dir, root)
    manifest = _read_json(analysis_dir / "manifest.json", RunManifest)
    if manifest.run_kind != "analysis":
        raise ValueError("A conversation must start from an analysis run")
    snapshot = _read_json(analysis_dir / "model_snapshot.json", ModelSnapshot)
    evidence = _read_json(analysis_dir / "evidence.json", EvidenceBundle)
    prior_id = Path(previous_turn).name if previous_turn else None
    turns = lineage(root, prior_id, manifest.run_id)
    previous_context = _read_json(turns[0] / "session_context.json") if turns else {}
    prior_route = _read_json(turns[0] / "chat_route.json") if turns else None
    resolved, _, clarification = resolve_question(question, snapshot, evidence, prior_route)
    context = {"schema_version": 1, "session_id": previous_context.get("session_id", uuid.uuid4().hex),
               "root_analysis_run_id": manifest.run_id, "root_manifest_sha256": _artifact(analysis_dir / "manifest.json").sha256,
               "previous_turn_id": prior_id, "previous_manifest_sha256": _artifact(turns[0] / "manifest.json").sha256 if turns else None,
               "original_question": question, "resolved_question": resolved, "relative_reference": "audited root baseline",
               "baseline_model_sha256": snapshot.source.sha256,
               "solver_options": manifest.solver_options.model_dump(mode="json")}
    if clarification:
        destination = root / _new_run_id()
        destination.mkdir()
        answer = ChatAnswer(parent_run_id=manifest.run_id, question=question, routed_type="clarification",
                            retrieved_record_ids=[], explanation_units=[], counterfactual_triggered=False,
                            abstained=True, limitations=[clarification], clarification=clarification, outcome='clarification')
        _write_json(destination / "chat_answer.json", answer)
        _write_json(destination / "chat_route.json", {"entity": None, "question_type": "clarification"})
        _write_json(destination / "session_context.json", context)
        _write_json(destination / "parent_reference.json", {"parent_run_id": manifest.run_id,
                    "parent_manifest_sha256": _artifact(analysis_dir / "manifest.json").sha256,
                    "parent_evidence_sha256": _artifact(analysis_dir / "evidence.json").sha256,
                    "selected_evidence_run_id": manifest.run_id})
        _write_json(destination / "clarification_assessment.json", {"status": "unavailable", "claim": question,
                    "explanation": clarification, "rule": "unambiguous_entity_baseline_and_unit/1.0",
                    "evidence_references": [f"{manifest.run_id}/model_snapshot.json#", f"{manifest.run_id}/evidence.json#/metadata"],
                    "actual_checks": {"question_resolved": False}, "tolerances": {"absolute": 1e-7, "relative": 1e-9},
                    "limitations": ["Clarification is required; no target was guessed and no solver or LLM was called."]})
        _write_text(destination / "answer.md", "# Clarification required\n\n" + clarification + "\n")
        saved = RunManifest(run_id=destination.name, created_at_utc=datetime.now(UTC).isoformat(),
                tool_version=__version__, python_version=manifest.python_version, code_revision=_git_revision(),
                run_kind="chat", parent_run_id=manifest.run_id, source_inputs=manifest.source_inputs,
                solver_options=manifest.solver_options, provider=ProviderRecord(requested_provider="none", used_provider="deterministic"),
                dependencies=_dependencies(), artifacts={p.name: _artifact(p) for p in destination.iterdir()})
        _write_json(destination / "manifest.json", saved)
        return destination
    selected = analysis_dir
    mode = kwargs.get("mode", "ai")
    config = kwargs.get("llm_config") or load_config()
    provider = kwargs.get("provider") or (OpenAIChatProvider(config.chat_model, config) if mode == "ai" else None)
    route, route_record = _route(resolved, snapshot, mode, provider)
    if route.requires_analysis:
        variable_id, _ = try_resolve_identifier(route.entity, snapshot.variables)
        for candidate in turns:
            if not (candidate / "evidence.json").is_file():
                continue
            candidate_manifest = _read_json(candidate / "manifest.json", RunManifest)
            candidate_evidence = _read_json(candidate / "evidence.json", EvidenceBundle)
            if (candidate_evidence.model_sha256 == snapshot.source.sha256 and
                candidate_manifest.tool_version == __version__ and
                candidate_manifest.solver_options == manifest.solver_options and
                candidate_evidence.numerical_audit == evidence.numerical_audit and
                candidate_evidence.supplied_solution == evidence.supplied_solution and
                _existing_analysis(candidate_evidence, route, variable_id)):
                selected = candidate
                break
    return ask_run(selected, resolved, session_context=context, route_override=(route, route_record), **kwargs)
