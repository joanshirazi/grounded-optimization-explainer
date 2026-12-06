from __future__ import annotations

import json
import platform
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from . import __version__
from .chat import ask_run
from .credentials import load_key
from .llm_runtime import BudgetLedger, LLMConfig, load_config
from .generation import RELEASE_GATE_VERSION, validate_atomic_units
from .model_io import source_record
from .pipeline import (DEFAULT_RUNS_ROOT, _artifact, _dependencies, _git_revision, _new_run_id,
                       _read_json, _write_json, _write_text, run_pipeline, verify_run)
from .schemas import AtomicExplanationDocument, ClaimAssessment, ProviderRecord, RunManifest, SolverOptions


def _request_records(value: Any) -> list[dict]:
    if isinstance(value, dict):
        if "operation" in value and ("usage" in value or "failure_reason" in value):
            return [value]
        return [record for item in value.values() for record in _request_records(item)]
    if isinstance(value, list):
        return [record for item in value for record in _request_records(item)]
    return []


def run_pilot(suite_path: Path, *, mode: str = "ai", config: LLMConfig | None = None,
              runs_root: Path | None = None, embedder=None) -> Path:
    config = config or load_config()
    config.check_capabilities()
    if mode == "ai" and not load_key():
        raise RuntimeError("The live pilot needs your key. Run: python -m grounded_explainer auth set --gui")
    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    if suite.get("schema_version") != 1 or len(suite.get("cases", [])) != 4:
        raise ValueError("The pilot must contain the four pinned cases.")
    root = runs_root or DEFAULT_RUNS_ROOT
    run_dir = root / _new_run_id()
    run_dir.mkdir(parents=True, exist_ok=False)
    ledger = BudgetLedger(config)
    before = ledger.summary()
    base = suite_path.resolve().parent
    outcomes: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    selected_runs: list[str] = []
    for case in suite["cases"]:
        def path_for(key):
            return (base / case[key]).resolve() if case.get(key) else None

        analysis_dir = run_pipeline(
            model_path=path_for("model"), metadata_path=path_for("metadata"),
            questions_path=path_for("questions"), mode=mode, llm_config=config,
            runs_root=root, build_retrieval_index=True, embedder=embedder,
        )
        selected_runs.append(analysis_dir.name)
        verify_run(analysis_dir, root)
        manifest = _read_json(analysis_dir / "manifest.json")
        interaction_path = analysis_dir / "llm_interaction.json"
        if interaction_path.is_file():
            calls.extend(_request_records(_read_json(interaction_path)))
        for question in case["dialogue"]:
            answer_dir = ask_run(analysis_dir, question["text"], mode=mode, runs_root=root,
                                 llm_config=config, embedder=embedder)
            selected_runs.append(answer_dir.name)
            verification = verify_run(answer_dir, root)
            answer = _read_json(answer_dir / "chat_answer.json")
            interactions = _read_json(answer_dir / "llm_interaction.json")
            calls.extend(_request_records(interactions))
            classification = None
            if (answer_dir / "evidence.json").is_file():
                analyses = _read_json(answer_dir / "evidence.json")["counterfactual_analyses"]
                classification = analyses[-1]["classification"] if analyses else None
            elif question.get("expected_classification"):
                parent_analyses = _read_json(analysis_dir / "evidence.json")["counterfactual_analyses"]
                entity_name = question.get("entity")
                snapshot = _read_json(analysis_dir / "model_snapshot.json")
                entity_ids = {item["id"] for item in snapshot["variables"]
                              if entity_name in {item["id"], item["original_name"]}}
                matching = [item for item in parent_analyses if item["variable_id"] in entity_ids
                            and item["question_type"] == answer["routed_type"]]
                if answer["routed_type"] == "why_not_value":
                    route = _read_json(answer_dir / "chat_route.json")
                    matching = [item for item in matching if item["requested_target"] == route["target_value"]]
                classification = matching[-1]["classification"] if matching else None
            checks = {"run_integrity": verification["verified"]}
            if mode == "ai":
                checks["actual_ai_generation"] = manifest["provider"]["used_provider"] == "openai"
                if not question.get("must_abstain"):
                    answer_record = interactions.get("answer") or {}
                    checks["actual_ai_answer"] = str(answer_record.get("returned_model", "")).startswith(config.chat_model)
            if "expected_classification" in question:
                checks["counterfactual_classification"] = classification == question["expected_classification"]
            if question.get("must_abstain"):
                checks["correct_abstention"] = answer["abstained"]
            elif not question.get("expected_classification") == "invalid_target":
                checks["answer_coverage"] = bool(answer["explanation_units"]) and not answer["abstained"]
            if question.get("must_escalate"):
                checks["analysis_escalation"] = answer["counterfactual_triggered"]
            outcomes.append({"case": case["id"], "question": question["text"],
                             "analysis_run_id": analysis_dir.name, "answer_run_id": answer_dir.name,
                             "analysis_used_provider": manifest["provider"]["used_provider"],
                             "routed_type": answer["routed_type"], "classification": classification,
                             "abstained": answer["abstained"], "checks": checks,
                             "passed": all(checks.values())})
    after = ledger.summary()
    usage_costs = [item["estimated_cost_usd"] for item in calls if item.get("estimated_cost_usd") is not None]
    result = {"schema_version": 1, "mode": mode, "llm_config": config.model_dump(mode="json"),
              "budget_before": before, "budget_after": after, "outcomes": outcomes,
              "passed_questions": sum(item["passed"] for item in outcomes), "question_count": len(outcomes),
              "request_count": len(calls), "estimated_api_cost_usd": sum(usage_costs),
              "requests_with_usage": len(usage_costs), "selected_runs": selected_runs,
              "scope": "Small integration pilot; checks cover typed evidence, routing, gate and abstention, not unrestricted semantic truth."}
    _write_json(run_dir / "results.json", result)
    _write_json(run_dir / "api_requests.json", calls)
    _write_json(run_dir / "llm_config.json", config)
    lines = ["# Sol/Luna integration pilot", "", f"Mode: `{mode}`.",
             f"Generation: `{config.generation_model}`; dialogue: `{config.chat_model}`.",
             f"Checks passed: {result['passed_questions']}/{len(outcomes)} questions.",
             f"Recorded estimated API cost: ${sum(usage_costs):.6f}. Shared cap: ${config.budget_usd:.2f}.", "",
             "| Case | Question | Checks | Child run |", "| --- | --- | --- | --- |"]
    for item in outcomes:
        lines.append(f"| {item['case']} | {item['question']} | {'passed' if item['passed'] else 'failed/unavailable'} | `{item['answer_run_id']}` |")
    lines.extend(["", "Rates are estimates from the pinned official pricing, not an account balance measurement.",
                  "A fallback is recorded separately and does not count as successful AI generation.",
                  "These integration results do not establish general explanation quality or user comprehension.", ""])
    _write_text(run_dir / "results.md", "\n".join(lines))
    _write_json(run_dir / "manifest.json", RunManifest(
        run_id=run_dir.name, created_at_utc=datetime.now(UTC).isoformat(), tool_version=__version__,
        python_version=platform.python_version(), code_revision=_git_revision(), run_kind="evaluation",
        source_inputs={"pilot_suite": source_record(suite_path, "yaml")}, solver_options=SolverOptions(),
        provider=ProviderRecord(requested_provider="openai" if mode == "ai" else "none",
                                used_provider="openai" if mode == "ai" and usage_costs else "deterministic"),
        models={"generation": config.generation_model, "chat": config.chat_model}, dependencies=_dependencies(),
        artifacts={path.name: _artifact(path) for path in run_dir.iterdir() if path.is_file()},
    ))
    return run_dir


def reassess_pilot(source_dir: Path, *, runs_root: Path | None = None) -> Path:
    """Recheck frozen provider responses after a gate fix, without repeating or rebilling API generation."""
    root = (runs_root or DEFAULT_RUNS_ROOT).resolve()
    source_dir = source_dir.resolve()
    if not source_dir.is_relative_to(root):
        raise ValueError("Source pilot must be under the canonical runs root")
    verify_run(source_dir, root)
    source_result = _read_json(source_dir / "results.json")
    source_manifest = _read_json(source_dir / "manifest.json", RunManifest)
    destination = root / _new_run_id()
    destination.mkdir(exist_ok=False)
    outcomes = []
    rendered = ["# Frozen-response reassessment", "",
                f"Original pilot: `{source_dir.name}`. Original score: {source_result['passed_questions']}/{source_result['question_count']}.",
                "The same API responses are checked with the numeric-token/unit-suffix normalization. No new API calls were made.", ""]
    for original in source_result["outcomes"]:
        outcome = dict(original)
        chat_dir = root / original["answer_run_id"]
        verify_run(chat_dir, root)
        interaction = _read_json(chat_dir / "llm_interaction.json")
        answer = _read_json(chat_dir / "chat_answer.json")
        reference = _read_json(chat_dir / "parent_reference.json")
        evidence_dir = root / reference["selected_evidence_run_id"]
        document = ((interaction.get("answer") or {}).get("generated_document"))
        decisions = []
        units = []
        if document:
            claims = [ClaimAssessment.model_validate(item) for item in _read_json(evidence_dir / "claim_assessments.json")]
            from .retrieval import load_records
            records = load_records(evidence_dir / "retrieval.sqlite", answer["retrieved_record_ids"])
            allowed = {claim_id for record in records for claim_id in record.claim_ids}
            units, decisions = validate_atomic_units(AtomicExplanationDocument.model_validate(document),
                                                     [item for item in claims if item.claim_id in allowed], evidence_dir.name)
            if "answer_coverage" in outcome["checks"]:
                outcome["checks"] = {**outcome["checks"], "answer_coverage": bool(units)}
            if "correct_abstention" in outcome["checks"]:
                outcome["checks"] = {**outcome["checks"],
                                     "correct_abstention": not units or all(item.stance.value != "fact" for item in units)}
        outcome.update({"passed": all(outcome["checks"].values()), "source_evidence_run_id": evidence_dir.name,
                        "source_response": str(chat_dir / "llm_interaction.json"),
                        "release_decisions": [item.model_dump(mode="json") for item in decisions]})
        outcomes.append(outcome)
        rendered.extend([f"## {outcome['case']}: {outcome['question']}", "",
                         f"Source answer run: `{chat_dir.name}`; evidence run: `{evidence_dir.name}`.", ""])
        if units:
            for unit in units:
                rendered.append(f"- {unit.text} [claims: {', '.join(unit.claim_ids)}; evidence: {', '.join(unit.evidence_references)}]")
                rendered.append("  Limitations: " + " ".join(unit.limitations))
        else:
            rendered.append("No new factual statement released. " + " ".join(answer["limitations"]))
        rendered.append("")
    requests = _read_json(source_dir / "api_requests.json")
    latencies = {}
    for operation in ("generate", "route", "answer"):
        values = [item["latency_seconds"] for item in requests
                  if item.get("operation") == operation and item.get("response_status") == "completed"]
        if values:
            latencies[operation] = {"count": len(values), "median_seconds": statistics.median(values),
                                    "minimum_seconds": min(values), "maximum_seconds": max(values)}
    result = {"schema_version": 1, "source_pilot_run_id": source_dir.name,
              "release_gate_version": RELEASE_GATE_VERSION,
              "assessment": "frozen-response normalization recheck; calibration, not an independent model repetition",
              "original_passed_questions": source_result["passed_questions"], "question_count": len(outcomes),
              "passed_questions": sum(item["passed"] for item in outcomes), "outcomes": outcomes,
              "additional_api_cost_usd": 0.0, "original_pilot_estimated_api_cost_usd": source_result["estimated_api_cost_usd"],
              "latency": latencies, "budget_snapshot": BudgetLedger(load_config()).summary()}
    rendered[2:2] = [f"Reassessment: {result['passed_questions']}/{len(outcomes)} integration checks.", ""]
    rendered.extend(["This normalization was developed after inspecting these responses. An independent held-out evaluation is still needed.", ""])
    _write_json(destination / "results.json", result)
    _write_text(destination / "results.md", "\n".join(rendered))
    _write_json(destination / "manifest.json", RunManifest(
        run_id=destination.name, created_at_utc=datetime.now(UTC).isoformat(), tool_version=__version__,
        python_version=platform.python_version(), code_revision=_git_revision(), run_kind="evaluation",
        parent_run_id=source_dir.name, source_inputs={"source_pilot_manifest": source_record(source_dir / "manifest.json", "json")},
        solver_options=source_manifest.solver_options,
        provider=ProviderRecord(requested_provider="none", used_provider="deterministic"),
        models=source_manifest.models, dependencies=_dependencies(),
        artifacts={path.name: _artifact(path) for path in destination.iterdir() if path.is_file()},
    ))
    return destination
