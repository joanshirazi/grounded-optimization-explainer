"""Six-condition local evaluation with frozen inputs and resumable immutable jobs."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import yaml
from . import __version__
from .benchmark_builder import CONDITIONS, FAMILIES
from .claims import assess_importance_request
from .chat import ask_run, _route, OpenAIChatProvider
from .credentials import key_status
from .generation import RELEASE_GATE_VERSION, PROMPT_VERSION, _NUMBER, validate_atomic_units
from .llm_runtime import BudgetLedger, StructuredClient, ProviderFailure, load_config, safe_error
from .model_io import load_model, source_record, sha256_file, try_resolve_identifier
from .pipeline import (DEFAULT_RUNS_ROOT, _read_json, _write_json, _write_text, _new_run_id,
                       _artifact, _git_revision, _dependencies, run_pipeline, verify_run)
from .retrieval import SentenceTransformerEmbedder, load_records
from .schemas import (AtomicExplanationDocument, AtomicExplanationUnit, NumericMention, ClaimAssessment,
                      RunManifest, ProviderRecord, SolverOptions, ModelSnapshot)
from .semantics import numeric_fields
from .study_types import StudyDocument
from .study_metrics import score_answer, aggregate, SCORING_VERSION


def implementation_hash():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def validate(path):
    path = Path(path).resolve()
    suite = yaml.safe_load(path.read_text(encoding="utf-8"))
    if suite.get("schema_version") != 3 or suite.get("conditions") != CONDITIONS:
        raise ValueError("Version-3 suite must declare all six model-neutral conditions in order")
    instances = suite["instances"]
    if len(instances) != 20 or len({i["id"] for i in instances}) != 20:
        raise ValueError("Exactly twenty unique instances are required")
    if {i["family"] for i in instances} != set(FAMILIES):
        raise ValueError("All four families are required")
    classes, hashes = [], set()
    freeze = _read_json(path.parent / "freeze.json")
    for name, expected in freeze["files"].items():
        if sha256_file(path.parent / name) != expected: raise ValueError(f"Frozen benchmark hash mismatch: {name}")
    for item in instances:
        snapshot = load_model(path.parent / item["model"])
        if snapshot.model_class != item["model_class"]: raise ValueError("Declared model class mismatch")
        classes.append(snapshot.model_class); hashes.add(snapshot.source.sha256)
        if len(item["evaluation_questions"]) != 8: raise ValueError("Eight questions per instance required")
        for field in ("metadata", "reference", "data", "questions"):
            if not (path.parent / item[field]).is_file(): raise ValueError("Benchmark input missing")
    if classes.count("LP") != 10 or classes.count("MILP") != 10: raise ValueError("10 LP and 10 MILP required")
    calibration = suite["calibration_questions"]
    if len(calibration) != 24 or len(suite["repeat_subset"]) != 32: raise ValueError("24 calibration and 32 repeat questions required")
    if any(sha256_file(path.parent / q["model"]) in hashes for q in calibration):
        raise ValueError("Calibration model overlaps the held-out benchmark")
    members = {(q["instance_id"], q["question_id"]) for q in suite["repeat_subset"]}
    if len(members) != 32: raise ValueError("Duplicate repeat member")
    status = key_status()
    return {"schema_version": 3, "suite_sha256": sha256_file(path), "freeze_sha256": sha256_file(path.parent / "freeze.json"),
            "instance_count": 20, "question_count": 160, "lp_count": 10, "milp_count": 10,
            "calibration_question_count": 24, "repeat_question_count": 32,
            "credential_configured": bool(status["environment_key_present"] or status["encrypted_key_present"]),
            "benchmark_review": suite["status"], "suite": suite}


def estimate(path, config=None):
    validated = validate(path); validated.pop("suite")
    config = config or load_config()
    budget = BudgetLedger(config).summary()
    # Measured development generation costs plus conservative context growth allowance.
    # Actual requests still reserve their counted-input + maximum-output ceiling atomically.
    generation_jobs, dialogue_batches, routes = 72, 108, 448
    expected = generation_jobs * 0.032 + 20 * 0.025 + 20 * 0.008 + dialogue_batches * 0.0025 + routes * 0.00006
    return {**validated, "phase": "estimate", "estimated_additional_usd": round(expected, 6),
            "basis": "72 Sol answer batches at $0.032, 20 initial generations at $0.025, 20 escalations at $0.008, 108 Luna batches at $0.0025, 448 routes at $0.00006; conservative projection from development, not a billing guarantee",
            "budget": budget, "fits_forecast": expected <= budget["remaining_usd"],
            "hard_request_reservations_enforced": True}


def finalize(directory, *, sources=None, parent=None, provider=None, models=None):
    manifest = RunManifest(run_id=directory.name, created_at_utc=datetime.now(UTC).isoformat(),
        tool_version=__version__, python_version=__import__("platform").python_version(), code_revision=_git_revision(),
        run_kind="evaluation", parent_run_id=parent, source_inputs=sources or {}, solver_options=SolverOptions(),
        provider=provider or ProviderRecord(requested_provider="none", used_provider="deterministic"),
        models=models or {}, dependencies=_dependencies(),
        artifacts={p.name: _artifact(p) for p in directory.iterdir() if p.is_file() and p.name != "manifest.json"})
    _write_json(directory / "manifest.json", manifest)


def claim_catalog(claims, snapshot=None):
    return [{"claim_id": c.claim_id, "run_id": c.run_id, "claim_type": c.claim_type, "status": c.status.value,
             "entity_ids": c.entity_ids, "specification": c.specification, "numeric_fields": numeric_fields(c),
             "evidence_references": c.evidence_references, "actual_checks": c.actual_checks,
             "verification_rule_id": c.verification_rule_id, "verification_rule_version": c.verification_rule_version,
             "entities": [{"id": entity, "original_name": (snapshot.variable_by_id.get(entity) or snapshot.constraint_by_id.get(entity)).original_name}
                          for entity in c.entity_ids if snapshot and (entity in snapshot.variable_by_id or entity in snapshot.constraint_by_id)],
             "assumptions": c.assumptions, "limitations": c.limitations}
            for c in claims]


def target_claim(question, claims):
    types = {"q1": "model_structure", "q2": "objective_value", "q3": "variable_value", "q4": "constraint_status",
             "q5": "why_value", "q6": "why_not_value", "q7": "relative_irreducible_conflict", "q8": "importance"}
    candidates = [c for c in claims if c.claim_type == types[question["id"]]]
    if question.get("entity"):
        named = [c for c in candidates if c.specification.get("name") == question["entity"] or
                 c.specification.get("variable_id") == question.get("resolved_entity") or
                 question.get("resolved_entity") in c.entity_ids]
        if named: candidates = named
    return candidates[0] if candidates else None


def answer_from_claim(question, claim, snapshot):
    qid = question["id"]
    base = {"question_id": qid, "intent": "constraint_status" if qid == "q8" else question["type"],
            "status": claim.status.value if claim else "unavailable", "text": claim.explanation if claim else "Evidence unavailable",
            "claim_ids": [claim.claim_id] if claim else [], "evidence_references": claim.evidence_references if claim else []}
    if not claim or claim.status.value != "verified": return base
    s = claim.specification
    if qid == "q1": base.update(variable_count=s["variable_count"], constraint_count=s["constraint_count"], sense=s["objective_sense"], model_class=s["model_class"])
    elif qid in {"q2", "q3"}: base.update(value=s["value"], unit=s.get("unit"))
    elif qid == "q4": base["binding"] = bool(s.get("binding_lower") or s.get("binding_upper"))
    elif qid == "q5": base.update(classification=s["classification"], lower=s["lower_optimal_value"], upper=s["upper_optimal_value"], unit=s.get("variable_unit"))
    elif qid == "q6": base.update(classification=s["classification"], value=s.get("objective_change"), target_value=s.get("target_value"), variable_unit=s.get("variable_unit"), unit=s.get("objective_unit") if s["classification"] == "worse_objective" else None)
    elif qid == "q7": base["conflict_rows"] = [snapshot.constraint_by_id[i].original_name for i in s["constraint_ids"]]
    if qid == "q2": base["termination"] = claim.actual_checks.get("termination")
    return base


def release_answer(answer, claim, snapshot=None):
    if claim is None: return False, ["no allowlisted claim"], False
    reasons = []
    citation_valid = answer.claim_ids == [claim.claim_id] and set(answer.evidence_references) == set(claim.evidence_references)
    if not citation_valid: reasons.append("citation is not the exact current allowed claim/evidence set")
    if answer.status != claim.status.value: reasons.append("answer status differs from claim assessment")
    spec = claim.specification
    mapping = {"value": "objective_change" if claim.claim_type == "why_not_value" else "value",
               "lower": "lower_optimal_value", "upper": "upper_optimal_value", "target_value": "target_value", "variable_count": "variable_count", "constraint_count": "constraint_count"}
    declared = []
    fields = {f["semantic_role"]: f for f in numeric_fields(claim)}
    for key, source in mapping.items():
        value = getattr(answer, key)
        if value is None: continue
        field = fields.get(source)
        if field is None or abs(value - field["value"]) > claim.absolute_tolerance + claim.relative_tolerance * max(1, abs(value)):
            reasons.append(f"{key} conflicts with designated specification.{source}")
        elif key not in {"variable_count", "constraint_count"} and (answer.variable_unit if key == "target_value" else answer.unit) != field["unit"]:
            reasons.append(f"unit conflicts with specification.{source}")
        else: declared.append(field)
    if answer.sense is not None and answer.sense != spec.get("sense", spec.get("objective_sense")): reasons.append("objective sense mismatch")
    if answer.model_class is not None and answer.model_class != spec.get("model_class"): reasons.append("model class mismatch")
    if answer.conflict_rows:
        if snapshot is None or set(answer.conflict_rows) != {snapshot.constraint_by_id[i].original_name for i in spec.get("constraint_ids", [])}:
            reasons.append("conflict rows differ from the cited conflict")
    if answer.classification is not None and answer.classification != spec.get("classification"): reasons.append("counterfactual classification mismatch")
    if answer.termination is not None and answer.termination != claim.actual_checks.get("termination", spec.get("termination")): reasons.append("solver termination mismatch")
    if answer.binding is not None and answer.binding != bool(spec.get("binding_lower") or spec.get("binding_upper")): reasons.append("binding status mismatch")
    mentions = []
    for match in _NUMBER.finditer(answer.text):
        value = float(match[0]); field = next((f for f in declared if abs(value - f["value"]) < 1e-8 * max(1, abs(value))), None)
        if field:
            mentions.append(NumericMention(text=match[0], value=field["value"], unit=field["unit"], claim_id=claim.claim_id,
                                           source_field=field["source_field"], semantic_role=field["semantic_role"]))
    unit = AtomicExplanationUnit(unit_id=answer.question_id, text=answer.text, stance="fact" if answer.status == "verified" else "abstention",
        claim_ids=answer.claim_ids, evidence_references=answer.evidence_references, entity_ids=claim.entity_ids,
        numeric_mentions=mentions, assumptions=claim.assumptions, limitations=claim.limitations)
    _, decisions = validate_atomic_units(AtomicExplanationDocument(audience="practitioner", units=[unit]), [claim], claim.run_id)
    reasons.extend(decisions[0].reasons)
    return not reasons, sorted(set(reasons)), citation_valid


class Journal:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as c:
            c.execute("CREATE TABLE IF NOT EXISTS jobs (experiment TEXT, key TEXT, result TEXT, PRIMARY KEY(experiment,key))")
    def get(self, experiment, key):
        with sqlite3.connect(self.path) as c:
            row = c.execute("SELECT result FROM jobs WHERE experiment=? AND key=?", (experiment, key)).fetchone()
        return Path(row[0]) if row else None
    def put(self, experiment, key, result):
        with sqlite3.connect(self.path) as c:
            c.execute("INSERT INTO jobs VALUES (?,?,?)", (experiment, key, str(result)))
    def all(self, experiment):
        with sqlite3.connect(self.path) as c:
            return [Path(r[0]) for r in c.execute("SELECT result FROM jobs WHERE experiment=? ORDER BY key", (experiment,))]
    def items(self, experiment):
        with sqlite3.connect(self.path) as c:
            return [(r[0], Path(r[1])) for r in c.execute("SELECT key,result FROM jobs WHERE experiment=? ORDER BY key", (experiment,))]


def execute(path, *, experiment=None, config=None, runs_root=None):
    config = config or load_config(); checked = validate(path); suite = checked.pop("suite")
    base = Path(path).resolve().parent; root = Path(runs_root or DEFAULT_RUNS_ROOT)
    root.mkdir(exist_ok=True, parents=True)
    fingerprint = {"suite_sha256": checked["suite_sha256"], "freeze_sha256": checked["freeze_sha256"],
                   "implementation_sha256": implementation_hash(), "llm_config": config.model_dump(mode="json"),
                   "release_gate_version": RELEASE_GATE_VERSION, "prompt_version": PROMPT_VERSION,
                   "dependencies": _dependencies(), "requirements_sha256": sha256_file(Path(__file__).resolve().parents[1] / "requirements.txt"),
                   "solver_options": SolverOptions().model_dump(mode="json"),
                   "embedding_model": "sentence-transformers/all-MiniLM-L6-v2", "embedding_revision": "c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
                   "protocol": "one full pass; two extra repetitions on the fixed balanced 32-question subset", "concurrency": 2}
    fingerprint["evaluation_prompt_version"] = "study-answers/1.1.0"
    journal = Journal(root.parent / "code/.state/study_jobs.sqlite")
    if experiment:
        experiment = Path(experiment); verify_run(experiment, root)
        if _read_json(experiment / "experiment_config.json") != fingerprint: raise ValueError("Resume requires identical code, config and frozen inputs")
    else:
        forecast = estimate(path, config)
        experiment = root / _new_run_id(); experiment.mkdir()
        _write_json(experiment / "experiment_config.json", fingerprint); _write_json(experiment / "forecast.json", forecast)
        finalize(experiment, sources={"suite": source_record(Path(path), "yaml"), "freeze": source_record(base / "freeze.json", "json")})
        if not forecast["fits_forecast"]:
            print(f"Forecast exceeds remaining allowance; no paid calls made. {experiment}", flush=True)
            return experiment
    embedder = SentenceTransformerEmbedder()
    parents = {}
    def initial_analysis(item):
        key = f"baseline:{item['id']}"
        saved = journal.get(experiment.name, key)
        if saved: verify_run(saved, root)
        else:
            saved = run_pipeline(model_path=base / item["model"], metadata_path=base / item["metadata"],
                                 questions_path=base / item["questions"], mode="ai", runs_root=root,
                                 build_retrieval_index=True, embedder=embedder, llm_config=config)
            journal.put(experiment.name, key, saved)
        print(f"Initial evidence ready: {item['id']}", flush=True)
        return item["id"], saved
    with ThreadPoolExecutor(max_workers=2) as pool:
        for model_id, saved in pool.map(initial_analysis, suite["instances"]):
            parents[model_id] = saved
    repeated = {(q["instance_id"], q["question_id"]) for q in suite["repeat_subset"]}

    def job(item, condition, repetition):
        job_started = time.perf_counter()
        key = f"{condition}:{item['id']}:{repetition}"
        existing = journal.get(experiment.name, key)
        if existing:
            verify_run(existing, root); return existing
        questions = [q for q in item["evaluation_questions"] if repetition == 0 or (item["id"], q["id"]) in repeated]
        parent = parents[item["id"]]
        snapshot = _read_json(parent / "model_snapshot.json", ModelSnapshot)
        all_claims = [ClaimAssessment.model_validate(c) for c in _read_json(parent / "claim_assessments.json")]
        focus_id, _ = try_resolve_identifier(item["evaluation_questions"][3]["entity"], snapshot.constraints)
        binding_claim = next(c for c in all_claims if c.claim_type == "constraint_status" and focus_id in c.entity_ids)
        importance = assess_importance_request(parent.name, focus_id, binding_claim.evidence_references, SolverOptions())
        all_claims.append(importance)
        contexts, routes, interactions, sources, outcomes = {}, {}, [], {"baseline_manifest": source_record(parent / "manifest.json", "json")}, []
        condition_claims = {}
        retrieval_stats = {}
        for question in questions:
            q = dict(question)
            entities = snapshot.variables if q["type"] in {"variable_value", "why_value", "why_not_value"} else snapshot.constraints
            if q.get("entity"): q["resolved_entity"], _ = try_resolve_identifier(q["entity"], entities)
            catalog = list(all_claims)
            if q["id"] == "q6" and condition in {"deterministic_template", "sol_verified_gate"}:
                math_key = f"counterfactual:{item['id']}"
                cf = journal.get(experiment.name, math_key)
                if not cf:
                    cf = ask_run(parent, q["text"], mode="deterministic", runs_root=root, embedder=embedder, llm_config=config)
                    journal.put(experiment.name, math_key, cf)
                verify_run(cf, root)
                catalog = [ClaimAssessment.model_validate(c) for c in _read_json(cf / "claim_assessments.json")]
                sources[f"counterfactual_{q['id']}"] = source_record(cf / "manifest.json", "json")
            if condition in {"dialogue_verified_rag", "dialogue_rag_analysis"}:
                route, route_record = _route(q["text"], snapshot, "ai", OpenAIChatProvider(config.chat_model, config))
                interactions.append(route_record); routes[q["id"]] = route.model_dump(mode="json")
                gather_key = f"gather:{condition}:{item['id']}:{q['id']}:" + hashlib.sha256(json.dumps(routes[q["id"]], sort_keys=True).encode()).hexdigest()
                gathered = journal.get(experiment.name, gather_key)
                if gathered is None:
                    gathered = ask_run(parent, q["text"], mode="deterministic", runs_root=root, embedder=embedder,
                                      llm_config=config, allow_analysis=condition == "dialogue_rag_analysis", route_override=(route, route_record),
                                      analysis_generation_mode="ai" if condition == "dialogue_rag_analysis" else None)
                    journal.put(experiment.name, gather_key, gathered)
                sources[f"retrieval_{q['id']}"] = source_record(gathered / "manifest.json", "json")
                answer = _read_json(gathered / "chat_answer.json")
                ref = _read_json(gathered / "parent_reference.json")
                selected = root / ref["selected_evidence_run_id"]
                records = load_records(selected / "retrieval.sqlite", answer["retrieved_record_ids"])
                allowed = {cid for record in records for cid in record.claim_ids}
                catalog = [ClaimAssessment.model_validate(c) for c in _read_json(selected / "claim_assessments.json") if c["claim_id"] in allowed]
                if q["id"] == "q8": catalog = [importance]
                contexts[q["id"]] = {"retrieval_records": [r.model_dump(mode="json") for r in records], "claims": claim_catalog(catalog, snapshot)}
                expected_type = {"q1": "model_structure", "q2": "objective_value", "q3": "variable_value", "q4": "constraint_status", "q5": "why_value", "q6": "why_not_value", "q7": "relative_irreducible_conflict", "q8": "constraint_status"}[q["id"]]
                eligible = _read_json(selected / "retrieval_records.json")
                relevant = {r["record_id"] for r in eligible if expected_type in r["claim_types"] and
                            (not q.get("resolved_entity") or q["resolved_entity"] in r["entity_ids"])}
                hits = [r.record_id for r in records]
                ranks = [i + 1 for i, record_id in enumerate(hits) if record_id in relevant]
                retrieval_stats[q["id"]] = {"recall_at_8": len(set(hits) & relevant) / len(relevant) if relevant else None,
                                            "reciprocal_rank": 1 / min(ranks) if ranks else (0.0 if relevant else None),
                                            "solver_escalated": answer["counterfactual_triggered"],
                                            "retrieval_answerability": bool(catalog)}
                if q.get("entity"):
                    routed_id, _ = try_resolve_identifier(route.entity or "", entities)
                    retrieval_stats[q["id"]]["entity_resolution_accuracy"] = routed_id == q["resolved_entity"]
            claim = target_claim(q, catalog)
            condition_claims[q["id"]] = claim
            if condition == "deterministic_template":
                outcomes.append(answer_from_claim(q, claim, snapshot))
            elif condition == "sol_verified_gate": contexts[q["id"]] = {"claims": claim_catalog([claim] if claim else [], snapshot)}
        provider_record = None; document = None
        if condition != "deterministic_template":
            model = config.generation_model if condition.startswith("sol_") else config.chat_model
            payload = {"questions": [{"id": q["id"], "text": q["text"]} for q in questions]}
            grounded = condition in {"sol_verified_gate", "dialogue_verified_rag", "dialogue_rag_analysis"}
            if grounded: payload["evidence_by_question"] = contexts
            else:
                payload.update(model_snapshot=snapshot.model_dump(mode="json"), solver_result=_read_json(parent / "solver_result.json"),
                               supplied_metadata=_read_json(parent / "evidence.json")["metadata"])
            instructions = ("Answer each supplied optimization question once with its original question_id. Output concise natural language and typed fields. "
                "Use intent model_overview, objective, variable_value, constraint_status, why_value, why_not_value, or infeasibility. "
                "Importance questions are constraint_status intent but unsupported without a criterion. Do not infer business facts. "
                "For q1 return variable_count, constraint_count, sense=minimize|maximize and model_class=LP|MILP. "
                "For objective return value, unit, termination. For variable return value and unit. For binding return binding. "
                "For why-value return classification=value_necessary|alternative_optimum|inconclusive, lower, upper and their variable unit in the field named unit (not variable_unit). "
                "For why-not return target_value, variable_unit, and classification=same_quality|worse_objective|infeasible|invalid_target|inconclusive; if worse return positive objective deterioration in value and its objective unit in unit. "
                "For conflicts return ORIGINAL ROW NAMES in conflict_rows, not stable IDs. Copy claim_ids and ALL evidence_references when supplied; never invent citations. "
                "Use only supplied information. Missing counterfactual evidence requires unavailable, not intuition. An infeasible model has no optimum value. "
                "Facts require verified status; use unavailable or unsupported when appropriate. No numerical calculations or tool calls. "
                "Keep prose to one short claim-sized sentence; do not include numbers other than the returned typed fields. Preserve objective sense and classification. "
                "Return null for unrelated fields; variable_unit belongs to target_value, while unit belongs to value/lower/upper. "
                "Mathematical findings are conditional on supplied models and tolerances, not real-world causal explanations.")
            try:
                document, provider_record = StructuredClient(config).parse(operation="study_answers", model=model, instructions=instructions,
                    payload=payload, output_type=StudyDocument, effort=config.generation_reasoning if model == config.generation_model else config.chat_reasoning,
                    max_output_tokens=4096)
                interactions.append(provider_record)
                outcomes = [a.model_dump(mode="json") for a in document.answers]
            except Exception as exc:
                provider_record = dict(exc.record) if isinstance(exc, ProviderFailure) else {"failure_reason": safe_error(exc)}
                interactions.append(provider_record)
        directory = root / _new_run_id(); directory.mkdir()
        release = {}
        for answer in outcomes:
            if condition in {"sol_verified_gate", "dialogue_verified_rag", "dialogue_rag_analysis"}:
                accepted, reasons, citation = release_answer(__import__("grounded_explainer.study_types", fromlist=["StudyAnswer"]).StudyAnswer.model_validate(answer), condition_claims.get(answer["question_id"]), snapshot)
                release[answer["question_id"]] = {"accepted": accepted, "reasons": reasons, "citation_validity": citation}
        _write_json(directory / "study_answers.json", outcomes)
        _write_json(directory / "interaction.json", interactions)
        _write_json(directory / "release.json", release)
        _write_json(directory / "allowed_claims.json", {qid: c.model_dump(mode="json") if c else None for qid, c in condition_claims.items()})
        _write_json(directory / "question_contexts.json", contexts)
        _write_json(directory / "routes.json", routes)
        _write_json(directory / "retrieval_metrics.json", retrieval_stats)
        _write_json(directory / "job.json", {"experiment": experiment.name, "condition": condition, "instance_id": item["id"],
                  "repetition": repetition, "question_ids": [q["id"] for q in questions],
                  "wall_time_seconds_before_finalization": time.perf_counter() - job_started,
                  "scope": "Experimental typed outputs; raw conditions are not grounded release artifacts", "release_gate_version": RELEASE_GATE_VERSION})
        finalize(directory, sources={**sources, "experiment": source_record(experiment / "manifest.json", "json")}, parent=experiment.name,
                 provider=ProviderRecord(requested_provider="none" if condition == "deterministic_template" else "openai",
                    requested_model=None if condition == "deterministic_template" else (config.generation_model if condition.startswith("sol_") else config.chat_model),
                    used_provider="openai" if outcomes and condition != "deterministic_template" else "deterministic",
                    fallback_reason="No provider output" if not outcomes else None),
                 models={"generation": config.generation_model, "chat": config.chat_model})
        journal.put(experiment.name, key, directory)
        print(f"Completed {key}: {len(outcomes)}/{len(questions)} structured answers", flush=True)
        return directory

    tasks = [(item, condition, repetition) for condition in CONDITIONS for repetition in range(1 if condition == "deterministic_template" else 3)
             for item in suite["instances"] if repetition == 0 or any(i == item["id"] for i, _ in repeated)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(job, *task) for task in tasks]
        for future in as_completed(futures): future.result()
    print(f"Experiment complete: {experiment}", flush=True)
    return experiment


def score(path, experiment, runs_root=None):
    checked = validate(path); suite = checked["suite"]; base = Path(path).resolve().parent
    root = Path(runs_root or DEFAULT_RUNS_ROOT); experiment = Path(experiment)
    verify_run(experiment, root)
    fingerprint = _read_json(experiment / "experiment_config.json")
    if fingerprint["suite_sha256"] != checked["suite_sha256"]: raise ValueError("Scoring suite mismatch")
    journal = Journal(root.parent / "code/.state/study_jobs.sqlite")
    rows, costs, latencies, references = [], 0.0, [], {}
    captured_calls = {}
    direct_calls = {condition: {} for condition in CONDITIONS}
    shared_generation = {}
    escalation_calls = {}
    job_durations = {condition: [] for condition in CONDITIONS}
    def capture(value):
        if isinstance(value, dict):
            if value.get("budget_call_id"):
                captured_calls[value["budget_call_id"]] = value
            else:
                for child in value.values(): capture(child)
        elif isinstance(value, list):
            for child in value: capture(child)
    member = {(q["instance_id"], q["question_id"]) for q in suite["repeat_subset"]}
    for journal_key, directory in journal.items(experiment.name):
        verify_run(directory, root)
        references[directory.name] = source_record(directory / "manifest.json", "json")
        for filename in ("interaction.json", "llm_interaction.json"):
            if (directory / filename).is_file(): capture(_read_json(directory / filename))
        if journal_key.startswith("baseline:") and (directory / "llm_interaction.json").is_file():
            record = _read_json(directory / "llm_interaction.json")
            if record.get("budget_call_id"): shared_generation[record["budget_call_id"]] = record
        if journal_key.startswith("gather:dialogue_rag_analysis:") and (directory / "llm_interaction.json").is_file():
            record = _read_json(directory / "llm_interaction.json").get("generation") or {}
            if record.get("budget_call_id"): escalation_calls[record["budget_call_id"]] = record
        if not (directory / "job.json").is_file(): continue
        job = _read_json(directory / "job.json")
        job_durations[job["condition"]].append(job.get("wall_time_seconds_before_finalization"))
        item = next(i for i in suite["instances"] if i["id"] == job["instance_id"])
        data, reference = _read_json(base / item["data"]), _read_json(base / item["reference"])
        answers = _read_json(directory / "study_answers.json")
        answer_ids = [a["question_id"] for a in answers]
        if len(answer_ids) != len(set(answer_ids)) or not set(answer_ids).issubset(job["question_ids"]):
            answers = []  # fail closed on duplicate or fabricated question IDs
        by_id = {a["question_id"]: a for a in answers}
        releases, routes, retrieval = _read_json(directory / "release.json"), _read_json(directory / "routes.json"), _read_json(directory / "retrieval_metrics.json")
        for interaction in _read_json(directory / "interaction.json"):
            if interaction.get("budget_call_id"): direct_calls[job["condition"]][interaction["budget_call_id"]] = interaction
            costs += interaction.get("estimated_cost_usd", 0)
            if interaction.get("latency_seconds") is not None: latencies.append(interaction["latency_seconds"])
        for qid in job["question_ids"]:
            q = next(q for q in item["evaluation_questions"] if q["id"] == qid)
            released = releases.get(qid, {}).get("accepted", True)
            rmetrics = dict(retrieval.get(qid, {}))
            if "solver_escalated" in rmetrics:
                rmetrics["typed_analysis_routing_correctness"] = bool(rmetrics["solver_escalated"]) == (job["condition"] == "dialogue_rag_analysis" and qid == "q6")
            if qid in releases: rmetrics["citation_validity"] = releases[qid]["citation_validity"]
            result = score_answer(by_id.get(qid), q, data, reference, released=released, route=routes.get(qid), retrieval=rmetrics)
            rows.append({**job, "question_id": qid, "model_class": item["model_class"], "family": item["family"],
                         "repeat_member": (item["id"], qid) in member, "source_run": directory.name, "score": result,
                         "release_accepted": released, "release_reasons": releases.get(qid, {}).get("reasons", [])})
        references[directory.name] = source_record(directory / "manifest.json", "json")
    result = aggregate(rows)
    from .prose_challenge import run_challenge
    import numpy as np
    condition_usage = []
    for condition in CONDITIONS:
        measured = [r for r in rows if r["condition"] == condition]
        condition_usage.append({"condition": condition, "question_executions": len(measured),
            "direct_api_cost_usd": sum(r.get("estimated_cost_usd", 0) for r in direct_calls[condition].values()),
            "escalation_generation_cost_usd": sum(r.get("estimated_cost_usd", 0) for r in escalation_calls.values()) if condition == "dialogue_rag_analysis" else 0.0,
            "input_tokens": sum((r.get("usage") or {}).get("input_tokens", 0) for r in direct_calls[condition].values()),
            "output_tokens": sum((r.get("usage") or {}).get("output_tokens", 0) for r in direct_calls[condition].values()),
            "median_case_job_wall_seconds": float(np.median([v for v in job_durations[condition] if v is not None])) if any(v is not None for v in job_durations[condition]) else None,
            "release_failure_rate": sum(not r["release_accepted"] for r in measured) / len(measured) if measured and condition in {"sol_verified_gate", "dialogue_verified_rag", "dialogue_rag_analysis"} else None,
            "missing_answer_rate": sum(r["score"]["failure"] == "missing_or_provider_unavailable" for r in measured) / len(measured) if measured else None})
    unique_latencies = [r["latency_seconds"] for r in captured_calls.values() if r.get("latency_seconds") is not None]
    result.update(expected_question_executions=1280, observed_question_executions=len(rows),
                  scoring_protocol_version=SCORING_VERSION, scoring_implementation_sha256=implementation_hash(),
                  capture_implementation_sha256=fingerprint["implementation_sha256"],
                  assessable_structured_answer_count=sum(r["score"]["failure"] != "missing_or_provider_unavailable" for r in rows),
                  missing_answer_count=sum(r["score"]["failure"] == "missing_or_provider_unavailable" for r in rows),
                  complete=len(rows) == 1280, estimated_job_api_cost_usd=costs,
                  estimated_total_study_cost_usd=sum(r.get("estimated_cost_usd", 0) for r in captured_calls.values()),
                  shared_initial_generation_cost_usd=sum(r.get("estimated_cost_usd", 0) for r in shared_generation.values()),
                  total_input_tokens=sum((r.get("usage") or {}).get("input_tokens", 0) for r in captured_calls.values()),
                  total_output_tokens=sum((r.get("usage") or {}).get("output_tokens", 0) for r in captured_calls.values()),
                  unique_api_requests=len(captured_calls), condition_usage=condition_usage,
                  prose_contradiction_challenge=run_challenge(),
                  latency_median_seconds=float(np.median(unique_latencies)) if unique_latencies else None,
                  latency_p95_seconds=float(np.quantile(unique_latencies, .95)) if unique_latencies else None,
                  benchmark_review=suite["status"], interpretation="Preliminary automatic benchmark results; researcher label review remains pending.")
    destination = root / _new_run_id(); destination.mkdir()
    _write_json(destination / "metrics.json", result); _write_json(destination / "question_scores.json", rows)
    with (destination / "metrics.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["summaries"][0]) if result["summaries"] else ["condition"])
        writer.writeheader(); writer.writerows(result["summaries"])
    lines = ["# Automatic typed-fact evaluation", "", result["interpretation"], "",
             f"Observed {len(rows)}/1280 planned question-condition executions. Unique recorded study API cost including shared initial generation and solver-escalation explanations: ${result['estimated_total_study_cost_usd']:.6f}.", "",
             f"Assessable structured answers: {result['assessable_structured_answer_count']}; missing/unavailable answers: {result['missing_answer_count']}. Failed executions remain in the accuracy denominator.", "",
             "| Condition | Question executions | Typed accuracy | Answer coverage |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {s['condition']} | {s['n_question_executions']} | {s['accuracy']:.3f} | {s['answer_coverage']:.3f} |" for s in result["summaries"] if s["subgroup"] == "all"]
    lines += ["", "Primary tables use repetition zero only. Repetition-subset results and model-level paired intervals are in metrics.json.",
              "These scores measure typed fields and registered checks, not unrestricted prose faithfulness, real-world validity or user comprehension."]
    _write_text(destination / "results.md", "\n".join(lines) + "\n")
    from .study_figures import render_figures
    render_figures(result, destination)
    finalize(destination, sources={"experiment": source_record(experiment / "manifest.json", "json"), **references}, parent=experiment.name)
    return destination
