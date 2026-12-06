from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .claims import build_claims, build_claims_legacy
from .evidence import analysis_baseline, audit_supplied_solution, compare_external_results, selected_audit
from .generation import GENERATION_MODEL, create_atomic_explanations, validate_atomic_units
from .llm_runtime import CHAT_MODEL, LLMConfig, load_config
from .model_io import (
    InputValidationError,
    load_external_results,
    load_metadata_document,
    load_model,
    load_questions,
    load_validation_document,
    resolve_metadata,
    sha256_file,
    source_record,
    try_resolve_identifier,
)
from .planning import GLOSSARY, deterministic_plan, validate_plan
from .reporting import render_released_explanations, render_report, render_report_legacy
from .retrieval import EMBEDDING_MODEL, EMBEDDING_REVISION, Embedder, build_index, records_from_bundle
from .schemas import (
    ArtifactRecord,
    AtomicExplanationDocument,
    ClaimAssessment,
    EvidenceBundle,
    ExplanationPlan,
    ExternalComparison,
    ModelSnapshot,
    QuestionType,
    QuestionsDocument,
    ReleasedExplanationBundle,
    RetrievalRecord,
    RunManifest,
    SolverOptions,
    SolverResult,
)
from .solver import analyze_infeasibility, analyze_why_not_value, analyze_why_value, solve_model
from .validation import evaluate_validation


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_ROOT = PROJECT_ROOT / "runs"


def _json_bytes(value: Any) -> bytes:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    with path.open("xb") as handle:
        handle.write(_json_bytes(value))


def _write_text(path: Path, value: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(value)


def _artifact(path: Path) -> ArtifactRecord:
    return ArtifactRecord(sha256=sha256_file(path), size_bytes=path.stat().st_size)


def _git_revision() -> str:
    try:
        head = subprocess.run(
            ["git", "-c", f"safe.directory={PROJECT_ROOT.as_posix()}", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-c", f"safe.directory={PROJECT_ROOT.as_posix()}", "status", "--porcelain"],
            cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        return f"{head}+dirty" if dirty else head
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _dependencies() -> dict[str, str]:
    names = ["highspy", "numpy", "pydantic", "PyYAML", "openai", "sentence-transformers", "scipy", "streamlit"]
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    return versions


def _schema_catalog() -> dict[str, Any]:
    from .schemas import (
        AtomicExplanationDocument,
        ExplanationDraftDocument,
        ChatAnswer,
        ChatRoute,
        ClaimAssessment,
        EvidenceBundle,
        ExplanationPlan,
        ExternalResults,
        MetadataDocument,
        ModelSnapshot,
        QuestionsDocument,
        ReleasedExplanationBundle,
        RetrievalRecord,
        RunManifest,
        ValidationDocument,
    )

    models = [
        MetadataDocument,
        ValidationDocument,
        ExternalResults,
        QuestionsDocument,
        ModelSnapshot,
        EvidenceBundle,
        ClaimAssessment,
        ExplanationPlan,
        AtomicExplanationDocument,
        ExplanationDraftDocument,
        ReleasedExplanationBundle,
        RetrievalRecord,
        ChatAnswer,
        ChatRoute,
        RunManifest,
    ]
    return {
        "schema_version": 2,
        "generated_from": "grounded_explainer.schemas Pydantic models",
        "schemas": {model.__name__: model.model_json_schema() for model in models},
    }


def _new_run_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{timestamp}_{uuid.uuid4().hex[:8]}"


def _counterfactuals(snapshot, options, result, audit, questions, *, supplied=False):
    analyses = []
    if questions is None:
        return analyses
    for question in questions.questions:
        if question.type not in {QuestionType.WHY_VALUE, QuestionType.WHY_NOT_VALUE}:
            continue
        variable_id, _ = try_resolve_identifier(question.entity or "", snapshot.variables)
        if variable_id is None:
            continue
        if question.type == QuestionType.WHY_VALUE:
            analyses.append(analyze_why_value(snapshot, options, result, audit, question.id, variable_id))
        else:
            analyses.append(
                analyze_why_not_value(
                    snapshot,
                    options,
                    result,
                    audit,
                    question.id,
                    variable_id,
                    float(question.target_value),
                    allow_improvement=supplied and result.solution_kind == "incumbent",
                )
            )
    return analyses


def run_pipeline(
    *,
    model_path: Path,
    metadata_path: Path | None = None,
    validation_path: Path | None = None,
    external_results_path: Path | None = None,
    questions_path: Path | None = None,
    audience: str = "practitioner",
    mode: str | None = None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    runs_root: Path | None = None,
    solver_options: SolverOptions | None = None,
    build_retrieval_index: bool = False,
    embedder: Embedder | None = None,
    llm_config: LLMConfig | None = None,
) -> Path:
    if audience != "practitioner":
        raise InputValidationError("Version 2 supports only the practitioner audience")
    selected_mode = mode or ("ai" if llm_provider == "openai" else "deterministic")
    if selected_mode not in {"ai", "deterministic"}:
        raise InputValidationError("Mode must be ai or deterministic")
    if llm_provider not in {None, "none", "openai"}:
        raise InputValidationError("LLM provider must be none or openai")
    config = llm_config or load_config()
    if llm_model is not None:
        config = config.model_copy(update={"generation_model": llm_model})
    config.check_capabilities()

    snapshot = load_model(model_path)
    metadata_document = load_metadata_document(metadata_path) if metadata_path else None
    metadata = resolve_metadata(metadata_document, snapshot)
    validation_document = load_validation_document(validation_path) if validation_path else None
    external = load_external_results(external_results_path) if external_results_path else None
    questions = load_questions(questions_path) if questions_path else None

    root = (runs_root or DEFAULT_RUNS_ROOT).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_id = _new_run_id()
    run_dir = root / run_id
    run_dir.mkdir(exist_ok=False)
    options = solver_options or SolverOptions()
    solver_log = run_dir / "solver.log"
    solver_log.touch(exist_ok=False)

    solver_result, numerical_audit = solve_model(snapshot, options, log_path=solver_log)
    conflict = analyze_infeasibility(snapshot, options, solver_result.termination)
    comparison = compare_external_results(
        external, snapshot, numerical_audit, options, independent_result=solver_result
    ) if external else None
    supplied = audit_supplied_solution(external, snapshot, solver_result, numerical_audit) if external else None
    evidence = EvidenceBundle(
        run_id=run_id,
        model_sha256=snapshot.source.sha256,
        metadata=metadata,
        numerical_audit=selected_audit(supplied, numerical_audit),
        conflict_analysis=conflict,
        external_comparison=comparison,
        supplied_solution=supplied,
        independent_audit=numerical_audit if supplied else None,
    )
    baseline = analysis_baseline(solver_result, evidence)
    evidence.validation_assessments = evaluate_validation(
        validation_document, snapshot, baseline, evidence.numerical_audit, options,
        attributable_termination=supplied.reported.termination if supplied else None,
    )
    evidence.counterfactual_analyses = _counterfactuals(
        snapshot, options, baseline, evidence.numerical_audit, questions, supplied=supplied is not None
    )
    claims = build_claims(run_id, snapshot, solver_result, evidence, questions)
    plan = deterministic_plan(claims)
    validate_plan(plan, claims, run_id)
    released, provider_record, llm_record = create_atomic_explanations(
        claims, snapshot, metadata, run_id, selected_mode, config.generation_model, config=config
    )
    report = render_released_explanations(released) + "\n" + render_report(run_id, snapshot, metadata, claims, plan)

    _write_json(run_dir / "model_snapshot.json", snapshot)
    _write_json(run_dir / "llm_config.json", config)
    _write_json(run_dir / "solver_result.json", solver_result)
    _write_json(run_dir / "evidence.json", evidence)
    if comparison is not None:
        _write_json(run_dir / "external_comparison.json", comparison)
    if validation_document is not None:
        _write_json(run_dir / "validation.json", validation_document)
    if questions is not None:
        _write_json(run_dir / "questions.json", questions)
    _write_json(run_dir / "claim_assessments.json", [item.model_dump(mode="json") for item in claims])
    _write_json(run_dir / "explanation_plan.json", plan)
    _write_json(run_dir / "atomic_explanations.json", released)
    records = records_from_bundle(released, claims, snapshot.source.sha256)
    _write_json(run_dir / "retrieval_records.json", [item.model_dump(mode="json") for item in records])
    retrieval_info: dict[str, Any] = {"built": False, "reason": "index construction was not requested"}
    if build_retrieval_index:
        retrieval_info = {"built": True, **build_index(run_dir / "retrieval.sqlite", records, embedder)}
    _write_json(run_dir / "retrieval_index.json", retrieval_info)
    _write_json(run_dir / "glossary.json", GLOSSARY)
    _write_json(run_dir / "schemas.json", _schema_catalog())
    _write_text(run_dir / "report.md", report)
    if llm_record is not None:
        _write_json(run_dir / "llm_interaction.json", llm_record)

    source_inputs = {"model": snapshot.source}
    optional_sources = {
        "metadata": metadata_path,
        "validation": validation_path,
        "external_results": external_results_path,
        "questions": questions_path,
    }
    for name, path in optional_sources.items():
        if path is not None:
            source_inputs[name] = source_record(path, path.suffix.lower().lstrip("."))
    artifacts = {
        path.name: _artifact(path)
        for path in sorted(run_dir.iterdir())
        if path.is_file() and path.name != "manifest.json"
    }
    manifest = RunManifest(
        run_id=run_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        tool_version=__version__,
        python_version=platform.python_version(),
        code_revision=_git_revision(),
        run_kind="analysis",
        source_inputs=source_inputs,
        solver_options=options,
        provider=provider_record,
        models={
            "generation": config.generation_model,
            "chat": config.chat_model,
            "embedding": str(retrieval_info.get("embedding_model", "none")),
            "embedding_revision": str(retrieval_info.get("embedding_revision", "none")),
        },
        dependencies=_dependencies(),
        artifacts=artifacts,
    )
    _write_json(run_dir / "manifest.json", manifest)
    return run_dir


def _read_json(path: Path, model_type: Any | None = None) -> Any:
    value = json.loads(path.read_text(encoding="utf-8"))
    return model_type.model_validate(value) if model_type else value


def _resolve_pointer(document: Any, pointer: str) -> Any:
    if pointer in {"", "/"}:
        return document
    current = document
    for raw_token in pointer.lstrip("/").split("/"):
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            current = current[int(token)]
        elif isinstance(current, dict):
            current = current[token]
        else:
            raise KeyError(pointer)
    return current


def _validate_evidence_references(run_dir: Path, claims: list[ClaimAssessment]) -> None:
    cache: dict[str, Any] = {}
    for claim in claims:
        if not claim.evidence_references:
            raise ValueError(f"Claim has no evidence references: {claim.claim_id}")
        for reference in claim.evidence_references:
            filename, separator, pointer = reference.partition("#")
            if not separator:
                raise ValueError(f"Malformed evidence reference in {claim.claim_id}: {reference}")
            if filename not in cache:
                path = run_dir / filename
                if not path.is_file():
                    raise ValueError(f"Missing evidence file for {claim.claim_id}: {filename}")
                cache[filename] = json.loads(path.read_text(encoding="utf-8"))
            try:
                _resolve_pointer(cache[filename], pointer)
            except (KeyError, IndexError, ValueError) as exc:
                raise ValueError(f"Broken evidence reference in {claim.claim_id}: {reference}") from exc


def resolve_run(run_path: Path, runs_root: Path | None = None) -> tuple[Path, Path]:
    root = (runs_root or DEFAULT_RUNS_ROOT).resolve()
    if run_path.is_absolute():
        candidate = run_path
    elif run_path.parts and run_path.parts[0].lower() == "runs":
        candidate = PROJECT_ROOT / run_path
    else:
        candidate = root / run_path
    run_dir = candidate.resolve()
    if not run_dir.is_relative_to(root):
        raise ValueError(f"Run must be located under {root}")
    return root, run_dir


def verify_run(run_path: Path, runs_root: Path | None = None) -> dict[str, Any]:
    root, run_dir = resolve_run(run_path, runs_root)
    manifest = _read_json(run_dir / "manifest.json", RunManifest)
    historical = tuple(int(x) for x in manifest.tool_version.split('.')[:2]) < (0, 5)
    claim_builder = build_claims_legacy if historical else build_claims
    if manifest.run_id != run_dir.name:
        raise ValueError("Manifest run ID does not match the directory name")
    for filename, recorded in manifest.artifacts.items():
        path = run_dir / filename
        if not path.is_file() or _artifact(path) != recorded:
            raise ValueError(f"Artifact hash or size mismatch: {filename}")
    recorded_names = set(manifest.artifacts)
    actual_names = {path.name for path in run_dir.iterdir() if path.is_file() and path.name != "manifest.json"}
    if actual_names != recorded_names:
        raise ValueError("Run contains unrecorded artifacts or omits recorded artifacts")
    for name, recorded in manifest.source_inputs.items():
        path = Path(recorded.path)
        if not path.is_file() or sha256_file(path) != recorded.sha256:
            raise ValueError(f"Source input hash mismatch or unavailable: {name}")

    if manifest.run_kind == "evaluation":
        return {"run_id": manifest.run_id, "artifact_count": len(manifest.artifacts),
                "verified": True, "verification_mode": "evaluation-integrity"}

    if manifest.tool_version in {"0.2.0", "0.3.0"}:
        # Never retroactively attribute current schemas or rules to historical executions.
        if (run_dir / "claim_assessments.json").is_file():
            historical = [ClaimAssessment.model_validate(c) for c in _read_json(run_dir / "claim_assessments.json")]
            _validate_evidence_references(run_dir, historical)
        if manifest.run_kind == "chat":
            reference = _read_json(run_dir / "parent_reference.json")
            parent_dir = root / manifest.parent_run_id
            for name in ("manifest", "evidence"):
                if _artifact(parent_dir / f"{name}.json").sha256 != reference.get(f"parent_{name}_sha256"):
                    raise ValueError("Historical chat parent hash mismatch")
        return {"run_id": manifest.run_id, "verified": True,
                "verification_mode": "legacy-v2-integrity-and-references", "artifact_count": len(manifest.artifacts)}

    if manifest.run_kind == "chat":
        if not manifest.parent_run_id:
            raise ValueError("Chat run does not identify its parent analysis run")
        parent_dir = root / manifest.parent_run_id
        reference = _read_json(run_dir / "parent_reference.json")
        if reference.get("parent_run_id") != manifest.parent_run_id:
            raise ValueError("Chat parent reference does not match the manifest")
        if not (parent_dir / "manifest.json").is_file():
            raise ValueError("Chat parent run is unavailable")
        if _artifact(parent_dir / "manifest.json").sha256 != reference.get("parent_manifest_sha256"):
            raise ValueError("Chat parent manifest hash mismatch")
        if _artifact(parent_dir / "evidence.json").sha256 != reference.get("parent_evidence_sha256"):
            raise ValueError("Chat parent evidence hash mismatch")
        from .schemas import ChatAnswer

        answer = _read_json(run_dir / "chat_answer.json", ChatAnswer)
        if answer.parent_run_id != manifest.parent_run_id:
            raise ValueError("Chat answer parent ID mismatch")
        if (run_dir / "session_context.json").is_file():
            context = _read_json(run_dir / "session_context.json")
            root_manifest = root / context["root_analysis_run_id"] / "manifest.json"
            if _artifact(root_manifest).sha256 != context["root_manifest_sha256"]:
                raise ValueError("Conversation root hash mismatch")
            if context.get("previous_turn_id") and _artifact(root / context["previous_turn_id"] / "manifest.json").sha256 != context["previous_manifest_sha256"]:
                raise ValueError("Conversation previous-turn hash mismatch")
        if (run_dir / "llm_config.json").is_file():
            selected_id = reference.get("selected_evidence_run_id")
            selected_dir = run_dir if selected_id == manifest.run_id else parent_dir
            if selected_id not in {manifest.run_id, manifest.parent_run_id}:
                raise ValueError("Chat selected evidence is outside its permitted parent/child scope")
            catalog = [ClaimAssessment.model_validate(item)
                       for item in _read_json(selected_dir / "claim_assessments.json")]
            _validate_evidence_references(selected_dir, catalog)
            if selected_dir == run_dir:
                child_snapshot = _read_json(run_dir / "model_snapshot.json", ModelSnapshot)
                child_result = _read_json(run_dir / "solver_result.json", SolverResult)
                child_evidence = _read_json(run_dir / "evidence.json", EvidenceBundle)
                child_questions = _read_json(run_dir / "questions.json", QuestionsDocument)
                reproduced = claim_builder(manifest.run_id, child_snapshot, child_result, child_evidence, child_questions)
                if reproduced != catalog:
                    raise ValueError("Chat counterfactual claims could not be reproduced")
            from .retrieval import load_records
            retrieved = load_records(selected_dir / "retrieval.sqlite", answer.retrieved_record_ids)
            allowed_ids = {claim_id for item in retrieved for claim_id in item.claim_ids}
            allowed_claims = [item for item in catalog if item.claim_id in allowed_ids]
            accepted, decisions = validate_atomic_units(
                AtomicExplanationDocument(audience="practitioner", units=answer.explanation_units),
                allowed_claims, selected_id,
                gate_version=_read_json(run_dir / "llm_interaction.json").get("answer", {}).get("release_gate_version", "atomic-gate/3.0.0"),
            )
            if accepted != answer.explanation_units or any(not item.accepted for item in decisions):
                raise ValueError("Chat answer cites invalid or nonretrieved evidence")
        return {
            "run_id": manifest.run_id,
            "parent_run_id": manifest.parent_run_id,
            "artifact_count": len(manifest.artifacts),
            "released_unit_count": len(answer.explanation_units),
            "verified": True,
            "verification_mode": (
                "chat-replay-and-retrieval-gate" if (run_dir / "llm_config.json").is_file()
                else "chat-integrity-and-parent-hashes"
            ),
        }

    snapshot = _read_json(run_dir / "model_snapshot.json", ModelSnapshot)
    solver_result = _read_json(run_dir / "solver_result.json", SolverResult)
    evidence = _read_json(run_dir / "evidence.json", EvidenceBundle)
    if (run_dir / 'derived_reference.json').is_file():
        reference = _read_json(run_dir / 'derived_reference.json')
        if reference['parent_run_id'] != manifest.parent_run_id or manifest.parent_run_id == manifest.run_id:
            raise ValueError('Derived explanation parent mismatch')
        parent = root / manifest.parent_run_id
        if (_artifact(parent / 'manifest.json').sha256 != reference['parent_manifest_sha256'] or
            _artifact(parent / 'evidence.json').sha256 != reference['parent_evidence_sha256']):
            raise ValueError('Derived explanation parent hash mismatch')
        if snapshot != _read_json(parent / 'model_snapshot.json', ModelSnapshot) or solver_result != _read_json(parent / 'solver_result.json', SolverResult):
            raise ValueError('Derived view altered the recorded mathematical input or solver result')
        prior = _read_json(parent / 'evidence.json', EvidenceBundle).model_copy(update={'run_id': manifest.run_id})
        if prior != evidence:
            raise ValueError('Derived view altered recorded numerical evidence')
    saved_claims = [ClaimAssessment.model_validate(item) for item in _read_json(run_dir / "claim_assessments.json")]
    if manifest.source_inputs.get("model") != snapshot.source:
        raise ValueError("Manifest/model provenance mismatch")
    if evidence.run_id != manifest.run_id or any(item.run_id != manifest.run_id for item in saved_claims):
        raise ValueError("Mismatched run identifier in evidence or claims")
    if evidence.model_sha256 != snapshot.source.sha256:
        raise ValueError("Evidence/model hash mismatch")
    _validate_evidence_references(run_dir, saved_claims)

    if manifest.schema_version == 1:
        return {
            "run_id": manifest.run_id,
            "artifact_count": len(manifest.artifacts),
            "claim_count": len(saved_claims),
            "verified": True,
            "verification_mode": "legacy-integrity-and-references",
        }

    if _read_json(run_dir / "glossary.json") != GLOSSARY:
        raise ValueError("Recorded glossary does not match the renderer glossary")
    if tuple(int(x) for x in manifest.tool_version.split('.')[:2]) >= (0, 6) and _read_json(run_dir / "schemas.json") != _schema_catalog():
        raise ValueError("Recorded JSON Schemas do not match the current Pydantic models")
    if evidence.supplied_solution is not None:
        supplied = evidence.supplied_solution
        external_source = manifest.source_inputs.get("external_results")
        if not external_source or load_external_results(Path(external_source.path)) != supplied.reported:
            raise ValueError("Supplied-solution provenance mismatch")
        if evidence.independent_audit is None:
            raise ValueError("Independent comparison audit unavailable")
        recomputed = audit_supplied_solution(supplied.reported, snapshot, solver_result, evidence.independent_audit)
        if recomputed != supplied or selected_audit(recomputed, evidence.independent_audit) != evidence.numerical_audit:
            raise ValueError("Supplied-solution audit or selected baseline could not be reproduced")
    questions = _read_json(run_dir / "questions.json", QuestionsDocument) if (run_dir / "questions.json").is_file() else None
    reproduced = claim_builder(manifest.run_id, snapshot, solver_result, evidence, questions)
    if _json_bytes([item.model_dump(mode="json") for item in reproduced]) != _json_bytes(
        [item.model_dump(mode="json") for item in saved_claims]
    ):
        raise ValueError("Claim assessments could not be reproduced from the recorded evidence")
    plan = _read_json(run_dir / "explanation_plan.json", ExplanationPlan)
    validate_plan(plan, reproduced, manifest.run_id)
    released = _read_json(run_dir / "atomic_explanations.json", ReleasedExplanationBundle)
    accepted, decisions = validate_atomic_units(
        AtomicExplanationDocument(audience="practitioner", units=released.units), reproduced, manifest.run_id,
        gate_version=released.release_gate_version,
    )
    if accepted != released.units or any(not item.accepted for item in decisions):
        raise ValueError("Released explanation units no longer pass the deterministic release gate")
    records = records_from_bundle(released, reproduced, snapshot.source.sha256)
    saved_records = [RetrievalRecord.model_validate(item) for item in _read_json(run_dir / "retrieval_records.json")]
    if records != saved_records:
        raise ValueError("Retrieval records could not be reproduced from released explanations")
    reproduced_report = render_released_explanations(released) + "\n" + (render_report_legacy if historical else render_report)(
        manifest.run_id, snapshot, evidence.metadata, reproduced, plan
    )
    if reproduced_report != (run_dir / "report.md").read_text(encoding="utf-8"):
        raise ValueError("Report could not be reproduced from the recorded claims and released units")
    return {
        "run_id": manifest.run_id,
        "artifact_count": len(manifest.artifacts),
        "claim_count": len(saved_claims),
        "released_unit_count": len(released.units),
        "verified": True,
        "verification_mode": "v2-replay",
    }
