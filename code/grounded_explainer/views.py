"""Explicit, local explanation upgrades; never edit or re-solve a historical run."""
from datetime import UTC, datetime
from pathlib import Path
from . import __version__
from .claims import build_claims
from .generation import create_atomic_explanations
from .pipeline import (_read_json, _write_json, _write_text, _new_run_id, _artifact, _schema_catalog,
                       _git_revision, _dependencies, verify_run, resolve_run)
from .planning import deterministic_plan, GLOSSARY
from .reporting import render_report, render_released_explanations
from .retrieval import build_index, records_from_bundle
from .schemas import ModelSnapshot, SolverResult, EvidenceBundle, RunManifest, QuestionsDocument, ProviderRecord


def prepare_analysis_view(path: Path, *, runs_root=None, embedder=None):
    root, source = resolve_run(path, runs_root)
    verify_run(source, root)
    manifest = _read_json(source / 'manifest.json', RunManifest)
    if manifest.run_kind != 'analysis' or manifest.schema_version != 2:
        raise ValueError('This historical format requires a new explicit analysis; no compatible version-2 snapshot is available.')
    snapshot = _read_json(source / 'model_snapshot.json', ModelSnapshot)
    solver = _read_json(source / 'solver_result.json', SolverResult)
    evidence = _read_json(source / 'evidence.json', EvidenceBundle)
    questions = _read_json(source / 'questions.json', QuestionsDocument) if (source / 'questions.json').is_file() else None
    identifier = _new_run_id()
    destination = root / identifier
    destination.mkdir(exist_ok=False)
    evidence = evidence.model_copy(update={'run_id': identifier})
    claims = build_claims(identifier, snapshot, solver, evidence, questions)
    plan = deterministic_plan(claims)
    bundle, _, _ = create_atomic_explanations(claims, snapshot, evidence.metadata, identifier, 'deterministic')
    objects = {'model_snapshot.json': snapshot, 'solver_result.json': solver, 'evidence.json': evidence,
               'claim_assessments.json': [c.model_dump(mode='json') for c in claims], 'explanation_plan.json': plan,
               'atomic_explanations.json': bundle, 'glossary.json': GLOSSARY, 'schemas.json': _schema_catalog(),
               'derived_reference.json': {'parent_run_id': manifest.run_id, 'parent_manifest_sha256': _artifact(source / 'manifest.json').sha256,
                                          'parent_evidence_sha256': _artifact(source / 'evidence.json').sha256,
                                          'operation': 'local explanation preparation; no solver or paid provider called'}}
    if questions:
        objects['questions.json'] = questions
    if evidence.external_comparison:
        objects['external_comparison.json'] = evidence.external_comparison
    records = records_from_bundle(bundle, claims, snapshot.source.sha256)
    objects['retrieval_records.json'] = [r.model_dump(mode='json') for r in records]
    for name, value in objects.items():
        _write_json(destination / name, value)
    info = build_index(destination / 'retrieval.sqlite', records, embedder)
    _write_json(destination / 'retrieval_index.json', {'built': True, **info})
    _write_text(destination / 'report.md', render_released_explanations(bundle) + '\n' + render_report(identifier, snapshot, evidence.metadata, claims, plan))
    saved = RunManifest(run_id=identifier, created_at_utc=datetime.now(UTC).isoformat(), tool_version=__version__,
                        python_version=manifest.python_version, code_revision=_git_revision(), run_kind='analysis', parent_run_id=manifest.run_id,
                        source_inputs=manifest.source_inputs, solver_options=manifest.solver_options,
                        provider=ProviderRecord(requested_provider='none', used_provider='deterministic'), models=manifest.models,
                        dependencies=_dependencies(), artifacts={p.name: _artifact(p) for p in destination.iterdir() if p.is_file()})
    _write_json(destination / 'manifest.json', saved)
    return destination
