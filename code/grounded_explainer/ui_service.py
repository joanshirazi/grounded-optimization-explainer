"""Canonical uploads and persistent idempotency for the local UI."""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from .pipeline import DEFAULT_RUNS_ROOT

PROJECT = DEFAULT_RUNS_ROOT.parent


def analysis_label(directory: Path) -> str:
    import json
    try:
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        evidence = json.loads((directory / 'evidence.json').read_text(encoding='utf-8'))
        solver = json.loads((directory / 'solver_result.json').read_text(encoding='utf-8'))
        title = evidence['metadata']['model'].get('title') or Path(manifest['source_inputs']['model']['path']).name
        return f"{title} · {solver.get('model_class', 'LP')} · {solver['termination']} · {manifest['created_at_utc'][:16]} · {directory.name}"
    except (OSError, ValueError, KeyError):
        return directory.name + ' · unavailable summary'


def session_tips(root_id: str, runs_root=DEFAULT_RUNS_ROOT):
    """Inventory only: no provider calls, model loading or record writes."""
    import json
    contexts = {}
    for path in runs_root.glob('*/session_context.json'):
        try:
            context = json.loads(path.read_text(encoding='utf-8'))
            if context['root_analysis_run_id'] == root_id and (path.parent / 'manifest.json').is_file():
                contexts[path.parent.name] = context
        except (OSError, ValueError, KeyError):
            continue
    previous = {c.get('previous_turn_id') for c in contexts.values()}
    return sorted((name for name in contexts if name not in previous), reverse=True)


def store_upload(data: bytes, name: str, root: Path | None = None) -> Path:
    suffix = Path(name).suffix.casefold()
    if suffix not in {".lp", ".mps", ".yaml", ".yml", ".json"} or len(data) > 10 * 1024 * 1024:
        raise ValueError("Only LP/MPS/YAML/JSON inputs up to 10 MB are admitted")
    digest = hashlib.sha256(data).hexdigest()
    destination = (root or PROJECT / "inputs") / digest / ("input" + suffix)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != data:
            raise ValueError("Canonical input digest collision")
    else:
        with destination.open("xb") as stream:
            stream.write(data)
    return destination


def execute_once(token: str, action, database: Path | None = None) -> Path:
    database = database or PROJECT / "code/.state/ui_operations.sqlite"
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database, timeout=15) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS operations (token TEXT PRIMARY KEY, state TEXT, result TEXT)")
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT state, result FROM operations WHERE token=?", (token,)).fetchone()
        if row:
            if row[0] == "complete":
                return Path(row[1])
            raise RuntimeError("This submission is already running or failed; make an explicit new submission to retry.")
        connection.execute("INSERT INTO operations VALUES (?, 'running', NULL)", (token,))
    try:
        result = Path(action())
    except BaseException:
        with sqlite3.connect(database) as connection:
            connection.execute("UPDATE operations SET state='failed' WHERE token=?", (token,))
        raise
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE operations SET state='complete', result=? WHERE token=?", (str(result), token))
    return result
