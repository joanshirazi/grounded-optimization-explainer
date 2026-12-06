from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Protocol

import numpy as np

from .schemas import (
    ClaimAssessment,
    ExplanationStance,
    ReleasedExplanationBundle,
    RetrievalHit,
    RetrievalRecord,
)


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
RRF_CONSTANT = 60
DEFAULT_TOP_K = 8
_TOKEN = re.compile(r"[A-Za-z0-9_]+")


class Embedder(Protocol):
    model_id: str
    revision: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    model_id = EMBEDDING_MODEL
    revision = EMBEDDING_REVISION

    def __init__(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required to build the configured local hybrid index"
            ) from exc
        try:
            # Prefer the pinned local cache so normal replay and chat never depend on network availability.
            self._model = SentenceTransformer(
                self.model_id,
                revision=self.revision,
                device="cpu",
                local_files_only=True,
            )
        except OSError:
            # A first installation may download this exact immutable revision. Later loads use the local branch.
            self._model = SentenceTransformer(self.model_id, revision=self.revision, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        values = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(values, dtype=np.float32)


class DeterministicTestEmbedder:
    """Small dependency-free embedder for tests; production manifests never label it as MiniLM."""

    model_id = "deterministic-test-embedder"
    revision = "1"

    def __init__(self, dimensions: int = 128) -> None:
        self.dimensions = dimensions

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in _TOKEN.findall(text.lower()):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self.dimensions
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                matrix[row, index] += sign
            norm = float(np.linalg.norm(matrix[row]))
            if norm:
                matrix[row] /= norm
        return matrix


class LocalTokenEmbedder(DeterministicTestEmbedder):
    """Offline token similarity. This index does not use a neural model."""

    model_id = "local-token-hash"


def _new_index_embedder() -> Embedder:
    choice = os.environ.get("GROUNDED_EXPLAINER_RETRIEVAL", "minilm")
    if choice == "tokens":
        return LocalTokenEmbedder()
    if choice == "minilm":
        return SentenceTransformerEmbedder()
    raise ValueError("GROUNDED_EXPLAINER_RETRIEVAL must be tokens or minilm")


def _saved_index_embedder(model_id: str | None) -> Embedder:
    if model_id == LocalTokenEmbedder.model_id:
        return LocalTokenEmbedder()
    if model_id == EMBEDDING_MODEL:
        return SentenceTransformerEmbedder()
    raise ValueError(f"No configured retriever for index model {model_id!r}")


def records_from_bundle(
    bundle: ReleasedExplanationBundle,
    claims: list[ClaimAssessment],
    model_sha256: str,
) -> list[RetrievalRecord]:
    catalog = {item.claim_id: item for item in claims}
    records: list[RetrievalRecord] = []
    for unit in bundle.units:
        selected = [catalog[claim_id] for claim_id in unit.claim_ids if claim_id in catalog]
        content_hash = hashlib.sha256(unit.text.encode("utf-8")).hexdigest()
        records.append(
            RetrievalRecord(
                record_id=f"record:{unit.unit_id}",
                run_id=bundle.run_id,
                model_sha256=model_sha256,
                unit_id=unit.unit_id,
                text=unit.text,
                stance=unit.stance,
                claim_ids=list(unit.claim_ids),
                evidence_references=list(unit.evidence_references),
                entity_ids=list(unit.entity_ids),
                claim_types=sorted({item.claim_type for item in selected}),
                status=("verified" if unit.stance == ExplanationStance.FACT else "limitation"),
                content_sha256=content_hash,
            )
        )
    return records


def build_index(
    path: Path,
    records: list[RetrievalRecord],
    embedder: Embedder | None = None,
) -> dict[str, object]:
    if path.exists():
        raise FileExistsError(path)
    selected_embedder = embedder or _new_index_embedder()
    vectors = selected_embedder.encode([item.text for item in records]) if records else np.zeros((0, 0), dtype=np.float32)
    if len(vectors) != len(records):
        raise ValueError("Embedding count does not match retrieval record count")
    connection = sqlite3.connect(path)
    try:
        connection.executescript(
            """
            PRAGMA journal_mode=DELETE;
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE records (
                record_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                model_sha256 TEXT NOT NULL,
                unit_id TEXT NOT NULL,
                text TEXT NOT NULL,
                stance TEXT NOT NULL,
                claim_ids TEXT NOT NULL,
                evidence_references TEXT NOT NULL,
                entity_ids TEXT NOT NULL,
                claim_types TEXT NOT NULL,
                status TEXT NOT NULL,
                content_sha256 TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE records_fts USING fts5(record_id UNINDEXED, text, tokenize='unicode61');
            CREATE TABLE embeddings (
                record_id TEXT PRIMARY KEY,
                dimension INTEGER NOT NULL,
                vector BLOB NOT NULL,
                FOREIGN KEY(record_id) REFERENCES records(record_id)
            );
            """
        )
        metadata = {
            "schema_version": "1",
            "embedding_model": selected_embedder.model_id,
            "embedding_revision": selected_embedder.revision,
            "rrf_constant": str(RRF_CONSTANT),
            "record_count": str(len(records)),
        }
        connection.executemany("INSERT INTO metadata(key, value) VALUES (?, ?)", metadata.items())
        for index, record in enumerate(records):
            payload = record.model_dump(mode="json")
            connection.execute(
                "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.record_id,
                    record.run_id,
                    record.model_sha256,
                    record.unit_id,
                    record.text,
                    record.stance.value,
                    json.dumps(payload["claim_ids"], sort_keys=True),
                    json.dumps(payload["evidence_references"], sort_keys=True),
                    json.dumps(payload["entity_ids"], sort_keys=True),
                    json.dumps(payload["claim_types"], sort_keys=True),
                    record.status,
                    record.content_sha256,
                ),
            )
            connection.execute("INSERT INTO records_fts(record_id, text) VALUES (?, ?)", (record.record_id, record.text))
            vector = np.asarray(vectors[index], dtype=np.float32)
            connection.execute(
                "INSERT INTO embeddings(record_id, dimension, vector) VALUES (?, ?, ?)",
                (record.record_id, int(vector.size), vector.tobytes()),
            )
        connection.commit()
    finally:
        connection.close()
    return {
        "embedding_model": selected_embedder.model_id,
        "embedding_revision": selected_embedder.revision,
        "record_count": len(records),
        "rrf_constant": RRF_CONSTANT,
    }


def _fts_query(question: str) -> str:
    tokens = _TOKEN.findall(question.lower())
    return " OR ".join(f'"{token}"' for token in tokens)


def search_index(
    path: Path,
    question: str,
    *,
    run_id: str,
    model_sha256: str,
    top_k: int = DEFAULT_TOP_K,
    embedder: Embedder | None = None,
    statuses: tuple[str, ...] = ("verified", "limitation"),
    entity_ids: tuple[str, ...] = (),
    claim_types: tuple[str, ...] = (),
) -> list[RetrievalHit]:
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        stored = dict(connection.execute("SELECT key, value FROM metadata").fetchall())
        selected_embedder = embedder or _saved_index_embedder(stored.get("embedding_model"))
        if stored.get("embedding_model") != selected_embedder.model_id or stored.get("embedding_revision") != selected_embedder.revision:
            raise ValueError("Query embedder does not match the immutable index metadata")
        placeholders = ",".join("?" for _ in statuses)
        params = [run_id, model_sha256, *statuses]
        candidates = connection.execute(
            f"SELECT * FROM records WHERE run_id = ? AND model_sha256 = ? AND status IN ({placeholders})",
            params,
        ).fetchall()
        if entity_ids:
            required_entities = set(entity_ids)
            candidates = [
                row for row in candidates if required_entities.intersection(json.loads(row["entity_ids"]))
            ]
        if claim_types:
            required_types = set(claim_types)
            candidates = [
                row for row in candidates if required_types.intersection(json.loads(row["claim_types"]))
            ]
        if not candidates:
            return []
        candidate_ids = {row["record_id"] for row in candidates}

        keyword_rank: dict[str, int] = {}
        query = _fts_query(question)
        if query:
            rows = connection.execute(
                f"""
                SELECT r.record_id, bm25(records_fts) AS score
                FROM records_fts
                JOIN records r ON r.record_id = records_fts.record_id
                WHERE records_fts MATCH ? AND r.run_id = ? AND r.model_sha256 = ?
                  AND r.status IN ({placeholders})
                ORDER BY score ASC, r.record_id ASC
                """,
                [query, run_id, model_sha256, *statuses],
            ).fetchall()
            filtered_rows = [row for row in rows if row["record_id"] in candidate_ids]
            keyword_rank = {row["record_id"]: rank for rank, row in enumerate(filtered_rows, start=1)}

        query_vector = np.asarray(selected_embedder.encode([question])[0], dtype=np.float32)
        semantic_values: list[tuple[str, float]] = []
        for row in connection.execute("SELECT record_id, dimension, vector FROM embeddings").fetchall():
            if row["record_id"] not in candidate_ids:
                continue
            vector = np.frombuffer(row["vector"], dtype=np.float32, count=row["dimension"])
            if vector.size != query_vector.size:
                raise ValueError("Stored embedding dimension does not match query embedding")
            denominator = float(np.linalg.norm(vector) * np.linalg.norm(query_vector))
            score = float(np.dot(vector, query_vector) / denominator) if denominator else 0.0
            semantic_values.append((row["record_id"], score))
        semantic_values.sort(key=lambda item: (-item[1], item[0]))
        semantic_rank = {record_id: rank for rank, (record_id, _) in enumerate(semantic_values, start=1)}

        hits: list[RetrievalHit] = []
        for record_id in candidate_ids:
            lexical = keyword_rank.get(record_id)
            semantic = semantic_rank.get(record_id)
            score = 0.0
            if lexical is not None:
                score += 1.0 / (RRF_CONSTANT + lexical)
            if semantic is not None:
                score += 1.0 / (RRF_CONSTANT + semantic)
            hits.append(
                RetrievalHit(
                    record_id=record_id,
                    rank=0,
                    fused_score=score,
                    keyword_rank=lexical,
                    semantic_rank=semantic,
                )
            )
        hits.sort(key=lambda item: (-item.fused_score, item.record_id))
        selected = hits[:top_k]
        return [item.model_copy(update={"rank": rank}) for rank, item in enumerate(selected, start=1)]
    finally:
        connection.close()


def load_records(path: Path, record_ids: list[str]) -> list[RetrievalRecord]:
    if not record_ids:
        return []
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        placeholders = ",".join("?" for _ in record_ids)
        rows = connection.execute(
            f"SELECT * FROM records WHERE record_id IN ({placeholders})",
            record_ids,
        ).fetchall()
        by_id = {row["record_id"]: row for row in rows}
        output: list[RetrievalRecord] = []
        for record_id in record_ids:
            row = by_id.get(record_id)
            if row is None:
                raise ValueError(f"Retrieval record is missing: {record_id}")
            output.append(
                RetrievalRecord(
                    record_id=row["record_id"],
                    run_id=row["run_id"],
                    model_sha256=row["model_sha256"],
                    unit_id=row["unit_id"],
                    text=row["text"],
                    stance=row["stance"],
                    claim_ids=json.loads(row["claim_ids"]),
                    evidence_references=json.loads(row["evidence_references"]),
                    entity_ids=json.loads(row["entity_ids"]),
                    claim_types=json.loads(row["claim_types"]),
                    status=row["status"],
                    content_sha256=row["content_sha256"],
                )
            )
        return output
    finally:
        connection.close()
