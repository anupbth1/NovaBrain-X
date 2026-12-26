"""SQLite-backed external memory with provenance, contradictions and scores.

The store is completely separate from model weights and from any LM: it can be
searched, tested, replaced and persisted on its own.  A replaceable backend
only has to implement the :class:`MemoryBackend` protocol.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .embedding import HashedNgramEmbedder, lexical_coverage


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class MemoryRecord:
    id: str
    text: str
    source: str = "user"
    source_type: str = "user"
    timestamp: str = field(default_factory=utc_now)
    confidence: float = 1.0
    verified: bool = False
    subject: str | None = None
    relation: str | None = None
    object: str | None = None
    contradiction_flag: bool = False
    contradiction_group: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "source": self.source,
            "source_type": self.source_type,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "verified": self.verified,
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "contradiction_flag": self.contradiction_flag,
            "contradiction_group": self.contradiction_group,
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class SearchHit:
    record: MemoryRecord
    score: float
    lexical_overlap: float = 0.0

    @property
    def id(self) -> str:
        return self.record.id

    @property
    def text(self) -> str:
        return self.record.text

    @property
    def contradiction_flag(self) -> bool:
        return self.record.contradiction_flag

    def to_dict(self) -> dict[str, Any]:
        return {
            "record": self.record.to_dict(),
            "score": float(self.score),
            "lexical_overlap": float(self.lexical_overlap),
        }


@runtime_checkable
class MemoryBackend(Protocol):
    def add(self, text: str, **kwargs: Any) -> MemoryRecord: ...
    def get(self, record_id: str) -> MemoryRecord | None: ...
    def update(self, record_id: str, **kwargs: Any) -> MemoryRecord: ...
    def delete(self, record_id: str) -> bool: ...
    def search(self, query: str, top_k: int = 5, **kwargs: Any) -> list[SearchHit]: ...
    def count(self) -> int: ...


_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_records (
    id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    subject TEXT,
    relation TEXT,
    object TEXT,
    source TEXT NOT NULL,
    source_type TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    confidence REAL NOT NULL,
    verified INTEGER NOT NULL DEFAULT 0,
    contradiction_flag INTEGER NOT NULL DEFAULT 0,
    contradiction_group TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    embedding BLOB NOT NULL,
    embedding_dim INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mem_subject_relation ON memory_records(subject, relation);
CREATE INDEX IF NOT EXISTS idx_mem_contradiction_group ON memory_records(contradiction_group);
"""


class SQLiteMemoryStore:
    """Persistent external memory.

    Args:
        path: SQLite file path, or ``":memory:"`` for an ephemeral store.
        embedding_dim: hashed n-gram vector dimension.
    """

    def __init__(self, path: str | Path = ":memory:", embedding_dim: int = 128):
        self.path = str(path) if str(path) == ":memory:" else str(Path(path))
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.embedding_dim = int(embedding_dim)
        self.embedder = HashedNgramEmbedder(self.embedding_dim)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # ------------------------------------------------------------------
    # Row helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            text=row["text"],
            source=row["source"],
            source_type=row["source_type"],
            timestamp=row["timestamp"],
            confidence=float(row["confidence"]),
            verified=bool(row["verified"]),
            subject=row["subject"],
            relation=row["relation"],
            object=row["object"],
            contradiction_flag=bool(row["contradiction_flag"]),
            contradiction_group=row["contradiction_group"],
            metadata=json.loads(row["metadata"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _embedding_blob(self, text: str) -> tuple[bytes, int]:
        vec = self.embedder.embed(text).astype(np.float32)
        return vec.tobytes(), int(vec.shape[0])

    def _fetch(self, record_id: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM memory_records WHERE id = ?", (record_id,)
        ).fetchone()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------
    def add(
        self,
        text: str,
        *,
        source: str = "user",
        source_type: str = "user",
        subject: str | None = None,
        relation: str | None = None,
        object: str | None = None,
        confidence: float = 1.0,
        verified: bool = False,
        timestamp: str | None = None,
        metadata: dict[str, Any] | None = None,
        detect_contradictions: bool = True,
        record_id: str | None = None,
    ) -> MemoryRecord:
        text = " ".join(str(text).split())
        if not text:
            raise ValueError("memory text must be non-empty")
        confidence = float(confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        now = utc_now()
        timestamp = timestamp or now
        record_id = record_id or f"mem_{uuid.uuid4().hex[:12]}"
        subject = subject.strip() if isinstance(subject, str) and subject.strip() else None
        relation = relation.strip() if isinstance(relation, str) and relation.strip() else None
        object = object.strip() if isinstance(object, str) and object.strip() else None
        blob, dim = self._embedding_blob(text)

        with self._lock:
            if self._fetch(record_id) is not None:
                raise ValueError(f"memory record already exists: {record_id}")
            conflict_group: str | None = None
            flag = 0
            if detect_contradictions and subject and relation and object:
                same_topic = self._conn.execute(
                    "SELECT * FROM memory_records WHERE lower(subject) = lower(?) "
                    "AND lower(relation) = lower(?)",
                    (subject, relation),
                ).fetchall()
                conflicts = [
                    row
                    for row in same_topic
                    if (row["object"] or "").strip().lower() != object.strip().lower()
                ]
                if conflicts:
                    flag = 1
                    existing_groups = [row["contradiction_group"] for row in conflicts if row["contradiction_group"]]
                    conflict_group = existing_groups[0] if existing_groups else f"cg_{uuid.uuid4().hex[:10]}"
                    for row in conflicts:
                        self._conn.execute(
                            "UPDATE memory_records SET contradiction_flag = 1, "
                            "contradiction_group = ?, updated_at = ? WHERE id = ?",
                            (conflict_group, now, row["id"]),
                        )

            self._conn.execute(
                "INSERT INTO memory_records (id, text, subject, relation, object, source, source_type, "
                "timestamp, confidence, verified, contradiction_flag, contradiction_group, metadata, "
                "embedding, embedding_dim, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record_id,
                    text,
                    subject,
                    relation,
                    object,
                    str(source),
                    str(source_type),
                    str(timestamp),
                    confidence,
                    int(bool(verified)),
                    flag,
                    conflict_group,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    blob,
                    dim,
                    now,
                    now,
                ),
            )
            self._conn.commit()
            return self._row_to_record(self._fetch(record_id))

    def get(self, record_id: str) -> MemoryRecord | None:
        with self._lock:
            row = self._fetch(record_id)
            return self._row_to_record(row) if row is not None else None

    def update(self, record_id: str, **fields: Any) -> MemoryRecord:
        allowed = {
            "text", "source", "source_type", "subject", "relation", "object",
            "confidence", "verified", "timestamp", "metadata",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"unknown memory field(s): {sorted(unknown)}")
        with self._lock:
            row = self._fetch(record_id)
            if row is None:
                raise KeyError(f"memory record not found: {record_id}")
            new_text = fields.get("text", row["text"])
            new_text = " ".join(str(new_text).split())
            if not new_text:
                raise ValueError("memory text must be non-empty")
            confidence = float(fields.get("confidence", row["confidence"]))
            if not 0.0 <= confidence <= 1.0:
                raise ValueError("confidence must be in [0, 1]")
            metadata = fields.get("metadata", json.loads(row["metadata"] or "{}"))
            blob, dim = self._embedding_blob(new_text) if "text" in fields else (
                row["embedding"], row["embedding_dim"]
            )
            now = utc_now()
            self._conn.execute(
                "UPDATE memory_records SET text=?, source=?, source_type=?, subject=?, relation=?, "
                "object=?, timestamp=?, confidence=?, verified=?, metadata=?, embedding=?, "
                "embedding_dim=?, updated_at=? WHERE id=?",
                (
                    new_text,
                    str(fields.get("source", row["source"])),
                    str(fields.get("source_type", row["source_type"])),
                    fields.get("subject", row["subject"]),
                    fields.get("relation", row["relation"]),
                    fields.get("object", row["object"]),
                    fields.get("timestamp", row["timestamp"]),
                    confidence,
                    int(bool(fields.get("verified", row["verified"]))),
                    json.dumps(metadata or {}, ensure_ascii=False),
                    blob,
                    dim,
                    now,
                    record_id,
                ),
            )
            self._conn.commit()
            return self._row_to_record(self._fetch(record_id))

    def delete(self, record_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM memory_records WHERE id = ?", (record_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def list(self, limit: int | None = None) -> list[MemoryRecord]:
        with self._lock:
            sql = "SELECT * FROM memory_records ORDER BY created_at, id"
            if limit is not None:
                sql += " LIMIT ?"
                rows = self._conn.execute(sql, (int(limit),)).fetchall()
            else:
                rows = self._conn.execute(sql).fetchall()
            return [self._row_to_record(row) for row in rows]

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM memory_records").fetchone()[0])

    # ------------------------------------------------------------------
    # Retrieval (independent of any language model)
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        min_score: float = 0.0,
        verified_only: bool = False,
        exclude_contradictions: bool = False,
        prefer_verified: bool = False,
        exclude_superseded: bool = True,
    ) -> list[SearchHit]:
        """Rank records for a query by hashed-embedding cosine similarity.

        Records rejected by :meth:`resolve_contradiction` (annotated with
        ``metadata["resolved_against"]``) stay in the store for audit but are
        hidden from normal retrieval unless ``exclude_superseded=False``.
        The remaining contradiction flags are left for the caller (or the
        reasoning controller) to inspect via ``exclude_contradictions``.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query = str(query).strip()
        if not query:
            return []
        query_vec = self.embedder.embed(query)
        with self._lock:
            rows = self._conn.execute("SELECT * FROM memory_records").fetchall()
        scored: list[tuple[float, int, SearchHit]] = []
        for row in rows:
            record = self._row_to_record(row)
            if verified_only and not record.verified:
                continue
            if exclude_superseded and record.metadata.get("resolved_against"):
                continue
            if exclude_contradictions and record.contradiction_flag:
                continue
            if int(row["embedding_dim"]) != self.embedding_dim:
                continue
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            denom = float(np.linalg.norm(vec))
            score = float(np.dot(query_vec, vec) / denom) if denom > 0.0 else 0.0
            if score < min_score:
                continue
            overlap = lexical_coverage(query, record.text)
            rank_key = score + (0.05 if (prefer_verified and record.verified) else 0.0)
            scored.append((rank_key, overlap, SearchHit(record=record, score=score, lexical_overlap=overlap)))
        scored.sort(key=lambda item: (item[0], item[1], item[2].record.timestamp), reverse=True)
        return [item[2] for item in scored[:top_k]]

    def embedding_for(self, record_id: str) -> np.ndarray | None:
        with self._lock:
            row = self._fetch(record_id)
        if row is None or int(row["embedding_dim"]) != self.embedding_dim:
            return None
        return np.frombuffer(row["embedding"], dtype=np.float32).astype(np.float32).copy()

    def mean_embedding(self, record_ids: list[str]) -> np.ndarray:
        vecs = [v for v in (self.embedding_for(rid) for rid in record_ids) if v is not None]
        if not vecs:
            return np.zeros(self.embedding_dim, dtype=np.float32)
        return np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # Contradiction inspection / resolution
    # ------------------------------------------------------------------
    def find_contradictions(self, record_id: str) -> list[MemoryRecord]:
        record = self.get(record_id)
        if record is None or not record.contradiction_group:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memory_records WHERE contradiction_group = ? ORDER BY created_at, id",
                (record.contradiction_group,),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def resolve_contradiction(self, group_id: str, keep_id: str) -> MemoryRecord:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memory_records WHERE contradiction_group = ?", (group_id,)
            ).fetchall()
            ids = {row["id"] for row in rows}
            if keep_id not in ids:
                raise ValueError("keep_id is not part of this contradiction group")
            now = utc_now()
            for row in rows:
                if row["id"] == keep_id:
                    self._conn.execute(
                        "UPDATE memory_records SET contradiction_flag = 0, contradiction_group = NULL, "
                        "updated_at = ? WHERE id = ?",
                        (now, keep_id),
                    )
                else:
                    meta = json.loads(row["metadata"] or "{}")
                    meta["resolved_against"] = keep_id
                    self._conn.execute(
                        "UPDATE memory_records SET contradiction_flag = 1, metadata = ?, updated_at = ? "
                        "WHERE id = ?",
                        (json.dumps(meta, ensure_ascii=False), now, row["id"]),
                    )
            self._conn.commit()
            return self._row_to_record(self._fetch(keep_id))

    # ------------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.count()
            verified = self._conn.execute(
                "SELECT COUNT(*) FROM memory_records WHERE verified = 1"
            ).fetchone()[0]
            flagged = self._conn.execute(
                "SELECT COUNT(*) FROM memory_records WHERE contradiction_flag = 1"
            ).fetchone()[0]
        return {
            "path": self.path,
            "records": int(total),
            "verified": int(verified),
            "contradiction_flagged": int(flagged),
            "embedding_dim": self.embedding_dim,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "SQLiteMemoryStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
