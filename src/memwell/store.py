"""Storage: one directory per collection, holding a USearch HNSW index and a SQLite database.

SQLite keeps the text, metadata and an FTS5 full-text index. USearch keeps the vectors,
keyed by the same integer id as the SQLite row.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from usearch.index import Index

from memwell.chunking import chunk_text
from memwell.embeddings import Embedder, content_words

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
KEY_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")
SEARCH_MODES = ("vector", "keyword", "hybrid")
RRF_K = 60


class MemwellError(Exception):
    status_code = 400


class NotFound(MemwellError):
    status_code = 404


class EmbedderError(MemwellError):
    """The embeddings API failed or could not be reached."""

    status_code = 502


class Conflict(MemwellError):
    status_code = 409


def _validate_metadata(metadata: dict[str, Any]) -> None:
    if not isinstance(metadata, dict):
        raise MemwellError("'metadata' must be an object")
    if "document_id" in metadata:
        raise MemwellError("'document_id' is reserved; pass it as the item's document_id field")


@dataclass
class Memory:
    id: int
    text: str
    metadata: dict[str, Any]
    document_id: str | None
    chunk_index: int
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "metadata": self.metadata,
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "created_at": self.created_at,
        }


def _validate_filter(filters: dict[str, Any] | None) -> dict[str, Any]:
    filters = filters or {}
    for key, value in filters.items():
        if not KEY_RE.match(key):
            raise MemwellError(f"Invalid filter key {key!r}")
        if not isinstance(value, (str, int, float, bool)) and value is not None:
            raise MemwellError("Filter values must be strings, numbers, booleans or null")
    return filters


def _fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query: every word quoted, joined with OR."""
    words = content_words(text)
    return " OR ".join('"' + w.replace('"', "") + '"' for w in words)


class Collection:
    def __init__(self, path: Path, name: str, embedder: Embedder):
        self.path = path
        self.name = name
        self.embedder = embedder
        self._lock = threading.RLock()
        meta = json.loads((path / "collection.json").read_text())
        self.description: str = meta.get("description", "")
        self.dimensions: int = meta["dimensions"]
        self.created_at: float = meta["created_at"]
        if meta["embedder"] != embedder.name:
            raise Conflict(
                f"Collection {name!r} was built with embedder {meta['embedder']!r} but the server "
                f"is configured with {embedder.name!r}. Use the same embedder or a new collection."
            )
        self._db = sqlite3.connect(path / "memories.db", check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY,
                text TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                document_id TEXT,
                chunk_index INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_memories_doc ON memories(document_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                USING fts5(text, content='memories', content_rowid='id');
            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
            END;
            CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, text) VALUES('delete', old.id, old.text);
            END;
            """
        )
        self._index = Index(ndim=self.dimensions, metric="cos", dtype="f32")
        index_file = path / "vectors.usearch"
        if index_file.exists():
            self._index.load(str(index_file))

    # -- helpers -----------------------------------------------------------------------------

    def _row(self, row: tuple) -> Memory:
        return Memory(
            id=row[0],
            text=row[1],
            metadata=json.loads(row[2]),
            document_id=row[3],
            chunk_index=row[4],
            created_at=row[5],
        )

    def _save_index(self) -> None:
        tmp = self.path / "vectors.usearch.tmp"
        self._index.save(str(tmp))
        tmp.replace(self.path / "vectors.usearch")

    def _filter_sql(self, filters: dict[str, Any]) -> tuple[str, list[Any]]:
        clauses, params = [], []
        for key, value in filters.items():
            if key == "document_id":
                clauses.append("document_id IS ?")
            else:
                path = f'$."{key}"'
                # SQLite extracts JSON booleans as integers. Keep their types distinct.
                if isinstance(value, bool):
                    clauses.append("json_type(metadata, ?) = ?")
                    params.extend([path, "true" if value else "false"])
                    continue
                # JSON arrays and objects also extract as text in SQLite.
                if isinstance(value, str):
                    clauses.append("json_type(metadata, ?) = 'text'")
                    params.append(path)
                elif isinstance(value, (int, float)):
                    clauses.append("json_type(metadata, ?) IN ('integer', 'real')")
                    params.append(path)
                clauses.append("json_extract(metadata, ?) IS ?")
                params.append(path)
            params.append(value)
        return (" AND ".join(clauses), params)

    # -- public API --------------------------------------------------------------------------

    def info(self) -> dict[str, Any]:
        with self._lock:
            count = self._db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        return {
            "name": self.name,
            "description": self.description,
            "embedder": self.embedder.name,
            "dimensions": self.dimensions,
            "count": count,
            "created_at": self.created_at,
        }

    def add(
        self,
        items: list[dict[str, Any]],
        chunk: bool = True,
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
    ) -> list[Memory]:
        """Store items. Each item has ``text`` and optional ``metadata`` and ``document_id``.

        When ``chunk`` is true, long texts are split and every chunk becomes its own memory
        sharing the item's metadata and document_id.
        """
        rows: list[tuple[str, dict[str, Any], str | None, int]] = []
        for item in items:
            text = item.get("text", "")
            if not isinstance(text, str) or not text.strip():
                raise MemwellError("Every item needs non-empty 'text'")
            metadata = item.get("metadata") or {}
            _validate_metadata(metadata)
            pieces = chunk_text(text, chunk_size, chunk_overlap) if chunk else [text]
            for i, piece in enumerate(pieces):
                rows.append((piece, metadata, item.get("document_id"), i))
        if not rows:
            return []

        vectors = self.embedder.embed([r[0] for r in rows]).astype(np.float32)
        if vectors.shape[1] != self.dimensions:
            raise Conflict(f"Embedder returned {vectors.shape[1]} dims, expected {self.dimensions}")

        now = time.time()
        with self._lock:
            cur = self._db.cursor()
            ids: list[int] = []
            try:
                for text, metadata, document_id, chunk_index in rows:
                    cur.execute(
                        "INSERT INTO memories (text, metadata, document_id, chunk_index, created_at)"
                        " VALUES (?, ?, ?, ?, ?)",
                        (text, json.dumps(metadata), document_id, chunk_index, now),
                    )
                    ids.append(cur.lastrowid)
                self._index.add(np.asarray(ids, dtype=np.uint64), vectors)
                self._save_index()
                self._db.commit()
            except Exception:
                self._db.rollback()
                for i in ids:
                    self._index.remove(i)
                raise
        return [Memory(i, r[0], r[1], r[2], r[3], now) for i, r in zip(ids, rows)]

    def get(self, memory_id: int) -> Memory:
        with self._lock:
            row = self._db.execute(
                "SELECT id, text, metadata, document_id, chunk_index, created_at FROM memories"
                " WHERE id = ?",
                (memory_id,),
            ).fetchone()
        if row is None:
            raise NotFound(f"Memory {memory_id} not found")
        return self._row(row)

    def list(
        self, limit: int = 50, offset: int = 0, filters: dict[str, Any] | None = None
    ) -> tuple[list[Memory], int]:
        where, params = self._filter_sql(_validate_filter(filters))
        where_sql = f"WHERE {where}" if where else ""
        with self._lock:
            total = self._db.execute(
                f"SELECT COUNT(*) FROM memories {where_sql}", params
            ).fetchone()[0]
            rows = self._db.execute(
                "SELECT id, text, metadata, document_id, chunk_index, created_at FROM memories"
                f" {where_sql} ORDER BY id LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return [self._row(r) for r in rows], total

    def update_metadata(
        self, memory_id: int, metadata: dict[str, Any], replace: bool = False
    ) -> Memory:
        _validate_metadata(metadata)
        with self._lock:
            memory = self.get(memory_id)
            new = dict(metadata) if replace else {**memory.metadata, **metadata}
            self._db.execute(
                "UPDATE memories SET metadata = ? WHERE id = ?", (json.dumps(new), memory_id)
            )
            self._db.commit()
        memory.metadata = new
        return memory

    def delete(self, ids: list[int] | None = None, filters: dict[str, Any] | None = None) -> int:
        """Delete by explicit ids and/or by filter (e.g. ``{"document_id": "doc-1"}``)."""
        filters = _validate_filter(filters)
        if not ids and not filters:
            raise MemwellError("Give ids or a filter to delete")
        with self._lock:
            targets: set[int] = set(int(i) for i in ids or [])
            if filters:
                where, params = self._filter_sql(filters)
                targets.update(
                    r[0] for r in self._db.execute(f"SELECT id FROM memories WHERE {where}", params)
                )
            existing = [
                i
                for i in targets
                if self._db.execute("SELECT 1 FROM memories WHERE id = ?", (i,)).fetchone()
            ]
            if not existing:
                return 0
            self._db.executemany("DELETE FROM memories WHERE id = ?", [(i,) for i in existing])
            for i in existing:
                self._index.remove(i)
            self._save_index()
            self._db.commit()
        return len(existing)

    def _vector_hits(
        self, vector: np.ndarray, k: int, filters: dict[str, Any]
    ) -> list[tuple[int, float]]:
        total = len(self._index)
        # Cosine similarity is undefined for an all-zero query embedding.
        if total == 0 or k <= 0 or not np.any(vector):
            return []
        if not filters:
            matches = self._index.search(vector, min(total, k))
            return [
                (int(key), 1.0 - float(dist)) for key, dist in zip(matches.keys, matches.distances)
            ][:k]

        # With a filter, over-fetch and widen until enough candidates survive or
        # the whole index has been searched.
        fetch = min(total, k * 10)
        checked: set[int] = set()
        allowed: set[int] = set()
        while True:
            matches = self._index.search(vector, fetch, exact=fetch >= total)
            keys = [int(key) for key in matches.keys]
            new_ids = [key for key in keys if key not in checked]
            if new_ids:
                allowed.update(self._allowed(new_ids, filters))
                checked.update(new_ids)
            hits = [
                (key, 1.0 - float(dist))
                for key, dist in zip(keys, matches.distances)
                if key in allowed
            ]
            if len(hits) >= k or fetch >= total:
                return hits[:k]
            fetch = min(total, fetch * 2)

    def _allowed(self, ids: list[int], filters: dict[str, Any]) -> set[int]:
        if not ids:
            return set()
        where, params = self._filter_sql(filters)
        result: set[int] = set()
        # Keep bound parameters below SQLite's variable limit on widened searches.
        batch_size = max(1, 900 - len(params))
        for start in range(0, len(ids), batch_size):
            chunk = ids[start : start + batch_size]
            marks = ",".join("?" * len(chunk))
            rows = self._db.execute(
                f"SELECT id FROM memories WHERE id IN ({marks}) AND {where}", [*chunk, *params]
            )
            result.update(r[0] for r in rows)
        return result

    def _keyword_hits(self, query: str, k: int, filters: dict[str, Any]) -> list[tuple[int, float]]:
        match = _fts_query(query)
        if not match:
            return []
        where, params = self._filter_sql(filters)
        extra = f"AND {where}" if where else ""
        rows = self._db.execute(
            "SELECT m.id, bm25(memories_fts) AS rank FROM memories_fts"
            " JOIN memories m ON m.id = memories_fts.rowid"
            f" WHERE memories_fts MATCH ? {extra} ORDER BY rank LIMIT ?",
            [match, *params, k],
        ).fetchall()
        # bm25() is lower-is-better and negative; flip it so higher is better.
        return [(r[0], -float(r[1])) for r in rows]

    def search(
        self,
        query: str,
        k: int = 10,
        mode: str = "hybrid",
        filters: dict[str, Any] | None = None,
        *,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        if mode not in SEARCH_MODES:
            raise MemwellError(f"mode must be one of {', '.join(SEARCH_MODES)}")
        if not query.strip():
            raise MemwellError("query must not be empty")
        if min_score is not None and not -1 <= min_score <= 1:
            raise MemwellError("min_score must be between -1 and 1")
        k = max(1, min(int(k), 1000))
        filters = _validate_filter(filters)
        vector = None
        if mode != "keyword":
            # Embed outside the lock: remote embedders can be slow.
            vector = self.embedder.embed([query])[0].astype(np.float32)
        with self._lock:
            return self._search_locked(query, vector, k, mode, filters, min_score)

    def _search_locked(
        self,
        query: str,
        vector: np.ndarray | None,
        k: int,
        mode: str,
        filters: dict[str, Any],
        min_score: float | None,
    ) -> list[dict[str, Any]]:
        if mode == "vector":
            scored = [(i, s, {"vector": s}) for i, s in self._vector_hits(vector, k, filters)]
        elif mode == "keyword":
            scored = [(i, s, {"keyword": s}) for i, s in self._keyword_hits(query, k, filters)]
        else:
            vec = self._vector_hits(vector, k * 2, filters)
            kw = self._keyword_hits(query, k * 2, filters)
            fused: dict[int, dict[str, float]] = {}
            for rank, (i, s) in enumerate(vec):
                entry = fused.setdefault(i, {"rrf": 0.0})
                entry["rrf"] += 1.0 / (RRF_K + rank + 1)
                entry["vector"] = s
            for rank, (i, s) in enumerate(kw):
                entry = fused.setdefault(i, {"rrf": 0.0})
                entry["rrf"] += 1.0 / (RRF_K + rank + 1)
                entry["keyword"] = s
            ordered = sorted(fused.items(), key=lambda kv: kv[1]["rrf"], reverse=True)
            scored = [(i, parts.pop("rrf"), parts) for i, parts in ordered]

        if min_score is not None:
            scored = [
                (memory_id, score, parts)
                for memory_id, score, parts in scored
                if "keyword" in parts or parts["vector"] >= min_score
            ]

        results = []
        for memory_id, score, parts in scored[:k]:
            try:
                memory = self.get(memory_id)
            except NotFound:
                continue
            results.append({**memory.to_dict(), "score": score, "scores": parts})
        return results

    def close(self) -> None:
        self._db.close()


class Store:
    """All collections under one data directory."""

    def __init__(self, data_dir: str | Path, embedder: Embedder):
        self.root = Path(data_dir) / "collections"
        self.root.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._collections: dict[str, Collection] = {}
        self._lock = threading.Lock()

    def _path(self, name: str) -> Path:
        if not NAME_RE.match(name):
            raise MemwellError(
                "Collection names use letters, digits, '-' and '_' (max 64, no leading symbol)"
            )
        return self.root / name

    def _existing_path(self, name: str) -> Path:
        try:
            return self._path(name)
        except MemwellError:
            raise NotFound(f"Collection {name!r} not found") from None

    def create(self, name: str, description: str = "") -> Collection:
        path = self._path(name)
        with self._lock:
            orphan = path.is_dir()
            if path.is_symlink() or (path / "collection.json").exists() or path.is_file():
                raise Conflict(f"Collection {name!r} already exists")
            meta = {
                "name": name,
                "description": description,
                "embedder": self.embedder.name,
                "dimensions": self.embedder.dimensions,
                "created_at": time.time(),
            }
            if orphan:
                if (path / "collection.json").exists():
                    raise Conflict(f"Collection {name!r} already exists")
                if any(path.iterdir()):
                    # Preserve orphaned data without opening it as a new collection.
                    path.rename(self.root / f".orphan-{name}-{uuid4().hex}")
                else:
                    path.rmdir()
            path.mkdir(parents=True)
            try:
                (path / "collection.json").write_text(json.dumps(meta, indent=2))
                collection = Collection(path, name, self.embedder)
            except Exception:
                shutil.rmtree(path)
                raise
            self._collections[name] = collection
            return collection

    def get(self, name: str) -> Collection:
        path = self._existing_path(name)
        with self._lock:
            if name in self._collections:
                return self._collections[name]
            if not (path / "collection.json").exists():
                raise NotFound(f"Collection {name!r} not found")
            collection = Collection(path, name, self.embedder)
            self._collections[name] = collection
            return collection

    def get_or_create(self, name: str) -> Collection:
        try:
            return self.get(name)
        except NotFound:
            try:
                return self.create(name)
            except Conflict:
                return self.get(name)

    def list(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if (p / "collection.json").exists())

    def describe(self, name: str) -> dict[str, Any]:
        """Describe a collection even if the configured embedder cannot open it."""
        try:
            return self.get(name).info()
        except Conflict:
            path = self._existing_path(name)
            try:
                meta = json.loads((path / "collection.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                raise NotFound(f"Collection {name!r} not found") from None
            return {
                "name": name,
                "description": meta.get("description", ""),
                "embedder": meta["embedder"],
                "dimensions": meta["dimensions"],
                "count": None,
                "created_at": meta["created_at"],
                "usable": False,
            }

    def list_info(self) -> list[dict[str, Any]]:
        return [self.describe(name) for name in self.list()]

    def delete(self, name: str) -> None:
        path = self._existing_path(name)
        with self._lock:
            if not (path / "collection.json").exists():
                raise NotFound(f"Collection {name!r} not found")
            collection = self._collections.pop(name, None)
            if collection:
                collection.close()
            shutil.rmtree(path)

    def close(self) -> None:
        with self._lock:
            for collection in self._collections.values():
                collection.close()
            self._collections.clear()
