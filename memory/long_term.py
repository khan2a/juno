"""SQLite-backed long-term memory with FTS5 and LIKE fallbacks."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Any


class LongTermMemory:
    def __init__(
        self,
        db_path: str | os.PathLike[str] | None = None,
        *,
        path: str | os.PathLike[str] | None = None,
    ) -> None:
        if path is not None:
            db_path = path
        path = db_path or ":memory:"
        if path != ":memory:":
            Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self.db_path = path
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._fts_available = self._initialize()

    def _initialize(self) -> bool:
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS memories "
            "(id TEXT PRIMARY KEY, text TEXT NOT NULL, metadata TEXT NOT NULL)"
        )
        fts_available = False
        try:
            self._connection.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts "
                "USING fts5(id UNINDEXED, text)"
            )
            fts_available = True
        except sqlite3.Error:
            fts_available = False
        self._connection.commit()
        return fts_available

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> LongTermMemory:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def save(
        self,
        id: str | None = None,
        text: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if id is None and text is not None:
            id = str(uuid.uuid4())
        if text is None:
            if id is None:
                id = str(uuid.uuid4())
            text = id
            id = str(uuid.uuid4())
        metadata = metadata or {}
        encoded = json.dumps(metadata, ensure_ascii=False)
        self._connection.execute(
            "INSERT OR REPLACE INTO memories(id, text, metadata) VALUES (?, ?, ?)",
            (id, text, encoded),
        )
        if self._fts_available:
            self._connection.execute("DELETE FROM memories_fts WHERE id = ?", (id,))
            self._connection.execute(
                "INSERT INTO memories_fts(id, text) VALUES (?, ?)", (id, text)
            )
        self._connection.commit()
        return {"id": id, "text": text, "metadata": metadata}

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        limit = max(0, int(limit))
        if not query:
            rows = self._connection.execute(
                "SELECT id, text, metadata FROM memories LIMIT ?", (limit,)
            ).fetchall()
        elif self._fts_available:
            try:
                words = [
                    '"' + word.replace('"', '""') + '"'
                    for word in query.split()
                    if word
                ]
                fts_query = " AND ".join(words)
                if fts_query:
                    rows = self._connection.execute(
                        "SELECT m.id, m.text, m.metadata "
                        "FROM memories_fts f JOIN memories m ON m.id = f.id "
                        "WHERE memories_fts MATCH ? LIMIT ?",
                        (fts_query, limit),
                    ).fetchall()
                else:
                    rows = []
            except sqlite3.Error:
                rows = []
        else:
            rows = []

        if not rows:
            pattern = f"%{query}%"
            rows = self._connection.execute(
                "SELECT id, text, metadata FROM memories "
                "WHERE text LIKE ? COLLATE NOCASE LIMIT ?",
                (pattern, limit),
            ).fetchall()

        results = []
        for row in rows:
            try:
                metadata = json.loads(row["metadata"])
            except json.JSONDecodeError:
                metadata = {}
            results.append({"id": row["id"], "text": row["text"], "metadata": metadata})
        return results

    def delete(self, id: str) -> bool:
        if self._fts_available:
            self._connection.execute("DELETE FROM memories_fts WHERE id = ?", (id,))
        cursor = self._connection.execute("DELETE FROM memories WHERE id = ?", (id,))
        self._connection.commit()
        return cursor.rowcount > 0
