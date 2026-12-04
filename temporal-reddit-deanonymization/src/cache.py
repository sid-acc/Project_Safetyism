"""SQLite response cache for LLM and embedding API calls.

Keyed by (stage, model, prompt_hash, input_key) so re-runs, crashes, and downstream
ablations never re-pay for identical API requests.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class ResponseCache:
    def __init__(self, db_path: Path = Path("cache/responses.sqlite")) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                stage TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_hash TEXT NOT NULL,
                input_key TEXT NOT NULL,
                value BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (stage, model, prompt_hash, input_key)
            )
            """
        )
        self._conn.commit()

    def get_text(self, stage: str, model: str, prompt_hash: str, input_key: str) -> str | None:
        raw = self.get_bytes(stage, model, prompt_hash, input_key)
        return raw.decode("utf-8") if raw is not None else None

    def set_text(
        self, stage: str, model: str, prompt_hash: str, input_key: str, value: str
    ) -> None:
        self.set_bytes(stage, model, prompt_hash, input_key, value.encode("utf-8"))

    def get_bytes(self, stage: str, model: str, prompt_hash: str, input_key: str) -> bytes | None:
        cur = self._conn.execute(
            "SELECT value FROM cache WHERE stage=? AND model=? AND prompt_hash=? AND input_key=?",
            (stage, model, prompt_hash, input_key),
        )
        row = cur.fetchone()
        return bytes(row[0]) if row is not None else None

    def set_bytes(
        self, stage: str, model: str, prompt_hash: str, input_key: str, value: bytes
    ) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO cache (stage, model, prompt_hash, input_key, value)
            VALUES (?, ?, ?, ?, ?)
            """,
            (stage, model, prompt_hash, input_key, sqlite3.Binary(value)),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
