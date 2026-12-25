from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading


class DuplicateCacheEntryError(RuntimeError):
    """Raised when attempting to insert a cache entry whose normalized key already exists."""


class CacheRepository:

    def __init__(self, db_path: str | Path):
        if not db_path or not str(db_path).strip():
            raise ValueError("db_path must be a non-empty file path.")

        self.db_path = Path(db_path)
        self._lock = threading.Lock()

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS cache_entries (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        normalized_question TEXT NOT NULL UNIQUE,
                        question TEXT NOT NULL,
                        response TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def insert_entry(
        self,
        normalized_question: str,
        question: str,
        response: str,
    ) -> int:
        now = self._utc_now()
        with self._lock:
            conn = self._connect()
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO cache_entries (
                        normalized_question,
                        question,
                        response,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (normalized_question, question, response, now, now),
                )
                conn.commit()
                return int(cursor.lastrowid)
            except sqlite3.IntegrityError:
                conn.rollback()
                raise DuplicateCacheEntryError(
                    "A persisted cache entry with this normalized question already exists."
                ) from None
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def upsert_entry(
        self,
        normalized_question: str,
        question: str,
        response: str,
    ) -> dict:
        now = self._utc_now()
        with self._lock:
            conn = self._connect()
            try:
                existing = conn.execute(
                    """
                    SELECT id, response
                    FROM cache_entries
                    WHERE normalized_question = ?;
                    """,
                    (normalized_question,),
                ).fetchone()

                if existing is not None:
                    row_id = int(existing["id"])
                    previous_response = existing["response"]
                    conn.execute(
                        """
                        UPDATE cache_entries
                        SET response = ?, updated_at = ?
                        WHERE id = ?;
                        """,
                        (response, now, row_id),
                    )
                    conn.commit()
                    return {
                        "updated": True,
                        "id": row_id,
                        "previous_response": previous_response,
                    }

                cursor = conn.execute(
                    """
                    INSERT INTO cache_entries (
                        normalized_question,
                        question,
                        response,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (normalized_question, question, response, now, now),
                )
                conn.commit()
                return {
                    "updated": False,
                    "id": int(cursor.lastrowid),
                    "previous_response": None,
                }
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def delete_entry(self, normalized_question: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    DELETE FROM cache_entries
                    WHERE normalized_question = ?;
                    """,
                    (normalized_question,),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def list_entries(self) -> list[dict]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, normalized_question, question, response, created_at, updated_at
                    FROM cache_entries
                    ORDER BY id ASC;
                    """
                ).fetchall()
                return [dict(row) for row in rows]
            finally:
                conn.close()

    def clear_entries(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM cache_entries;")
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def count_entries(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT COUNT(*) AS count FROM cache_entries;"
                ).fetchone()
                return int(row["count"])
            finally:
                conn.close()
