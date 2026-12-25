from pathlib import Path
import tempfile

from app.database.cache_repository import (
    CacheRepository,
    DuplicateCacheEntryError,
)


def _assert_raises(exc_type, fn, label):
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} for {label}")


def test_cache_repository_crud_and_constraints():
    for bad_path in ("", "   ", None):
        _assert_raises(ValueError, lambda p=bad_path: CacheRepository(p), f"db_path={bad_path!r}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "nested" / "test_cache.db"
        repo = CacheRepository(db_path)
        repo.initialize()

        assert db_path.exists()
        assert repo.count_entries() == 0
        assert repo.list_entries() == []

        # Insert-only succeeds for new key
        row_id_1 = repo.insert_entry(
            "what is machine learning?",
            "What is machine learning?",
            "Initial answer.",
        )
        assert isinstance(row_id_1, int)
        assert repo.count_entries() == 1

        # Insert-only rejects duplicates WITHOUT modifying the existing record
        _assert_raises(
            DuplicateCacheEntryError,
            lambda: repo.insert_entry(
                "what is machine learning?",
                "WHAT IS MACHINE LEARNING?",
                "Should not overwrite.",
            ),
            "duplicate insert_entry",
        )
        rows = repo.list_entries()
        assert len(rows) == 1
        assert rows[0]["question"] == "What is machine learning?"
        assert rows[0]["response"] == "Initial answer."

        # Upsert updates existing response while preserving original question
        update_result = repo.upsert_entry(
            "what is machine learning?",
            "what is machine learning?",
            "Updated answer.",
        )
        assert update_result == {
            "updated": True,
            "id": row_id_1,
            "previous_response": "Initial answer.",
        }

        # Upsert inserts when key is missing
        insert_result = repo.upsert_entry(
            "what is python?",
            "What is Python?",
            "A programming language.",
        )
        assert insert_result["updated"] is False
        assert insert_result["previous_response"] is None
        assert repo.count_entries() == 2

        # Deterministic ORDER BY id ASC
        rows = repo.list_entries()
        assert [row["question"] for row in rows] == [
            "What is machine learning?",
            "What is Python?",
        ]
        assert rows[0]["response"] == "Updated answer."

        # Persistence across fresh repository instance
        repo_reloaded = CacheRepository(db_path)
        repo_reloaded.initialize()
        assert repo_reloaded.count_entries() == 2
        assert repo_reloaded.list_entries()[0]["response"] == "Updated answer."

        # delete_entry removes only target row
        repo_reloaded.delete_entry("what is python?")
        assert repo_reloaded.count_entries() == 1
        assert repo_reloaded.list_entries()[0]["normalized_question"] == "what is machine learning?"

        # clear_entries removes all rows
        repo_reloaded.clear_entries()
        assert repo_reloaded.count_entries() == 0
        assert repo_reloaded.list_entries() == []

    print("[PASS] CacheRepository CRUD, insert-only protection, and persistence")


if __name__ == "__main__":
    test_cache_repository_crud_and_constraints()
