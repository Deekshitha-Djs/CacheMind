from fastapi.testclient import TestClient

from app.main import app


def test_api_endpoints():
    with TestClient(app) as client:
        # 1. Root and health endpoints
        home_response = client.get("/")
        assert home_response.status_code == 200
        assert home_response.json()["project"] == "CacheMind"

        health_response = client.get("/health")
        assert health_response.status_code == 200
        assert health_response.json() == {
            "status": "healthy",
            "project": "CacheMind",
        }
        print("[PASS] GET / and GET /health")

        # 2. Ensure clean starting state
        clear_initial = client.delete("/cache")
        assert clear_initial.status_code == 200
        assert clear_initial.json()["cached_entries"] == 0

        # 3. Query on empty cache -> cache miss
        empty_query = client.post(
            "/cache/query",
            json={"question": "What is machine learning?"},
        )
        assert empty_query.status_code == 200
        assert empty_query.json() == {
            "cache_hit": False,
            "response": None,
            "matched_question": None,
            "similarity": None,
        }
        print("[PASS] POST /cache/query (empty cache miss)")

        # 4. Store an entry (with surrounding whitespace to verify stripping)
        store_response = client.post(
            "/cache/store",
            json={
                "question": "  What is machine learning?  ",
                "response": "  Machine learning is a branch of AI that enables computers to learn from data.  ",
            },
        )
        assert store_response.status_code == 200
        store_data = store_response.json()
        assert store_data == {
            "message": "Entry stored in cache successfully",
            "question": "What is machine learning?",
            "cached_entries": 1,
        }
        print("[PASS] POST /cache/store")

        # 5. Semantically similar query -> cache hit
        hit_response = client.post(
            "/cache/query",
            json={"question": "  Explain machine learning  "},
        )
        assert hit_response.status_code == 200
        hit_data = hit_response.json()
        assert hit_data["cache_hit"] is True
        assert hit_data["matched_question"] == "What is machine learning?"
        assert hit_data["response"] == (
            "Machine learning is a branch of AI that enables computers to learn from data."
        )
        assert isinstance(hit_data["similarity"], float)
        assert 0.75 <= hit_data["similarity"] <= 1.0
        print(f"[PASS] POST /cache/query (hit, similarity={hit_data['similarity']:.4f})")

        # 6. Duplicate store (case/whitespace variant) updates response in place
        duplicate_store = client.post(
            "/cache/store",
            json={
                "question": "  what   is machine learning? ",
                "response": "Updated machine learning answer.",
            },
        )
        assert duplicate_store.status_code == 200
        assert duplicate_store.json()["cached_entries"] == 1

        updated_query = client.post(
            "/cache/query",
            json={"question": "WHAT IS MACHINE LEARNING?"},
        )
        assert updated_query.status_code == 200
        assert updated_query.json() == {
            "cache_hit": True,
            "response": "Updated machine learning answer.",
            "matched_question": "What is machine learning?",
            "similarity": 1.0,
        }
        print("[PASS] POST /cache/store (exact duplicate updates in place)")

        # 7. Distinct semantically similar question stays a separate entry
        distinct_store = client.post(
            "/cache/store",
            json={
                "question": "Explain machine learning",
                "response": "Distinct phrasing response.",
            },
        )
        assert distinct_store.status_code == 200
        assert distinct_store.json()["cached_entries"] == 2

        # 8. Unrelated query -> cache miss
        miss_response = client.post(
            "/cache/query",
            json={"question": "What is the weather today?"},
        )
        assert miss_response.status_code == 200
        assert miss_response.json() == {
            "cache_hit": False,
            "response": None,
            "matched_question": None,
            "similarity": None,
        }
        print("[PASS] POST /cache/query (unrelated miss)")

        # 9. Cache statistics (exact counts and invariant)
        stats_response = client.get("/cache/stats")
        assert stats_response.status_code == 200
        stats_data = stats_response.json()
        assert stats_data == {
            "total_queries": 4,
            "cache_hits": 2,
            "cache_misses": 2,
            "hit_rate": 50.0,
            "cached_entries": 2,
        }
        assert stats_data["total_queries"] == (
            stats_data["cache_hits"] + stats_data["cache_misses"]
        )
        print("[PASS] GET /cache/stats")

        # 10. Input validation (blank, whitespace-only, missing fields)
        invalid_payloads = [
            ("/cache/query", {"question": ""}),
            ("/cache/query", {"question": "   \t\n  "}),
            ("/cache/query", {}),
            ("/cache/store", {"question": "", "response": "Answer"}),
            ("/cache/store", {"question": "   ", "response": "Answer"}),
            ("/cache/store", {"question": "Question", "response": ""}),
            ("/cache/store", {"question": "Question", "response": "  \n  "}),
            ("/cache/store", {"question": "Question"}),
        ]
        for path, payload in invalid_payloads:
            res = client.post(path, json=payload)
            assert res.status_code == 422, f"Expected 422 for {path} {payload}, got {res.status_code}"
        print("[PASS] Input validation (422 for blank/whitespace/missing fields)")

        # 11. Clear cache and confirm reset
        clear_response = client.delete("/cache")
        assert clear_response.status_code == 200
        assert clear_response.json() == {
            "message": "Cache cleared successfully",
            "cached_entries": 0,
        }

        stats_after_clear = client.get("/cache/stats")
        assert stats_after_clear.status_code == 200
        assert stats_after_clear.json() == {
            "total_queries": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "hit_rate": 0.0,
            "cached_entries": 0,
        }

        post_clear_query = client.post(
            "/cache/query",
            json={"question": "What is machine learning?"},
        )
        assert post_clear_query.status_code == 200
        assert post_clear_query.json()["cache_hit"] is False
        print("[PASS] DELETE /cache (resets entries and stats)")

        print("\nAll API tests passed!")


if __name__ == "__main__":
    test_api_endpoints()
