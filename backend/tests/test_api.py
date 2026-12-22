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
        assert store_data["question"] == "What is machine learning?"
        assert store_data["cached_entries"] == 1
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
        assert hit_data["similarity"] >= 0.75
        print(f"[PASS] POST /cache/query (hit, similarity={hit_data['similarity']:.4f})")

        # 6. Unrelated query -> cache miss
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

        # 7. Cache statistics
        stats_response = client.get("/cache/stats")
        assert stats_response.status_code == 200
        assert stats_response.json() == {
            "total_queries": 3,
            "cache_hits": 1,
            "cache_misses": 2,
            "hit_rate": 33.33,
            "cached_entries": 1,
        }
        print("[PASS] GET /cache/stats")

        # 8. Input validation (blank, whitespace-only, missing fields)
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

        # 9. Clear cache and confirm reset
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
