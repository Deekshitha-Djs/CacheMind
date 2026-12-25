import os
from pathlib import Path
import tempfile

from fastapi.testclient import TestClient

from app.main import app
from app.routes.cache_routes import get_gemini_service
from app.services.gemini_service import GeminiConfigurationError, GeminiServiceError


class FakeGeminiService:
    def __init__(self, responses=None, error=None):
        self.responses = list(responses or [])
        self.error = error
        self.calls = []

    def generate_response(self, prompt: str) -> str:
        self.calls.append(prompt)
        if self.error is not None:
            raise self.error
        if self.responses:
            return self.responses.pop(0)
        return f"Generated response for: {prompt}"


def test_api_endpoints():
    original_db_env = os.environ.get("CACHE_DB_PATH")

    with tempfile.TemporaryDirectory() as tmp_dir:
        os.environ["CACHE_DB_PATH"] = str(Path(tmp_dir) / "api_test_cache.db")
        fake_gemini = FakeGeminiService(
            responses=[
                "Machine learning allows computers to learn patterns from data.",
                "Sunny and mild today.",
            ]
        )
        app.dependency_overrides[get_gemini_service] = lambda: fake_gemini

        try:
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

                # 3. Query on empty cache -> cache miss, calls Gemini once and caches result
                miss_query = client.post(
                    "/cache/query",
                    json={"question": "  What is machine learning?  "},
                )
                assert miss_query.status_code == 200
                assert miss_query.json() == {
                    "cache_hit": False,
                    "response": "Machine learning allows computers to learn patterns from data.",
                    "matched_question": None,
                    "similarity": None,
                }
                assert len(fake_gemini.calls) == 1
                assert fake_gemini.calls[0] == "What is machine learning?"
                assert client.get("/cache/stats").json()["cached_entries"] == 1
                print("[PASS] POST /cache/query (cache miss calls Gemini and stores result)")

                # 4. Semantically similar query -> cache hit, Gemini NOT called again
                hit_response = client.post(
                    "/cache/query",
                    json={"question": "  Explain machine learning  "},
                )
                assert hit_response.status_code == 200
                hit_data = hit_response.json()
                assert hit_data["cache_hit"] is True
                assert hit_data["matched_question"] == "What is machine learning?"
                assert hit_data["response"] == (
                    "Machine learning allows computers to learn patterns from data."
                )
                assert isinstance(hit_data["similarity"], float)
                assert 0.75 <= hit_data["similarity"] <= 1.0
                assert len(fake_gemini.calls) == 1, "Gemini must not be called on a cache hit"
                print(
                    f"[PASS] POST /cache/query (semantic hit skips Gemini, similarity={hit_data['similarity']:.4f})"
                )

                # 5. Exact duplicate store (case/whitespace variant) updates response in place
                duplicate_store = client.post(
                    "/cache/store",
                    json={
                        "question": "  what   is machine learning? ",
                        "response": "  Updated machine learning answer.  ",
                    },
                )
                assert duplicate_store.status_code == 200
                assert duplicate_store.json() == {
                    "message": "Entry stored in cache successfully",
                    "question": "what   is machine learning?",
                    "cached_entries": 1,
                }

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
                assert len(fake_gemini.calls) == 1, "Gemini must not be called on an exact cache hit"
                print("[PASS] POST /cache/store (exact duplicate updates in place; exact hit skips Gemini)")

                # 6. Distinct semantically similar question stays a separate entry
                distinct_store = client.post(
                    "/cache/store",
                    json={
                        "question": "Explain machine learning",
                        "response": "Distinct phrasing response.",
                    },
                )
                assert distinct_store.status_code == 200
                assert distinct_store.json()["cached_entries"] == 2

                # 7. Unrelated query -> cache miss, calls Gemini a second time and caches it
                second_miss = client.post(
                    "/cache/query",
                    json={"question": "What is the weather today?"},
                )
                assert second_miss.status_code == 200
                assert second_miss.json() == {
                    "cache_hit": False,
                    "response": "Sunny and mild today.",
                    "matched_question": None,
                    "similarity": None,
                }
                assert len(fake_gemini.calls) == 2
                print("[PASS] POST /cache/query (second miss calls Gemini and stores result)")

                # 8. Cache statistics (exact counts and invariant)
                stats_response = client.get("/cache/stats")
                assert stats_response.status_code == 200
                stats_data = stats_response.json()
                assert stats_data == {
                    "total_queries": 4,
                    "cache_hits": 2,
                    "cache_misses": 2,
                    "hit_rate": 50.0,
                    "cached_entries": 3,
                }
                assert stats_data["total_queries"] == (
                    stats_data["cache_hits"] + stats_data["cache_misses"]
                )
                print("[PASS] GET /cache/stats")

                # 9. Gemini error paths: return proper HTTP status and NEVER cache failures
                error_cases = [
                    (
                        GeminiConfigurationError("missing-key-secret"),
                        503,
                        "missing-key-secret",
                    ),
                    (
                        GeminiServiceError("rate-limit-secret", status_code=429),
                        429,
                        "rate-limit-secret",
                    ),
                    (
                        GeminiServiceError("upstream-secret", status_code=502),
                        502,
                        "upstream-secret",
                    ),
                ]
                for idx, (err, expected_status, forbidden_text) in enumerate(error_cases):
                    fake_gemini.error = err
                    res = client.post(
                        "/cache/query",
                        json={"question": f"Uncached failing astronomy question {idx}?"},
                    )
                    assert res.status_code == expected_status
                    assert forbidden_text not in res.text
                    assert client.get("/cache/stats").json()["cached_entries"] == 3
                fake_gemini.error = None

                # Also verify route guards against blank response from a non-raising service
                fake_gemini.responses = ["   "]
                empty_res = client.post(
                    "/cache/query",
                    json={"question": "Uncached blank response biology question?"},
                )
                assert empty_res.status_code == 502
                assert client.get("/cache/stats").json()["cached_entries"] == 3
                print("[PASS] Gemini errors (503, 429, 502, blank) never cached or leaked")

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
                    assert res.status_code == 422, (
                        f"Expected 422 for {path} {payload}, got {res.status_code}"
                    )
                print("[PASS] Input validation (422 for blank/whitespace/missing fields)")

            # 11. Simulated restart: new TestClient lifespan reloads entries from SQLite
            restart_gemini = FakeGeminiService(responses=["Should not be called"])
            app.dependency_overrides[get_gemini_service] = lambda: restart_gemini

            with TestClient(app) as restarted_client:
                restarted_stats = restarted_client.get("/cache/stats").json()
                assert restarted_stats == {
                    "total_queries": 0,
                    "cache_hits": 0,
                    "cache_misses": 0,
                    "hit_rate": 0.0,
                    "cached_entries": 3,
                }

                # Persisted exact entry hits without calling Gemini
                persisted_exact = restarted_client.post(
                    "/cache/query",
                    json={"question": "What is machine learning?"},
                )
                assert persisted_exact.status_code == 200
                assert persisted_exact.json() == {
                    "cache_hit": True,
                    "response": "Updated machine learning answer.",
                    "matched_question": "What is machine learning?",
                    "similarity": 1.0,
                }

                # Persisted entry hits semantically via rebuilt FAISS without calling Gemini
                persisted_semantic = restarted_client.post(
                    "/cache/query",
                    json={"question": "Tell me today's weather"},
                )
                assert persisted_semantic.status_code == 200
                assert persisted_semantic.json()["cache_hit"] is True
                assert persisted_semantic.json()["response"] == "Sunny and mild today."
                assert len(restart_gemini.calls) == 0
                print("[PASS] Simulated restart preserves entries, rebuilds FAISS, skips Gemini")

                # 12. Clear cache removes SQLite entries and resets stats
                clear_response = restarted_client.delete("/cache")
                assert clear_response.status_code == 200
                assert clear_response.json() == {
                    "message": "Cache cleared successfully",
                    "cached_entries": 0,
                }

                stats_after_clear = restarted_client.get("/cache/stats")
                assert stats_after_clear.status_code == 200
                assert stats_after_clear.json() == {
                    "total_queries": 0,
                    "cache_hits": 0,
                    "cache_misses": 0,
                    "hit_rate": 0.0,
                    "cached_entries": 0,
                }

            # 13. Restart after clear stays empty and calls Gemini on next query
            final_gemini = FakeGeminiService(responses=["Fresh response after cache clear."])
            app.dependency_overrides[get_gemini_service] = lambda: final_gemini

            with TestClient(app) as final_client:
                assert final_client.get("/cache/stats").json()["cached_entries"] == 0
                post_clear_query = final_client.post(
                    "/cache/query",
                    json={"question": "What is machine learning?"},
                )
                assert post_clear_query.status_code == 200
                assert post_clear_query.json() == {
                    "cache_hit": False,
                    "response": "Fresh response after cache clear.",
                    "matched_question": None,
                    "similarity": None,
                }
                assert len(final_gemini.calls) == 1
                print("[PASS] DELETE /cache persists across restart; next query calls Gemini")

            print("\nAll API tests passed!")
        finally:
            app.dependency_overrides.clear()
            if original_db_env is None:
                os.environ.pop("CACHE_DB_PATH", None)
            else:
                os.environ["CACHE_DB_PATH"] = original_db_env


if __name__ == "__main__":
    test_api_endpoints()
