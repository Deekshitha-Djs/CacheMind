from types import SimpleNamespace
from unittest.mock import patch

from google.genai import errors

from app.services.gemini_service import (
    DEFAULT_GEMINI_MODEL,
    GeminiConfigurationError,
    GeminiService,
    GeminiServiceError,
)


class FakeModels:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def generate_content(self, *, model: str, contents: str):
        self.calls.append({"model": model, "contents": contents})
        if self.error is not None:
            raise self.error
        return self.result


class FakeClient:
    def __init__(self, result=None, error=None):
        self.models = FakeModels(result=result, error=error)


def _assert_raises(exc_type, fn, label):
    try:
        fn()
    except exc_type as exc:
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} for {label}")


def test_gemini_service_success_and_defaults():
    # Uses default model when GEMINI_MODEL is unset
    with patch.dict("os.environ", {"GEMINI_API_KEY": "fake-key"}, clear=True):
        fake_client = FakeClient(result=SimpleNamespace(text="  Generated answer.  "))
        service = GeminiService(client=fake_client)
        assert service.model == DEFAULT_GEMINI_MODEL == "gemini-3.8-flash"

        output = service.generate_response("  What is semantic caching?  ")
        assert output == "Generated answer."
        assert fake_client.models.calls == [
            {
                "model": "gemini-3.8-flash",
                "contents": "What is semantic caching?",
            }
        ]

    # Reads custom GEMINI_MODEL from environment
    with patch.dict(
        "os.environ",
        {"GEMINI_API_KEY": "fake-key", "GEMINI_MODEL": "  custom-gemini-model  "},
        clear=True,
    ):
        fake_client = FakeClient(result=SimpleNamespace(text="Hello"))
        service = GeminiService(client=fake_client)
        assert service.model == "custom-gemini-model"
        assert service.generate_response("Hi") == "Hello"
        assert fake_client.models.calls[0]["model"] == "custom-gemini-model"

    print("[PASS] GeminiService success and env configuration")


def test_gemini_service_validation_and_errors():
    # Missing/blank API key raises GeminiConfigurationError lazily on call
    with patch.dict("os.environ", {}, clear=True):
        service = GeminiService()
        _assert_raises(
            GeminiConfigurationError,
            lambda: service.generate_response("Hello"),
            "missing GEMINI_API_KEY",
        )

    # Blank GEMINI_MODEL raises GeminiConfigurationError
    with patch.dict(
        "os.environ",
        {"GEMINI_API_KEY": "secret-key", "GEMINI_MODEL": "   "},
        clear=True,
    ):
        fake_client = FakeClient(result=SimpleNamespace(text="ok"))
        service = GeminiService(client=fake_client)
        _assert_raises(
            GeminiConfigurationError,
            lambda: service.generate_response("Hello"),
            "blank GEMINI_MODEL",
        )
        assert fake_client.models.calls == []

    # Invalid prompts raise ValueError without calling client
    fake_client = FakeClient(result=SimpleNamespace(text="ok"))
    service = GeminiService(client=fake_client)
    for bad_prompt in ("", "   \n\t  ", None, 123):
        _assert_raises(
            ValueError,
            lambda p=bad_prompt: service.generate_response(p),
            f"prompt={bad_prompt!r}",
        )
    assert fake_client.models.calls == []

    # Rate limit APIError (429) maps to GeminiServiceError(status_code=429) without leaking raw details
    rate_limit_error = errors.APIError(429, {"error": {"message": "secret-token-leak"}})
    service_429 = GeminiService(client=FakeClient(error=rate_limit_error))
    err_429 = _assert_raises(
        GeminiServiceError,
        lambda: service_429.generate_response("Hello"),
        "APIError 429",
    )
    assert err_429.status_code == 429
    assert "secret-token-leak" not in str(err_429)

    # Other APIError (500) maps to GeminiServiceError(status_code=502) without leaking raw details
    server_error = errors.APIError(500, {"error": {"message": "internal-secret"}})
    service_500 = GeminiService(client=FakeClient(error=server_error))
    err_500 = _assert_raises(
        GeminiServiceError,
        lambda: service_500.generate_response("Hello"),
        "APIError 500",
    )
    assert err_500.status_code == 502
    assert "internal-secret" not in str(err_500)

    # Unexpected client exception is sanitized
    service_generic = GeminiService(
        client=FakeClient(error=RuntimeError("API_KEY=do-not-leak"))
    )
    err_generic = _assert_raises(
        GeminiServiceError,
        lambda: service_generic.generate_response("Hello"),
        "unexpected exception",
    )
    assert err_generic.status_code == 502
    assert "do-not-leak" not in str(err_generic)

    # Empty / None / whitespace-only response.text raises GeminiServiceError
    for bad_text in (None, "", "   \n  ", 42):
        service_empty = GeminiService(client=FakeClient(result=SimpleNamespace(text=bad_text)))
        err_empty = _assert_raises(
            GeminiServiceError,
            lambda s=service_empty: s.generate_response("Hello"),
            f"response.text={bad_text!r}",
        )
        assert err_empty.status_code == 502

    print("[PASS] GeminiService validation and sanitized error handling")


if __name__ == "__main__":
    test_gemini_service_success_and_defaults()
    test_gemini_service_validation_and_errors()
