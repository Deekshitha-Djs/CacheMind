import logging
import os
import threading

from google import genai
from google.genai import errors

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


class GeminiConfigurationError(RuntimeError):
    """Raised when Gemini API configuration is missing or invalid."""


class GeminiServiceError(RuntimeError):
    """Raised when generating a response from Gemini fails."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class GeminiService:

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client=None,
    ):
        raw_api_key = os.getenv("GEMINI_API_KEY") if api_key is None else api_key
        self._api_key = raw_api_key.strip() if isinstance(raw_api_key, str) else ""

        raw_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) if model is None else model
        self.model = raw_model.strip() if isinstance(raw_model, str) else ""

        self._client = client
        self._client_lock = threading.Lock()

    @staticmethod
    def _validate_prompt(prompt) -> str:
        if not isinstance(prompt, str):
            raise ValueError("Prompt must be a non-empty string.")

        cleaned = prompt.strip()
        if not cleaned:
            raise ValueError("Prompt must not be empty or whitespace-only.")

        return cleaned

    def _validate_model(self) -> str:
        if not self.model:
            raise GeminiConfigurationError("Gemini model is not configured.")
        return self.model

    def _get_client(self):
        if self._client is not None:
            return self._client

        with self._client_lock:
            if self._client is not None:
                return self._client

            if not self._api_key:
                raise GeminiConfigurationError("Gemini API key is not configured.")

            self._client = genai.Client(api_key=self._api_key)
            return self._client

    def generate_response(self, prompt: str) -> str:
        cleaned_prompt = self._validate_prompt(prompt)
        model = self._validate_model()
        client = self._get_client()

        try:
            response = client.models.generate_content(
                model=model,
                contents=cleaned_prompt,
            )
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            logger.error(
                "Gemini API request failed (error_type=%s, code=%s)",
                type(exc).__name__,
                code,
            )
            if code == 429:
                raise GeminiServiceError(
                    "Gemini API rate limit exceeded. Please try again later.",
                    status_code=429,
                ) from None
            raise GeminiServiceError(
                "Failed to generate a response from Gemini.",
                status_code=502,
            ) from None
        except Exception as exc:
            logger.error(
                "Unexpected Gemini client error (error_type=%s)",
                type(exc).__name__,
            )
            raise GeminiServiceError(
                "Failed to generate a response from Gemini.",
                status_code=502,
            ) from None

        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            logger.error("Gemini returned an empty or invalid response.")
            raise GeminiServiceError(
                "Gemini returned an empty or invalid response.",
                status_code=502,
            )

        return text.strip()
