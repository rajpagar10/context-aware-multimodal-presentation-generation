from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

from .errors import DependencyUnavailableError, PipelineError


class TextGenerationBackend(Protocol):
    """Small provider-neutral boundary for future LLM backends."""

    name: str

    def generate(self, *, system_prompt: str, user_prompt: str) -> str: ...


def _is_socket_permission_denied(exc: Exception) -> bool:
    pending: list[object] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if getattr(current, "winerror", None) == 10013:
            return True
        message = str(current).casefold()
        if "winerror 10013" in message or "access a socket in a way forbidden" in message:
            return True
        for nested in (
            getattr(current, "__cause__", None),
            getattr(current, "__context__", None),
            getattr(current, "reason", None),
        ):
            if nested is not None:
                pending.append(nested)
    return False


def _network_permission_error(provider: str) -> PipelineError:
    return PipelineError(
        f"{provider} connection was blocked by the local execution environment (Windows error 10013). "
        "The Python process running the UI needs outbound HTTPS access to the configured LLM host. "
        "Restart demo.py from a terminal with network access; pipeline workers inherit the server's restrictions.",
        stage="llm_connection",
    )


def load_project_env(env_path: str | Path | None = None) -> None:
    """Load missing environment variables from this project’s .env file.

    This deliberately supports the simple KEY=value format used by the CLI,
    without logging or returning secret values. Existing process variables
    always take precedence.
    """
    path = Path(env_path) if env_path is not None else Path(__file__).resolve().parent.parent / ".env"
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key or key in os.environ:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ[key] = value


class OpenAICompatibleBackend:
    """Uses the broadly supported /chat/completions contract via stdlib HTTP."""

    name = "openai_compatible_api"

    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str | None = None):
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or "").rstrip("/")
        self.model = model or os.getenv("LLM_MODEL")
        if not self.api_key or not self.base_url or not self.model:
            raise DependencyUnavailableError(
                "API narration/planning requires LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL environment variables.",
                stage="llm_configuration",
            )

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            "temperature": 0,
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=payload,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}, method="POST",
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    body = json.loads(response.read().decode("utf-8"))
                return str(body["choices"][0]["message"]["content"]).strip()
            except urllib.error.HTTPError as exc:
                response_text = exc.read().decode("utf-8", errors="replace")
                detail = self._http_error_detail(response_text) or exc.reason
                if exc.code in {429, 500, 502, 503, 504} and attempt < 2:
                    time.sleep(1 * (2 ** attempt))
                    continue
                raise PipelineError(
                    f"LLM API returned HTTP {exc.code}: {detail}", stage="llm_generation"
                ) from exc
            except TimeoutError as exc:
                raise PipelineError(
                    "LLM API request timed out after 60 seconds. The provider may be overloaded; retry later or select another available model.",
                    stage="llm_generation",
                ) from exc
            except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
                if _is_socket_permission_denied(exc):
                    raise _network_permission_error("LLM API") from exc
                raise PipelineError(f"LLM API request failed: {exc}", stage="llm_generation") from exc

    @staticmethod
    def _http_error_detail(response_text: str) -> str | None:
        """Extract a concise provider error without exposing request headers."""
        try:
            payload = json.loads(response_text)
        except json.JSONDecodeError:
            return response_text.strip()[:500] or None
        if not isinstance(payload, dict):
            return None
        error = payload.get("error", payload)
        if isinstance(error, dict):
            message = error.get("message") or error.get("status")
            return str(message)[:500] if message else None
        return str(error)[:500] if error else None


class GoogleGenAIBackend:
    """Gemini Developer API adapter using Google's supported Python SDK."""

    name = "google_genai_sdk"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.model = model or os.getenv("LLM_MODEL")
        if not self.api_key or not self.model:
            raise DependencyUnavailableError(
                "Gemini narration requires LLM_API_KEY and LLM_MODEL environment variables.",
                stage="llm_configuration",
            )
        try:
            from google import genai
        except ImportError as exc:
            raise DependencyUnavailableError(
                "Gemini narration requires google-genai. Install requirements-llm.txt.",
                stage="llm_configuration",
            ) from exc
        self._client = genai.Client(api_key=self.api_key)

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        from google.genai import types

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=0),
            )
            content = response.text
            if not content or not content.strip():
                raise PipelineError("Gemini returned an empty narration response.", stage="llm_generation")
            return content.strip()
        except PipelineError:
            raise
        except Exception as exc:
            if _is_socket_permission_denied(exc):
                raise _network_permission_error("Gemini") from exc
            raise PipelineError(f"Gemini API request failed: {exc}", stage="llm_generation") from exc


class FilePromptBackend:
    """Useful for reproducible experiments: reads a prepared answer from a file."""

    name = "file_prompt"

    def __init__(self, response_path: str | Path):
        self.response_path = Path(response_path)

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        return self.response_path.read_text(encoding="utf-8")
