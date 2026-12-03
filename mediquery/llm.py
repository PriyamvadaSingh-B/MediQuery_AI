"""Gemini access through LangChain, with readable errors."""
from __future__ import annotations

from typing import Any, Protocol


class LLMError(RuntimeError):
    """A model call failed. The message is safe to show to the user."""


class LLM(Protocol):
    def generate(self, messages: list[Any]) -> str: ...


def content_to_text(content: Any) -> str:
    """Gemini may return a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def friendly_error(exc: Exception, model: str, api_key: str = "") -> str:
    raw = str(exc)
    if api_key:
        raw = raw.replace(api_key, "***")
    lowered = raw.lower()
    if "api key" in lowered or "api_key" in lowered or "permission_denied" in lowered:
        return "Gemini rejected the API key. Check GOOGLE_API_KEY in your .env file."
    if "429" in raw or "resource_exhausted" in lowered or "quota" in lowered:
        return "Gemini rate limit or quota reached. Wait a minute and try again."
    if "404" in raw or "not_found" in lowered:
        return f"Model '{model}' is not available to this key. Set GEMINI_MODEL to another model."
    return f"Gemini request failed: {raw[:300]}"


class GeminiLLM:
    def __init__(self, api_key: str, model: str) -> None:
        if not api_key:
            raise LLMError("No Gemini API key configured.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.model = model
        self._api_key = api_key
        # Sampling parameters (temperature, top_p, top_k) are deliberately not set:
        # Google has deprecated them for recent Gemini models.
        self._client = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            max_output_tokens=4096,
            timeout=60,
            max_retries=3,
        )

    def generate(self, messages: list[Any]) -> str:
        try:
            response = self._client.invoke(messages)
        except Exception as exc:
            raise LLMError(friendly_error(exc, self.model, self._api_key)) from exc
        text = content_to_text(response.content).strip()
        if not text:
            raise LLMError("Gemini returned an empty response (possibly blocked or truncated).")
        return text
