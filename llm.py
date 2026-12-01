"""Thin LLM layer: one interface, one OpenAI-compatible implementation with retries."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import Settings
from .errors import LLMUnavailable


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string exactly as the model produced it


@dataclass
class AssistantTurn:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)

    def to_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        return msg


class LLM(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             tool_choice: Any = None) -> AssistantTurn: ...


class OpenAICompatLLM:
    """Works with OpenAI, Groq, Gemini (OpenAI-compat endpoint), Ollama, OpenRouter, ..."""

    MAX_ATTEMPTS = 4

    def __init__(self, settings: Settings, sleep=time.sleep):
        from openai import OpenAI  # imported lazily so tests don't need a key

        self.settings = settings
        self._sleep = sleep
        self.client = OpenAI(api_key=settings.api_key, base_url=settings.base_url,
                             timeout=settings.llm_timeout, max_retries=0)

    def chat(self, messages, tools=None, tool_choice=None) -> AssistantTurn:
        import openai

        kwargs: dict[str, Any] = dict(model=self.settings.model, messages=messages, temperature=0.2)
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        retryable = (openai.RateLimitError, openai.APIConnectionError,
                     openai.APITimeoutError, openai.InternalServerError)
        for attempt in range(self.MAX_ATTEMPTS):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except retryable as exc:
                if attempt == self.MAX_ATTEMPTS - 1:
                    raise LLMUnavailable(f"LLM unavailable after {self.MAX_ATTEMPTS} attempts: {exc}") from exc
                self._sleep(2 ** attempt)
            except openai.APIStatusError as exc:  # 400/401/404 etc. are not retryable
                raise LLMUnavailable(f"LLM request rejected ({exc.status_code}): {exc}") from exc
        if not resp.choices:
            raise LLMUnavailable("LLM returned no choices")
        msg = resp.choices[0].message
        calls = [ToolCall(tc.id, tc.function.name, tc.function.arguments or "{}")
                 for tc in (msg.tool_calls or [])]
        return AssistantTurn(content=msg.content, tool_calls=calls)
