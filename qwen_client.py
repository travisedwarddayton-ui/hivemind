"""Thin OpenAI-compatible client pointed at the local vLLM server.

Used by graph templates inside the canonical engineering workflow. Honours the
LangGraph imperative — execution-shaped intelligence lives on the local 4090,
not in a cloud API. Routes via the tailnet loopback for low latency.
"""

from __future__ import annotations

import os
from typing import Iterable

from openai import OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

LOCAL_BASE_URL = os.environ.get("QWEN_BASE_URL", "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("QWEN_MODEL", "qwen3-coder-30b")
# vLLM doesn't require auth on the tailnet; SDK still wants a value.
API_KEY = os.environ.get("QWEN_API_KEY", "local")


class QwenClient:
    def __init__(self, base_url: str = LOCAL_BASE_URL, model: str = MODEL) -> None:
        self._client = OpenAI(base_url=base_url, api_key=API_KEY)
        self.model = model
        self.completion_tokens = 0
        self.prompt_tokens = 0
        self.calls = 0

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=1, max=15),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.2,
        tools: list[dict] | None = None,
        response_format: dict | None = None,
    ) -> dict:
        """Single chat completion. Returns the raw OpenAI-shaped dict."""
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools is not None:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if response_format is not None:
            kwargs["response_format"] = response_format
        resp = self._client.chat.completions.create(**kwargs)
        u = resp.usage
        if u is not None:
            self.prompt_tokens += u.prompt_tokens or 0
            self.completion_tokens += u.completion_tokens or 0
        self.calls += 1
        # Return a plain dict so downstream code never depends on SDK objects.
        return resp.model_dump()

    def text(self, prompt: str, system: str | None = None, **kwargs) -> str:
        """Convenience — string in, string out."""
        msgs: list[dict] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        out = self.chat(msgs, **kwargs)
        return out["choices"][0]["message"]["content"] or ""

    def stats(self) -> dict:
        return {
            "model": self.model,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


_singleton: QwenClient | None = None


def get() -> QwenClient:
    global _singleton
    if _singleton is None:
        _singleton = QwenClient()
    return _singleton


if __name__ == "__main__":
    c = get()
    out = c.text("Reply with just the word: ok", max_tokens=8, temperature=0)
    print(f"qwen says: {out!r}")
    print(f"stats: {c.stats()}")
