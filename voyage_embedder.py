"""Shared Voyage AI embedder used by every Hivemind workflow.

Configuration (env, dotenv, or ~/.config/hivemind/voyage.env):
    VOYAGE_API_KEY     — required
    VOYAGE_MODEL       — defaults to "voyage-3-large"
    VOYAGE_DIM         — defaults to 2048 (max for voyage-3-large / voyage-code-3)
    VOYAGE_INPUT_TYPE  — "document" (default) or "query"

Why a shared module: every workflow (chat persist, project indexer, memory
consolidation, future agents) embeds against the same model. Centralising it
means a single retry/batch policy and one rate-limit accounting surface.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from voyageai import Client
from voyageai.error import APIConnectionError, RateLimitError, ServerError

# Load the secrets file (chmod 600 ~/.config/hivemind/voyage.env) if present.
_SECRET = Path.home() / ".config" / "hivemind" / "voyage.env"
if _SECRET.exists():
    load_dotenv(_SECRET, override=False)

DEFAULT_MODEL = os.environ.get("VOYAGE_MODEL", "voyage-3-large")
DEFAULT_DIM = int(os.environ.get("VOYAGE_DIM", "2048"))
DEFAULT_INPUT_TYPE = os.environ.get("VOYAGE_INPUT_TYPE", "document")

# Voyage's request cap is 128 inputs and 120K tokens per call. We do dynamic
# batching: cap by both count AND estimated total chars (chars/4 ≈ tokens
# for code/text; we use a conservative 3.2 char/token estimate to leave
# headroom). DEFAULT_BATCH is the hard count cap; DEFAULT_CHAR_BUDGET is the
# per-call char budget that maps to ~95K tokens (well under the 120K limit).
# Code can be as dense as ~1.5 chars/token. 120K chars ÷ 1.5 ≈ 80K tokens,
# safely under the 120K cap. Most real corpus runs closer to 3 chars/token,
# so this is conservative — but Voyage rejects the whole batch on overage,
# so we err on the safe side.
DEFAULT_BATCH = 64
DEFAULT_CHAR_BUDGET = 120_000


class VoyageEmbedder:
    """Thin wrapper around the Voyage SDK with batching + retries."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        dim: int = DEFAULT_DIM,
        input_type: str = DEFAULT_INPUT_TYPE,
        batch_size: int = DEFAULT_BATCH,
        char_budget: int = DEFAULT_CHAR_BUDGET,
    ) -> None:
        if not os.environ.get("VOYAGE_API_KEY"):
            raise RuntimeError(
                "VOYAGE_API_KEY not set. Add it to ~/.config/hivemind/voyage.env "
                "or export it before invoking workflows."
            )
        self.model = model
        self.dim = dim
        self.input_type = input_type
        self.batch_size = batch_size
        self.char_budget = char_budget
        self._client = Client()
        self.tokens_used = 0
        self.calls = 0

    @retry(
        retry=retry_if_exception_type((RateLimitError, ServerError, APIConnectionError)),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        stop=stop_after_attempt(6),
        reraise=True,
    )
    def _embed_batch(self, texts: list[str], input_type: str) -> list[list[float]]:
        resp = self._client.embed(
            texts=texts,
            model=self.model,
            input_type=input_type,
            output_dimension=self.dim,
        )
        self.tokens_used += resp.total_tokens
        self.calls += 1
        return resp.embeddings

    def embed(
        self,
        texts: Iterable[str],
        input_type: str | None = None,
    ) -> list[list[float]]:
        """Embed an iterable of strings; returns list of float vectors of length `dim`."""
        items = list(texts)
        if not items:
            return []
        # Voyage rejects empty strings; substitute a single space so positions align.
        items = [t if t.strip() else " " for t in items]
        it = input_type or self.input_type

        # Dynamic batching: respect Voyage's dual cap (128 items, 120K tokens/req).
        # Build batches that fit both `batch_size` items and `char_budget` chars.
        out: list[list[float]] = []
        batch: list[str] = []
        batch_chars = 0
        for t in items:
            tl = len(t)
            if batch and (len(batch) >= self.batch_size or batch_chars + tl > self.char_budget):
                out.extend(self._embed_batch(batch, it))
                batch, batch_chars = [], 0
            # Defensive: cap an individual row so a single huge row can't bust the budget.
            if tl > self.char_budget:
                t = t[: self.char_budget]
                tl = len(t)
            batch.append(t)
            batch_chars += tl
        if batch:
            out.extend(self._embed_batch(batch, it))
        return out

    def stats(self) -> dict:
        return {
            "model": self.model,
            "dim": self.dim,
            "calls": self.calls,
            "tokens_used": self.tokens_used,
        }


_singleton: VoyageEmbedder | None = None


def get() -> VoyageEmbedder:
    """Process-wide singleton — re-uses the SDK client across nodes/workflows."""
    global _singleton
    if _singleton is None:
        _singleton = VoyageEmbedder()
    return _singleton


if __name__ == "__main__":
    e = get()
    vecs = e.embed(["hello world", "def foo(x): return x*2"], input_type="document")
    print(f"got {len(vecs)} vectors of dim {len(vecs[0])}")
    print(f"stats: {e.stats()}")
