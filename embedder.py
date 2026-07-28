"""Unified Hivemind embedder: Voyage primary (2048-dim), local Qwen fallback (4096-dim).

Why this exists
---------------
A single LanceDB table has ONE fixed embedding dimension. Voyage
(`voyage-3-large`) emits 2048-dim vectors; the local `Qwen3-Embedding-8B`
emits 4096-dim. You therefore cannot fall back *per batch* — a store built on
Voyage stays 2048, a store built on Qwen stays 4096. The backend is chosen
ONCE per store and pinned in a marker file next to the LanceDB dir.

Selection (`HIVEMIND_EMBEDDER` env): ``auto`` (default) | ``voyage`` | ``qwen``.
  - If the marker file exists, its backend is authoritative (fail-closed if
    that backend is unavailable — we never write mismatched dims).
  - Otherwise ``auto`` probes Voyage with a tiny embed; success -> Voyage,
    failure -> Qwen. The choice is written to the marker so every later
    process (live Stop hook, hourly jobs) agrees.

The user's rule "if Voyage fails, use Qwen 4096" is honoured at *build* time:
a fresh store built while Voyage is down comes up on Qwen 4096. A store
already built on Voyage will fail-closed if Voyage later dies (rather than
silently corrupting the table with 4096-dim rows) — rebuild explicitly with
``HIVEMIND_EMBEDDER=qwen`` to migrate dimensions.

NOTE: the Qwen backend needs ~16 GB of VRAM. If vLLM is holding the 4090 it
will OOM — stop vLLM first.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

_URI = os.environ.get("HIVEMIND_URI", "/mnt/projects/Deathstar-Lakehouse/lance/Hivemind")
_MODE = os.environ.get("HIVEMIND_EMBEDDER", "auto").lower()

# Qwen query instruction (documents are embedded without a prompt).
_QWEN_QUERY_INSTRUCT = (
    "Instruct: Given a search query, retrieve relevant passages\nQuery: "
)


def _marker_path() -> Path | None:
    """Marker lives inside the local store dir. None for non-local (gs://) URIs."""
    if "://" in _URI:
        return None
    return Path(_URI) / ".embedder"


def _read_marker() -> str | None:
    p = _marker_path()
    if p and p.exists():
        return p.read_text().strip().split(":", 1)[0]  # "voyage" | "qwen"
    return None


def _write_marker(backend: str, model: str, dim: int) -> None:
    p = _marker_path()
    if p is None:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"{backend}:{model}:{dim}\n")


# ───────────────────────── backends ─────────────────────────

class _VoyageBackend:
    backend = "voyage"

    def __init__(self):
        import voyage_embedder
        self._impl = voyage_embedder.get()
        self.model = self._impl.model
        self.dim = self._impl.dim

    @property
    def tokens_used(self) -> int:
        return self._impl.tokens_used

    def embed(self, texts, input_type="document"):
        return self._impl.embed(texts, input_type=input_type)


class _QwenBackend:
    backend = "qwen"
    MODEL_ID = "Qwen/Qwen3-Embedding-8B"

    def __init__(self):
        os.environ.setdefault("HF_HOME", "/mnt/projects/cache/huggingface")
        from sentence_transformers import SentenceTransformer
        self._st = SentenceTransformer(
            self.MODEL_ID,
            model_kwargs={"torch_dtype": "bfloat16"},
            device="cuda",
        )
        self.model = "qwen3-embedding-8b"
        self.dim = int(self._st.get_sentence_embedding_dimension())  # 4096
        self.tokens_used = 0

    def embed(self, texts, input_type="document"):
        prompt = _QWEN_QUERY_INSTRUCT if input_type == "query" else None
        vecs = self._st.encode(
            list(texts),
            prompt=prompt,
            normalize_embeddings=True,
            batch_size=16,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [v.astype("float32").tolist() for v in vecs]


def _probe_voyage() -> "_VoyageBackend | None":
    try:
        b = _VoyageBackend()
        b.embed(["ping"], input_type="document")
        return b
    except Exception:
        return None


@lru_cache(maxsize=1)
def get():
    """Return the pinned/selected embedder singleton and persist the choice."""
    pinned = _read_marker() if _MODE == "auto" else _MODE

    if pinned == "voyage":
        b = _VoyageBackend()          # fail-closed if Voyage is down
    elif pinned == "qwen":
        b = _QwenBackend()
    else:  # auto, no marker yet — probe Voyage, else Qwen
        b = _probe_voyage() or _QwenBackend()

    _write_marker(b.backend, b.model, b.dim)
    return b


def active_dim() -> int:
    return get().dim


def active_model() -> str:
    return get().model
