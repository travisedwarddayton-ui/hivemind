"""LangGraph workflow that persists Claude Code chat transcripts into Hivemind.

Triggered by the Claude Code Stop hook. Reads the hook payload on stdin:
    {"session_id": "...", "transcript_path": "...", "cwd": "...", ...}

Pipeline (StateGraph):
    START
        load_state    -- read last byte offset for this session
        tail_transcript -- read new JSONL bytes, parse user/assistant records
      ↘ (no new bytes? END)
        flatten_chunk -- flatten each record to text, chunk by tokens
      ↘ (no chunks? save_offset)
        embed         -- Qwen3-Embedding-8B (4096-dim, bf16, CUDA)
        upsert        -- merge_insert into LanceDB chat_messages
        save_offset
    END

State checkpoints are persisted to SQLite so a failed node can resume on the
next invocation with the embeddings (or whatever upstream artefact already
exists) intact — see [[feedback-langgraph-imperative]].
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
import uuid as _uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, TypedDict

import lancedb
import pyarrow as pa
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

import voyage_embedder

URI = "gs://hivemind-travis-memory-eu/"
TABLE = "chat_messages"
MODEL_NAME = voyage_embedder.DEFAULT_MODEL
EMBED_DIM = voyage_embedder.DEFAULT_DIM
CHUNK_TOKENS = 512
STATE_DIR = Path.home() / ".claude" / "cache" / "hivemind-chat-state"
LOG_PATH = STATE_DIR / "ingest.log"
CHECKPOINT_DB = STATE_DIR / "checkpoints.sqlite"


def log(msg: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    with LOG_PATH.open("a") as f:
        f.write(f"{ts} {msg}\n")


# ───────────────────────── helpers ─────────────────────────

def parse_ts(s: str | None) -> datetime:
    if not s:
        return datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return datetime.now(timezone.utc)


def flatten_message(rec: dict) -> tuple[str, list[str], str | None]:
    msg = rec.get("message") or {}
    content = msg.get("content")
    model = msg.get("model")
    if isinstance(content, str):
        return content, ["text"], model
    parts: list[str] = []
    types: list[str] = []
    for block in content or []:
        bt = block.get("type")
        types.append(bt)
        if bt == "text":
            parts.append(block.get("text", ""))
        elif bt == "thinking":
            parts.append(f"[thinking]\n{block.get('thinking', '')}")
        elif bt == "tool_use":
            try:
                inp = json.dumps(block.get("input", {}), ensure_ascii=False)
            except Exception:
                inp = str(block.get("input"))
            parts.append(f"[tool_use:{block.get('name')}]\n{inp}")
        elif bt == "tool_result":
            tc = block.get("content")
            if isinstance(tc, list):
                tc = "\n".join(
                    (b.get("text") or "") if isinstance(b, dict) else str(b) for b in tc
                )
            parts.append(f"[tool_result]\n{tc}")
    return "\n\n".join(p for p in parts if p), types, model


def chunk_by_tokens(tokenizer, text: str, n: int) -> list[tuple[str, int]]:
    if not text.strip():
        return []
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= n:
        return [(text, len(ids))]
    out = []
    for i in range(0, len(ids), n):
        sub = ids[i : i + n]
        out.append((tokenizer.decode(sub, skip_special_tokens=True), len(sub)))
    return out


def ensure_table(db: lancedb.DBConnection) -> "lancedb.Table":
    existing = getattr(db.list_tables(), "tables", None) or []
    if TABLE in existing:
        return db.open_table(TABLE)
    schema = pa.schema([
        pa.field("id", pa.string()),
        pa.field("session_id", pa.string()),
        pa.field("message_uuid", pa.string()),
        pa.field("parent_uuid", pa.string()),
        pa.field("chunk_index", pa.int32()),
        pa.field("chunk_count", pa.int32()),
        pa.field("role", pa.string()),
        pa.field("content_types", pa.list_(pa.string())),
        pa.field("cwd", pa.string()),
        pa.field("git_branch", pa.string()),
        pa.field("ts", pa.timestamp("us", tz="UTC")),
        pa.field("token_count", pa.int32()),
        pa.field("text", pa.string()),
        pa.field("model", pa.string()),
        pa.field("embedding", pa.list_(pa.float32(), EMBED_DIM)),
        pa.field("created_at", pa.timestamp("us", tz="UTC")),
    ])
    return db.create_table(TABLE, schema=schema)


# ───────────────────────── graph state ─────────────────────────

class ChatState(TypedDict, total=False):
    session_id: str
    transcript_path: str
    cwd: str
    last_offset: int
    new_offset: int
    raw_records: list[dict]
    chunks: list[dict]          # per-chunk metadata (no embedding yet)
    chunk_texts: list[str]      # parallel to `chunks`
    embeddings: list[list[float]]
    rows_written: int
    status: str                 # "ok" | "noop:..." | "error:..."


# ───────────────────────── nodes ─────────────────────────

def node_load_state(state: ChatState) -> ChatState:
    sid = state["session_id"]
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    f = STATE_DIR / f"{sid}.offset"
    try:
        return {"last_offset": int(f.read_text().strip())}
    except (FileNotFoundError, ValueError):
        return {"last_offset": 0}


def node_tail_transcript(state: ChatState) -> ChatState:
    path = Path(state["transcript_path"])
    if not path.exists():
        return {"status": "noop:no_transcript", "raw_records": [], "new_offset": state.get("last_offset", 0)}
    size = path.stat().st_size
    last = state.get("last_offset", 0)
    if size <= last:
        return {"status": "noop:no_new_bytes", "raw_records": [], "new_offset": last}
    with path.open("rb") as f:
        f.seek(last)
        new = f.read()
    records: list[dict] = []
    for line in new.splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("type") not in ("user", "assistant"):
            continue
        if rec.get("isSidechain"):
            continue
        records.append(rec)
    return {"raw_records": records, "new_offset": last + len(new)}


def node_flatten_chunk(state: ChatState) -> ChatState:
    # Chunking uses a simple char-based heuristic now that embedding is a
    # cloud API call — Voyage tokenises server-side and we don't need the
    # local model just to count tokens. Voyage's max input is 32K tokens per
    # row; we stay well under by capping at CHUNK_TOKENS * ~4 chars per token.
    char_cap = CHUNK_TOKENS * 4

    chunks: list[dict] = []
    texts: list[str] = []
    sid = state["session_id"]
    for rec in state.get("raw_records", []):
        text, ctypes, rec_model = flatten_message(rec)
        if not text.strip():
            continue
        # Sliding char-window. Real token counts come back from Voyage's usage.
        parts = (
            [(text, len(text) // 4)]
            if len(text) <= char_cap
            else [
                (text[i : i + char_cap], char_cap // 4)
                for i in range(0, len(text), char_cap)
            ]
        )
        for i, (ctext, tk) in enumerate(parts):
            chunks.append({
                "id": f"{sid}:{rec.get('uuid','?')}:{i}",
                "session_id": sid,
                "message_uuid": rec.get("uuid", ""),
                "parent_uuid": rec.get("parentUuid") or "",
                "chunk_index": i,
                "chunk_count": -1,  # patched after loop
                "role": (rec.get("message") or {}).get("role") or rec.get("type"),
                "content_types": ctypes,
                "cwd": rec.get("cwd", ""),
                "git_branch": rec.get("gitBranch") or "",
                "ts": parse_ts(rec.get("timestamp")),
                "token_count": tk,
                "text": ctext,
                "model": rec_model or "",
            })
            texts.append(ctext)
    # Patch chunk_count per message_uuid.
    counts: dict[str, int] = {}
    for c in chunks:
        counts[c["message_uuid"]] = counts.get(c["message_uuid"], 0) + 1
    for c in chunks:
        c["chunk_count"] = counts[c["message_uuid"]]
    return {"chunks": chunks, "chunk_texts": texts}


def node_embed(state: ChatState) -> ChatState:
    texts = state.get("chunk_texts", [])
    if not texts:
        return {"embeddings": []}
    t0 = time.time()
    embedder = voyage_embedder.get()
    vecs = embedder.embed(texts, input_type="document")
    log(
        f"[{state['session_id']}] embed: {len(texts)} chunks in {time.time()-t0:.1f}s "
        f"tokens={embedder.tokens_used} via {embedder.model}@{embedder.dim}"
    )
    return {"embeddings": vecs}


def node_upsert(state: ChatState) -> ChatState:
    rows = []
    now = datetime.now(timezone.utc)
    for c, v in zip(state["chunks"], state["embeddings"]):
        c["embedding"] = v
        c["created_at"] = now
        rows.append(c)
    if not rows:
        return {"rows_written": 0}
    db = lancedb.connect(URI)
    table = ensure_table(db)
    (
        table.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute(rows)
    )
    return {"rows_written": len(rows)}


def node_save_offset(state: ChatState) -> ChatState:
    sid = state["session_id"]
    off = state.get("new_offset", state.get("last_offset", 0))
    (STATE_DIR / f"{sid}.offset").write_text(str(off))
    status = state.get("status") or "ok"
    log(
        f"[{sid}] {status} rows={state.get('rows_written', 0)} "
        f"offset={state.get('last_offset', 0)}->{off}"
    )
    return {"status": status}


# ───────────────────────── conditional edges ─────────────────────────

def has_new_records(state: ChatState) -> str:
    return "flatten_chunk" if state.get("raw_records") else "save_offset"


def has_chunks(state: ChatState) -> str:
    return "embed" if state.get("chunk_texts") else "save_offset"


# ───────────────────────── graph build ─────────────────────────

def build_graph(checkpointer):
    g = StateGraph(ChatState)
    g.add_node("load_state", node_load_state)
    g.add_node("tail_transcript", node_tail_transcript)
    g.add_node("flatten_chunk", node_flatten_chunk)
    g.add_node("embed", node_embed)
    g.add_node("upsert", node_upsert)
    g.add_node("save_offset", node_save_offset)

    g.add_edge(START, "load_state")
    g.add_edge("load_state", "tail_transcript")
    g.add_conditional_edges("tail_transcript", has_new_records,
                            {"flatten_chunk": "flatten_chunk", "save_offset": "save_offset"})
    g.add_conditional_edges("flatten_chunk", has_chunks,
                            {"embed": "embed", "save_offset": "save_offset"})
    g.add_edge("embed", "upsert")
    g.add_edge("upsert", "save_offset")
    g.add_edge("save_offset", END)
    return g.compile(checkpointer=checkpointer)


# ───────────────────────── entrypoint ─────────────────────────

def main() -> int:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        payload = {}

    session_id = payload.get("session_id") or ""
    transcript_path = payload.get("transcript_path") or ""
    if not transcript_path and session_id:
        guess = Path.home() / ".claude" / "projects" / "-home-deathstar" / f"{session_id}.jsonl"
        if guess.exists():
            transcript_path = str(guess)
    if not transcript_path or not Path(transcript_path).exists():
        log(f"skip: no transcript for session={session_id!r}")
        return 0

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    # New thread per invocation: we use the offset file for incrementality;
    # the checkpoint thread is for resuming a single run mid-graph after a fault.
    thread_id = f"chat:{session_id}:{_uuid.uuid4().hex[:8]}"
    graph = build_graph(checkpointer)

    initial: ChatState = {
        "session_id": session_id,
        "transcript_path": transcript_path,
        "cwd": payload.get("cwd", ""),
    }
    final = graph.invoke(initial, config={"configurable": {"thread_id": thread_id}})
    log(f"[{session_id}] final status={final.get('status')} rows={final.get('rows_written', 0)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        try:
            log(f"ERROR: {type(e).__name__}: {e}")
        except Exception:
            pass
        sys.exit(1)
