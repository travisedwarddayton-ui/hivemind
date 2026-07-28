"""LangGraph one-shot migration — re-embed every Hivemind table currently on
4096-dim Qwen vectors onto 2048-dim Voyage (voyage-3-large) vectors.

Tables in scope (configured via TABLES below):
    chat_messages   — embed `text`
    project_files   — embed `text`
    memories        — embed `summary + content`

Pipeline (StateGraph), one iteration per table:
    START → init → select_table → backup → read → embed → write_stage →
            verify → swap → loop_or_done

Each table goes through the full backup → stage → swap dance, so a failure
on table N never corrupts tables already finished. Backups land in
gs://hivemind-travis-memory-eu/_archive/<table>_pre_voyage_<utc>.lance/.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
import uuid as _uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypedDict

import lancedb
import pyarrow as pa
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

import voyage_embedder

URI = os.environ.get("HIVEMIND_URI", "/mnt/projects/Deathstar-Lakehouse/lance/Hivemind")
STATE_DIR = Path.home() / ".claude" / "cache" / "hivemind-reembed"
LOG_PATH = STATE_DIR / "reembed.log"
CHECKPOINT_DB = STATE_DIR / "checkpoints.sqlite"


def log(msg: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    line = f"{ts} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


# ───────────────────── per-table schema + text adapter ─────────────────────

def text_for_chat(r: dict) -> str:
    return r.get("text") or " "


def text_for_project(r: dict) -> str:
    return r.get("text") or " "


def text_for_memory(r: dict) -> str:
    s = (r.get("summary") or "").strip()
    c = (r.get("content") or "").strip()
    return (s + "\n\n" + c).strip() or " "


def schema_chat() -> pa.Schema:
    return pa.schema([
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
        pa.field("embedding", pa.list_(pa.float32(), voyage_embedder.DEFAULT_DIM)),
        pa.field("created_at", pa.timestamp("us", tz="UTC")),
    ])


def schema_project() -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("workspace", pa.string()),
        pa.field("abs_path", pa.string()),
        pa.field("rel_path", pa.string()),
        pa.field("file_name", pa.string()),
        pa.field("mime_type", pa.string()),
        pa.field("language", pa.string()),
        pa.field("chunk_index", pa.int32()),
        pa.field("chunk_count", pa.int32()),
        pa.field("token_count", pa.int32()),
        pa.field("file_size", pa.int64()),
        pa.field("file_mtime", pa.timestamp("us", tz="UTC")),
        pa.field("content_sha256", pa.string()),
        pa.field("text", pa.string()),
        pa.field("model", pa.string()),
        pa.field("embedding", pa.list_(pa.float32(), voyage_embedder.DEFAULT_DIM)),
        pa.field("created_at", pa.timestamp("us", tz="UTC")),
        pa.field("updated_at", pa.timestamp("us", tz="UTC")),
    ])


def schema_memory() -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("workspace", pa.string()),
        pa.field("kind", pa.string()),
        pa.field("summary", pa.string()),
        pa.field("content", pa.string()),
        pa.field("status", pa.string()),
        pa.field("thoughts", pa.string()),
        pa.field("thoughts_summary", pa.string()),
        pa.field("tags", pa.list_(pa.string())),
        pa.field("source_files", pa.list_(pa.string())),
        pa.field("created_at", pa.timestamp("us", tz="UTC")),
        pa.field("updated_at", pa.timestamp("us", tz="UTC")),
        pa.field("superseded_by", pa.string()),
        pa.field("source_machine", pa.string()),
        pa.field("source_session", pa.string()),
        pa.field("edges", pa.list_(pa.struct([
            pa.field("target_id", pa.string()),
            pa.field("edge_type", pa.string()),
        ]))),
        pa.field("model", pa.string()),
        pa.field("embedding", pa.list_(pa.float32(), voyage_embedder.DEFAULT_DIM)),
    ])


TABLES: list[dict] = [
    {"name": "chat_messages",  "text_fn": text_for_chat,    "schema_fn": schema_chat},
    {"name": "project_files",  "text_fn": text_for_project, "schema_fn": schema_project},
    {"name": "memories",       "text_fn": text_for_memory,  "schema_fn": schema_memory},
]


# ───────────────────────── helpers ─────────────────────────

def list_existing() -> list[str]:
    db = lancedb.connect(URI)
    return list(getattr(db.list_tables(), "tables", None) or [])


def stage_name(table: str) -> str:
    return f"{table}_voyage_stage"


# ───────────────────────── graph state ─────────────────────────

class ReEmbedState(TypedDict, total=False):
    queue: list[dict]           # remaining tables to process (dicts of TABLES)
    current: dict               # current table cfg
    backup_path: str
    rows: list[dict]            # rows from current table (no embedding)
    embeddings: list[list[float]]
    rows_written: int
    summaries: list[dict]
    totals: dict


# ───────────────────────── nodes ─────────────────────────

def node_init(state: ReEmbedState) -> ReEmbedState:
    q = state.get("queue") or list(TABLES)
    log(f"start: tables={[t['name'] for t in q]} dim={voyage_embedder.DEFAULT_DIM}")
    return {"queue": q, "summaries": [], "totals": {"rows": 0, "tokens": 0}}


def node_select_table(state: ReEmbedState) -> ReEmbedState:
    q = list(state["queue"])
    cur = q.pop(0)
    log(f"=== table: {cur['name']} ===")
    return {"queue": q, "current": cur}


def node_backup(state: ReEmbedState) -> ReEmbedState:
    name = state["current"]["name"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    src = f"gs://hivemind-travis-memory-eu/{name}.lance/"
    dst = f"gs://hivemind-travis-memory-eu/_archive/{name}_pre_voyage_{stamp}.lance/"
    log(f"backup: {src} → {dst}")
    res = subprocess.run(
        ["gsutil", "-m", "-q", "cp", "-r", src, dst],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"gsutil backup failed: {res.stderr}")
    return {"backup_path": dst}


def node_read(state: ReEmbedState) -> ReEmbedState:
    name = state["current"]["name"]
    db = lancedb.connect(URI)
    t = db.open_table(name)
    n = t.count_rows()
    rows = t.search().limit(n + 10).to_list()
    for r in rows:
        r.pop("embedding", None)
    log(f"read: {name} -> {len(rows)} rows")
    return {"rows": rows}


def node_embed(state: ReEmbedState) -> ReEmbedState:
    rows = state["rows"]
    text_fn = state["current"]["text_fn"]
    texts = [text_fn(r) for r in rows]
    t0 = time.time()
    embedder = voyage_embedder.get()
    vecs = embedder.embed(texts, input_type="document")
    log(f"embed: {len(texts)} rows in {time.time()-t0:.1f}s (cum tokens={embedder.tokens_used})")
    return {"embeddings": vecs}


def node_write_stage(state: ReEmbedState) -> ReEmbedState:
    name = state["current"]["name"]
    stage = stage_name(name)
    db = lancedb.connect(URI)
    existing = list_existing()
    if stage in existing:
        log(f"write: dropping stale stage {stage}")
        db.drop_table(stage)
    schema = state["current"]["schema_fn"]()
    table = db.create_table(stage, schema=schema)
    out = []
    for r, v in zip(state["rows"], state["embeddings"]):
        row = dict(r)
        row["embedding"] = v
        row["model"] = voyage_embedder.DEFAULT_MODEL
        out.append(row)
    table.add(out)
    log(f"write: inserted {len(out)} rows into {stage}")
    return {"rows_written": len(out)}


def node_verify(state: ReEmbedState) -> ReEmbedState:
    name = state["current"]["name"]
    stage = stage_name(name)
    db = lancedb.connect(URI)
    t = db.open_table(stage)
    n = t.count_rows()
    if n != state["rows_written"]:
        raise RuntimeError(f"verify: row count mismatch stage={n} expected={state['rows_written']}")
    # Spot-check embedding dim.
    sample = list(t.search().limit(1).to_list())[0]
    if len(sample["embedding"]) != voyage_embedder.DEFAULT_DIM:
        raise RuntimeError(f"verify: dim mismatch got={len(sample['embedding'])} want={voyage_embedder.DEFAULT_DIM}")
    log(f"verify: {stage} ok (rows={n}, dim={len(sample['embedding'])})")
    return {}


def node_swap(state: ReEmbedState) -> ReEmbedState:
    name = state["current"]["name"]
    stage = stage_name(name)
    db = lancedb.connect(URI)
    existing = list_existing()
    # Drop the old 4096-dim table — we already archived it in `backup`.
    if name in existing:
        log(f"swap: dropping old {name}")
        db.drop_table(name)
    # Recreate target from staged rows (LanceDB OSS has no rename_table).
    stage_t = db.open_table(stage)
    n_stage = stage_t.count_rows()
    log(f"swap: copying {n_stage} rows from {stage} → {name}")
    data = stage_t.search().limit(n_stage + 10).to_arrow()
    schema = state["current"]["schema_fn"]()
    new = db.create_table(name, data=data, schema=schema)
    if new.count_rows() != n_stage:
        raise RuntimeError("swap: row count mismatch after promote")
    db.drop_table(stage)
    log(f"swap: {name} promoted ({new.count_rows()} rows); {stage} dropped")
    summary = {
        "table": name,
        "rows": state["rows_written"],
        "backup": state.get("backup_path", ""),
    }
    summaries = list(state.get("summaries", []))
    summaries.append(summary)
    totals = dict(state["totals"])
    totals["rows"] += state["rows_written"]
    totals["tokens"] = voyage_embedder.get().tokens_used
    return {"summaries": summaries, "totals": totals}


def node_done(state: ReEmbedState) -> ReEmbedState:
    log(f"done: {state['totals']}")
    print(json.dumps({"summaries": state["summaries"], "totals": state["totals"]}, default=str, indent=2))
    return {}


# ───────────────────────── conditional edges ─────────────────────────

def loop_branch(state: ReEmbedState) -> str:
    return "select_table" if state.get("queue") else "done"


# ───────────────────────── graph build ─────────────────────────

def build_graph(checkpointer):
    g = StateGraph(ReEmbedState)
    g.add_node("init", node_init)
    g.add_node("select_table", node_select_table)
    g.add_node("backup", node_backup)
    g.add_node("read", node_read)
    g.add_node("embed", node_embed)
    g.add_node("write_stage", node_write_stage)
    g.add_node("verify", node_verify)
    g.add_node("swap", node_swap)
    g.add_node("done", node_done)

    g.add_edge(START, "init")
    g.add_conditional_edges("init", loop_branch,
                            {"select_table": "select_table", "done": "done"})
    g.add_edge("select_table", "backup")
    g.add_edge("backup", "read")
    g.add_edge("read", "embed")
    g.add_edge("embed", "write_stage")
    g.add_edge("write_stage", "verify")
    g.add_edge("verify", "swap")
    g.add_conditional_edges("swap", loop_branch,
                            {"select_table": "select_table", "done": "done"})
    g.add_edge("done", END)
    return g.compile(checkpointer=checkpointer)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", nargs="+",
                    help="Restrict to these table names. Default: all configured.")
    args = ap.parse_args()

    queue: list[dict] = list(TABLES)
    if args.tables:
        queue = [t for t in queue if t["name"] in set(args.tables)]
        if not queue:
            print("no matching tables", file=sys.stderr)
            return 1

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    thread_id = f"reembed:{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}:{_uuid.uuid4().hex[:6]}"
    graph = build_graph(checkpointer)

    final = graph.invoke(
        {"queue": queue},
        config={"configurable": {"thread_id": thread_id}, "recursion_limit": 200},
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        log(f"ERROR: {type(e).__name__}: {e}")
        raise
