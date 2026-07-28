"""LangGraph workflow — consolidate `memories` + `memories_v2` + `memories_legacy`
into one canonical `memories` table on the v2 (richer) schema, with 4096-dim
Qwen3-Embedding-8B vectors.

Two phases:
    PHASE 1 (default): backup → read_all → normalize_and_dedupe → embed →
                       write_new_table → verify → END.
                       The new table is `memories_4096` — original `memories`
                       is untouched. User reviews; nothing is overwritten.
    PHASE 2 (--confirm-swap): rename `memories` → `memories_pre_merge_<utc>`,
                              rename `memories_4096` → `memories`.

Usage:
    uv --project /mnt/projects/dev/hivemind run python \\
        /mnt/projects/dev/hivemind/consolidate_memories.py
    uv --project /mnt/projects/dev/hivemind run python \\
        /mnt/projects/dev/hivemind/consolidate_memories.py --confirm-swap
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
import uuid as _uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import lancedb
import pyarrow as pa
import torch
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from sentence_transformers import SentenceTransformer

URI = os.environ.get("HIVEMIND_URI", "/mnt/projects/Deathstar-Lakehouse/lance/Hivemind")
TARGET_TABLE = "memories"           # final canonical name
STAGE_TABLE = "memories_4096"       # built first, swapped in later
MODEL_NAME = "Qwen/Qwen3-Embedding-8B"
EMBED_DIM = 4096
STATE_DIR = Path.home() / ".claude" / "cache" / "hivemind-memory-merge"
LOG_PATH = STATE_DIR / "merge.log"
CHECKPOINT_DB = STATE_DIR / "checkpoints.sqlite"
HOST = socket.gethostname()


def log(msg: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    line = f"{ts} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


# ───────────────────────── schema mapping ─────────────────────────

def to_iso_utc(d) -> datetime:
    if isinstance(d, datetime):
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


def map_simple_to_v2(row: dict) -> dict:
    """Project the simple `memories` schema onto the richer v2 schema."""
    return {
        "id": row.get("id") or "",
        "workspace": "common",
        "kind": row.get("type") or "",
        "summary": row.get("name") or "",
        "content": row.get("body") or "",
        "status": "",
        "thoughts": "",
        "thoughts_summary": row.get("description") or "",
        "tags": list(row.get("tags") or []),
        "source_files": [],
        "created_at": to_iso_utc(row.get("created_at")),
        "updated_at": to_iso_utc(row.get("updated_at")),
        "superseded_by": row.get("superseded_by") or "",
        "source_machine": "",
        "source_session": row.get("origin_session") or "",
        "edges": [],
        "_source_table": "memories",
    }


def normalize_v2(row: dict, source_table: str) -> dict:
    return {
        "id": row.get("id") or "",
        "workspace": row.get("workspace") or "",
        "kind": row.get("kind") or "",
        "summary": row.get("summary") or "",
        "content": row.get("content") or "",
        "status": row.get("status") or "",
        "thoughts": row.get("thoughts") or "",
        "thoughts_summary": row.get("thoughts_summary") or "",
        "tags": list(row.get("tags") or []),
        "source_files": list(row.get("source_files") or []),
        "created_at": to_iso_utc(row.get("created_at")),
        "updated_at": to_iso_utc(row.get("updated_at")),
        "superseded_by": row.get("superseded_by") or "",
        "source_machine": row.get("source_machine") or "",
        "source_session": row.get("source_session") or "",
        "edges": list(row.get("edges") or []),
        "_source_table": source_table,
    }


def target_schema() -> pa.Schema:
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
        pa.field("embedding", pa.list_(pa.float32(), EMBED_DIM)),
    ])


# ───────────────────────── graph state ─────────────────────────

class MergeState(TypedDict, total=False):
    raw_rows: list[dict]            # all rows, normalized, with _source_table
    merged_rows: list[dict]         # deduped (latest updated_at wins)
    dedup_report: dict
    embeddings: list[list[float]]
    rows_written: int
    backup_path: str
    status: str


# ───────────────────────── nodes ─────────────────────────

def list_existing_tables() -> list[str]:
    db = lancedb.connect(URI)
    return list(getattr(db.list_tables(), "tables", None) or [])


def node_backup(state: MergeState) -> MergeState:
    """Snapshot existing memories.lance into _archive/ via gsutil."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    src = "gs://hivemind-travis-memory-eu/memories.lance/"
    dst = f"gs://hivemind-travis-memory-eu/_archive/memories_pre_merge_{stamp}.lance/"
    log(f"backup: copying {src} → {dst}")
    res = subprocess.run(
        ["gsutil", "-m", "-q", "cp", "-r", src, dst],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"gsutil backup failed: {res.stderr}")
    log(f"backup: complete at {dst}")
    return {"backup_path": dst}


def node_read_all(state: MergeState) -> MergeState:
    db = lancedb.connect(URI)
    all_rows: list[dict] = []
    for name in ("memories", "memories_v2", "memories_legacy"):
        t = db.open_table(name)
        rows = t.search().limit(t.count_rows() + 10).to_list()
        log(f"read: {name} -> {len(rows)} rows")
        if name == "memories":
            for r in rows:
                r.pop("embedding", None)
                all_rows.append(map_simple_to_v2(r))
        else:
            for r in rows:
                r.pop("embedding", None)
                all_rows.append(normalize_v2(r, name))
    log(f"read: total {len(all_rows)} rows before dedupe")
    return {"raw_rows": all_rows}


def node_dedupe(state: MergeState) -> MergeState:
    """Keep the row with the latest updated_at per id, but inherit non-empty
    metadata fields from sibling rows (with the same id) when the winner has
    only the default/empty value. Avoids losing workspace/source_machine/
    edges/source_files that exist on a v2/legacy sibling when the canonical
    `memories` row wins by updated_at but carries those fields as defaults.
    """
    INHERITABLE_STR = (
        "workspace", "status", "thoughts", "thoughts_summary",
        "source_machine", "source_session", "superseded_by",
    )
    INHERITABLE_LIST = ("tags", "source_files", "edges")

    groups: dict[str, list[dict]] = {}
    for r in state["raw_rows"]:
        rid = r["id"]
        if not rid:
            continue
        groups.setdefault(rid, []).append(r)

    merged: list[dict] = []
    duplicates = 0
    inherited = 0
    for rid, rows in groups.items():
        if len(rows) > 1:
            duplicates += len(rows) - 1
        winner = max(rows, key=lambda r: r["updated_at"])
        out = dict(winner)
        # For each field on the winner with an "empty" value, look at siblings
        # ordered by updated_at desc and adopt the first non-empty value.
        ordered_siblings = sorted(
            [r for r in rows if r is not winner],
            key=lambda r: r["updated_at"], reverse=True,
        )
        for fld in INHERITABLE_STR:
            cur = out.get(fld) or ""
            if cur in ("", "common"):
                for sib in ordered_siblings:
                    val = sib.get(fld) or ""
                    if val and val != "common":
                        out[fld] = val
                        inherited += 1
                        break
        for fld in INHERITABLE_LIST:
            cur = list(out.get(fld) or [])
            if not cur:
                for sib in ordered_siblings:
                    val = list(sib.get(fld) or [])
                    if val:
                        out[fld] = val
                        inherited += 1
                        break
        merged.append(out)

    report = {
        "total_input": len(state["raw_rows"]),
        "unique_ids": len(merged),
        "duplicate_resolutions": duplicates,
        "inherited_fields": inherited,
        "by_winning_source": {},
    }
    for r in merged:
        src = r.get("_source_table", "?")
        report["by_winning_source"][src] = report["by_winning_source"].get(src, 0) + 1
    log(f"dedupe: {report}")
    for r in merged:
        r.pop("_source_table", None)
    return {"merged_rows": merged, "dedup_report": report}


def node_embed(state: MergeState) -> MergeState:
    rows = state["merged_rows"]
    texts = [
        (r.get("summary") + "\n\n" + r.get("content")).strip() or " "
        for r in rows
    ]
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(
        MODEL_NAME, device=device,
        model_kwargs={"torch_dtype": torch.bfloat16},
    )
    # Cap sequence length — memories rarely exceed a few KB, and longer
    # sequences blow up activation memory at the 4090's 24GB budget.
    model.max_seq_length = 2048
    log(f"embed: model loaded in {time.time()-t0:.1f}s device={device} max_seq={model.max_seq_length}")

    # Sort by length so each micro-batch is roughly uniform — avoids the
    # padding-driven worst-case that produced the OOM above.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out: list[list[float]] = [None] * len(texts)  # type: ignore[list-item]
    BATCH = 4
    t1 = time.time()
    for start in range(0, len(order), BATCH):
        idx = order[start:start + BATCH]
        batch_texts = [texts[i] for i in idx]
        vecs = model.encode(
            batch_texts, batch_size=BATCH,
            convert_to_numpy=True, show_progress_bar=False,
            normalize_embeddings=True,
        )
        for i, v in zip(idx, vecs):
            out[i] = v.astype("float32").tolist()
        if device == "cuda":
            torch.cuda.empty_cache()
    log(f"embed: {len(texts)} rows in {time.time()-t1:.1f}s (batch={BATCH})")
    return {"embeddings": out}


def node_write_new_table(state: MergeState) -> MergeState:
    db = lancedb.connect(URI)
    existing = list_existing_tables()
    if STAGE_TABLE in existing:
        log(f"write: dropping stale {STAGE_TABLE}")
        db.drop_table(STAGE_TABLE)
    table = db.create_table(STAGE_TABLE, schema=target_schema())
    out_rows = []
    for r, v in zip(state["merged_rows"], state["embeddings"]):
        row = dict(r)
        row["model"] = MODEL_NAME
        row["embedding"] = v
        out_rows.append(row)
    table.add(out_rows)
    log(f"write: inserted {len(out_rows)} rows into {STAGE_TABLE}")
    return {"rows_written": len(out_rows)}


def node_verify(state: MergeState) -> MergeState:
    db = lancedb.connect(URI)
    t = db.open_table(STAGE_TABLE)
    count = t.count_rows()
    sample = t.search().limit(2).to_list()
    log(f"verify: {STAGE_TABLE} row count = {count}")
    for r in sample:
        e = r.pop("embedding", None)
        log(f"verify sample: id={r['id']} summary={r['summary'][:50]!r} embed_dim={len(e) if e else None}")
    status = "ok" if count == state["rows_written"] else "row count mismatch"
    log(f"verify: {status}")
    return {"status": status}


# ───────────────────────── graph build ─────────────────────────

def build_graph(checkpointer):
    g = StateGraph(MergeState)
    g.add_node("backup", node_backup)
    g.add_node("read_all", node_read_all)
    g.add_node("dedupe", node_dedupe)
    g.add_node("embed", node_embed)
    g.add_node("write_new_table", node_write_new_table)
    g.add_node("verify", node_verify)

    def _backup_branch(state: MergeState) -> str:
        return "read_all" if state.get("backup_path") == "skipped" else "backup"
    g.add_conditional_edges(START, _backup_branch,
                            {"backup": "backup", "read_all": "read_all"})
    g.add_edge("backup", "read_all")
    g.add_edge("read_all", "dedupe")
    g.add_edge("dedupe", "embed")
    g.add_edge("embed", "write_new_table")
    g.add_edge("write_new_table", "verify")
    g.add_edge("verify", END)
    return g.compile(checkpointer=checkpointer)


# ───────────────────────── swap phase ─────────────────────────

def confirm_swap() -> int:
    """LanceDB OSS lacks rename_table — we read stage rows into memory,
    drop the old table, recreate the target from those rows, then drop
    the stage. The two `_archive/` backups already in GCS are the safety
    net if anything goes wrong between the drop and the recreate."""
    db = lancedb.connect(URI)
    existing = list_existing_tables()
    if STAGE_TABLE not in existing:
        log(f"swap: stage table {STAGE_TABLE!r} missing — run phase 1 first")
        return 1
    stage = db.open_table(STAGE_TABLE)
    n_stage = stage.count_rows()
    log(f"swap: reading {n_stage} rows from {STAGE_TABLE} into memory")
    data = stage.search().limit(n_stage + 10).to_arrow()

    if TARGET_TABLE in existing:
        log(f"swap: dropping old {TARGET_TABLE} (archived already in _archive/)")
        db.drop_table(TARGET_TABLE)
    log(f"swap: creating {TARGET_TABLE} from staged rows")
    new = db.create_table(TARGET_TABLE, data=data, schema=target_schema())
    n_new = new.count_rows()
    if n_new != n_stage:
        log(f"swap: ABORT row count mismatch new={n_new} stage={n_stage}")
        return 1
    log(f"swap: {TARGET_TABLE} now has {n_new} rows; dropping {STAGE_TABLE}")
    db.drop_table(STAGE_TABLE)
    log("swap: done")
    print(json.dumps({"promoted": STAGE_TABLE, "now": TARGET_TABLE, "rows": n_new}))
    return 0


# ───────────────────────── entrypoint ─────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-swap", action="store_true",
                    help="Phase 2: rename memories→archive, memories_4096→memories.")
    ap.add_argument("--skip-backup", action="store_true",
                    help="Skip the gsutil snapshot (already done on a prior run).")
    args = ap.parse_args()

    if args.confirm_swap:
        return confirm_swap()

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    thread_id = f"merge:{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}:{_uuid.uuid4().hex[:6]}"
    graph = build_graph(checkpointer)

    initial: MergeState = {}
    if args.skip_backup:
        initial["backup_path"] = "skipped"
    final = graph.invoke(initial, config={"configurable": {"thread_id": thread_id}})
    print(json.dumps({
        "status": final.get("status"),
        "rows_written": final.get("rows_written"),
        "backup": final.get("backup_path"),
        "dedup": final.get("dedup_report"),
        "next_step": f"review {STAGE_TABLE!r}; run --confirm-swap when satisfied",
    }, default=str, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        log(f"ERROR: {type(e).__name__}: {e}")
        raise
