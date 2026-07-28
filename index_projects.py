"""LangGraph workflow that indexes `/mnt/projects/dev/*` into Hivemind.

Pipeline (StateGraph):
    START
        init             -- gather workspaces + load embedding model once
        select_workspace -- pop next workspace into focus
        scan             -- walk files, sha256, detect added/changed/removed
        chunk            -- chunk changed/new files by tokens
      ↘ (no chunks? write)
        embed            -- Qwen3-Embedding-8B (4096-dim, bf16, CUDA)
        write            -- delete stale ids + merge_insert into project_files
        next_or_done     -- conditional: more workspaces? loop, else END

State checkpoints in SQLite — see [[feedback-langgraph-imperative]].
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import sqlite3
import sys
import time
import uuid as _uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

import lancedb
import pyarrow as pa
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

import embedder as hivemind_embedder

URI = os.environ.get("HIVEMIND_URI", "/mnt/projects/Deathstar-Lakehouse/lance/Hivemind")
TABLE = "project_files"
CHUNK_TOKENS = 1024
PROJECTS_ROOT = Path("/mnt/projects/dev")
STATE_DIR = Path.home() / ".claude" / "cache" / "hivemind-index-state"
LOG_PATH = STATE_DIR / "index.log"
CHECKPOINT_DB = STATE_DIR / "checkpoints.sqlite"

SKIP_DIR_NAMES = {
    ".git", ".venv", "venv", "env", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".cache",
    "dist", "build", "target", ".next", ".nuxt", ".gradle",
    ".idea", ".vscode", "site-packages", ".terraform",
}
SKIP_FILE_SUFFIXES = {
    ".pyc", ".pyo", ".so", ".o", ".a", ".dll", ".dylib",
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".ico", ".webp",
    ".mp3", ".mp4", ".wav", ".webm", ".mov", ".avi",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".lock", ".sqlite", ".db", ".bin", ".pkl", ".pt", ".pth",
    ".safetensors", ".onnx", ".gguf", ".woff", ".woff2", ".ttf", ".otf",
}
LANGUAGE_BY_EXT = {
    ".py": "python", ".js": "javascript", ".ts": "typescript",
    ".tsx": "typescript", ".jsx": "javascript", ".go": "go",
    ".rs": "rust", ".rb": "ruby", ".java": "java", ".kt": "kotlin",
    ".swift": "swift", ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp",
    ".cs": "csharp", ".php": "php", ".scala": "scala", ".sh": "bash",
    ".zsh": "bash", ".bash": "bash", ".fish": "fish",
    ".md": "markdown", ".rst": "rst", ".txt": "text",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".xml": "xml", ".html": "html", ".css": "css", ".scss": "scss",
    ".sql": "sql", ".graphql": "graphql", ".proto": "protobuf",
    ".dockerfile": "dockerfile", ".tf": "terraform",
}
MAX_FILE_BYTES = 2 * 1024 * 1024
BINARY_PROBE = 4096


def log(msg: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    with LOG_PATH.open("a") as f:
        f.write(f"{ts} {msg}\n")


# ───────────────────────── helpers ─────────────────────────

def is_binary(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            chunk = f.read(BINARY_PROBE)
    except OSError:
        return True
    if b"\x00" in chunk:
        return True
    if not chunk:
        return False
    printable = sum(
        1 for b in chunk if b in (9, 10, 13) or 32 <= b < 127 or b >= 128
    )
    return printable / len(chunk) < 0.85


def language_for(path: Path) -> str:
    name = path.name.lower()
    if name == "dockerfile":
        return "dockerfile"
    if name == "makefile":
        return "make"
    return LANGUAGE_BY_EXT.get(path.suffix.lower(), "")


def iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES and not d.startswith(".cache")]
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.suffix.lower() in SKIP_FILE_SUFFIXES:
                continue
            try:
                if p.is_symlink():
                    continue
                size = p.stat().st_size
            except OSError:
                continue
            if size == 0 or size > MAX_FILE_BYTES:
                continue
            yield p, size


def chunk_by_chars(text: str, n_tokens: int) -> list[tuple[str, int]]:
    """Char-window chunker — Voyage tokenises server-side. ~4 chars per token
    is the standard heuristic for English/code. We stay well under Voyage's
    32K-token per-row cap by chunking before sending."""
    if not text.strip():
        return []
    char_cap = n_tokens * 4
    if len(text) <= char_cap:
        return [(text, len(text) // 4)]
    return [
        (text[i : i + char_cap], char_cap // 4)
        for i in range(0, len(text), char_cap)
    ]


def ensure_table(db: lancedb.DBConnection) -> "lancedb.Table":
    existing = getattr(db.list_tables(), "tables", None) or []
    if TABLE in existing:
        return db.open_table(TABLE)
    schema = pa.schema([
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
        pa.field("embedding", pa.list_(pa.float32(), hivemind_embedder.active_dim())),
        pa.field("created_at", pa.timestamp("us", tz="UTC")),
        pa.field("updated_at", pa.timestamp("us", tz="UTC")),
    ])
    return db.create_table(TABLE, schema=schema)


def load_ws_state(workspace: str) -> dict:
    p = STATE_DIR / f"{workspace}.json"
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_ws_state(workspace: str, state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    (STATE_DIR / f"{workspace}.json").write_text(json.dumps(state, indent=2))


# ───────────────────────── graph state ─────────────────────────

class IndexState(TypedDict, total=False):
    # Inputs
    workspace_roots: list[str]            # remaining workspace paths
    # Per-workspace
    current_root: str
    current_workspace: str
    prev_ws_state: dict
    new_ws_state: dict
    pending_chunks: list[dict]
    pending_texts: list[str]
    stale_ids: list[str]
    embeddings: list[list[float]]
    ws_summary: dict
    # Cumulative
    summaries: list[dict]
    totals: dict


def _embedder():
    return hivemind_embedder.get()


# ───────────────────────── nodes ─────────────────────────

def node_init(state: IndexState) -> IndexState:
    roots = state.get("workspace_roots") or []
    if not roots:
        roots = [str(p) for p in PROJECTS_ROOT.iterdir() if p.is_dir()]
    log(f"start: workspaces={[Path(r).name for r in roots]}")
    return {
        "workspace_roots": roots,
        "summaries": [],
        "totals": {"indexed_files": 0, "unchanged_files": 0,
                   "deleted_files": 0, "skipped_binary": 0,
                   "chunks_written": 0},
    }


def node_select_workspace(state: IndexState) -> IndexState:
    roots = list(state["workspace_roots"])
    nxt = roots.pop(0)
    p = Path(nxt)
    return {
        "workspace_roots": roots,
        "current_root": nxt,
        "current_workspace": p.name,
        "prev_ws_state": load_ws_state(p.name),
        "pending_chunks": [],
        "pending_texts": [],
        "stale_ids": [],
        "new_ws_state": {},
        "embeddings": [],
    }


def node_scan(state: IndexState) -> IndexState:
    """Walk files, sha-stamp, classify added/changed/unchanged/removed."""
    ws = state["current_workspace"]
    root = Path(state["current_root"])
    prev = state["prev_ws_state"]
    new_state: dict[str, dict] = {}
    changed_files: list[tuple[Path, int, str, bytes]] = []
    unchanged = skipped_binary = 0

    for path, size in iter_files(root):
        rel = str(path.relative_to(root))
        try:
            data = path.read_bytes()
        except OSError:
            continue
        sha = hashlib.sha256(data).hexdigest()
        new_state[rel] = {"sha256": sha, "size": size}
        p_prev = prev.get(rel)
        if p_prev and p_prev.get("sha256") == sha:
            unchanged += 1
            new_state[rel]["chunk_count"] = p_prev.get("chunk_count", 0)
            continue
        if is_binary(path):
            skipped_binary += 1
            continue
        changed_files.append((path, size, sha, data))

    deleted_files = [rel for rel in prev if rel not in new_state]
    stale_ids: list[str] = []
    for rel in deleted_files:
        n = prev[rel].get("chunk_count", 0)
        stale_ids.extend(f"{ws}:{rel}:{i}" for i in range(n))

    # Chunking is char-based now that Voyage tokenises server-side.
    pending_chunks: list[dict] = []
    pending_texts: list[str] = []
    indexed = 0
    now = datetime.now(timezone.utc)
    for path, size, sha, data in changed_files:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = data.decode("latin-1")
            except UnicodeDecodeError:
                skipped_binary += 1
                new_state.pop(str(path.relative_to(root)), None)
                continue
        chunks = chunk_by_chars(text, CHUNK_TOKENS)
        if not chunks:
            continue
        rel = str(path.relative_to(root))
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        mime = mimetypes.guess_type(str(path))[0] or "text/plain"
        lang = language_for(path)
        # Mark prior chunks of this file as stale (count may have shrunk).
        p_prev = prev.get(rel)
        if p_prev:
            stale_ids.extend(
                f"{ws}:{rel}:{i}" for i in range(p_prev.get("chunk_count", 0))
            )
        for i, (ctext, tk) in enumerate(chunks):
            pending_chunks.append({
                "id": f"{ws}:{rel}:{i}",
                "workspace": ws,
                "abs_path": str(path),
                "rel_path": rel,
                "file_name": path.name,
                "mime_type": mime,
                "language": lang,
                "chunk_index": i,
                "chunk_count": len(chunks),
                "token_count": tk,
                "file_size": size,
                "file_mtime": mtime,
                "content_sha256": sha,
                "text": ctext,
                "model": hivemind_embedder.active_model(),
                "created_at": now,
                "updated_at": now,
            })
            pending_texts.append(ctext)
        new_state[rel]["chunk_count"] = len(chunks)
        indexed += 1

    return {
        "new_ws_state": new_state,
        "pending_chunks": pending_chunks,
        "pending_texts": pending_texts,
        "stale_ids": stale_ids,
        "ws_summary": {
            "workspace": ws,
            "indexed_files": indexed,
            "unchanged_files": unchanged,
            "deleted_files": len(deleted_files),
            "skipped_binary": skipped_binary,
            "chunks_written": 0,  # filled in after write
        },
    }


def node_embed(state: IndexState) -> IndexState:
    texts = state.get("pending_texts") or []
    if not texts:
        return {"embeddings": []}
    t0 = time.time()
    embedder = _embedder()
    vecs = embedder.embed(texts, input_type="document")
    log(
        f"[{state['current_workspace']}] embedded {len(texts)} chunks in "
        f"{time.time()-t0:.1f}s tokens={embedder.tokens_used}"
    )
    return {"embeddings": vecs}


def node_write(state: IndexState) -> IndexState:
    db = lancedb.connect(URI)
    table = ensure_table(db)
    stale = state.get("stale_ids") or []
    if stale:
        quoted = ", ".join(f"'{i}'" for i in stale)
        table.delete(f"id IN ({quoted})")
    rows = []
    for c, v in zip(state.get("pending_chunks") or [], state.get("embeddings") or []):
        c["embedding"] = v
        rows.append(c)
    if rows:
        (
            table.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(rows)
        )
    save_ws_state(state["current_workspace"], state["new_ws_state"])
    summary = dict(state["ws_summary"])
    summary["chunks_written"] = len(rows)
    log(f"workspace summary: {summary}")
    summaries = list(state.get("summaries", []))
    summaries.append(summary)
    totals = dict(state["totals"])
    for k in ("indexed_files", "unchanged_files", "deleted_files",
              "skipped_binary", "chunks_written"):
        totals[k] += summary[k]
    return {"summaries": summaries, "totals": totals}


def node_done(state: IndexState) -> IndexState:
    log(f"done: {state['totals']}")
    print(json.dumps({"summaries": state["summaries"], "totals": state["totals"]}))
    return {}


# ───────────────────────── conditional edges ─────────────────────────

def workspace_done_branch(state: IndexState) -> str:
    return "select_workspace" if state.get("workspace_roots") else "done"


# ───────────────────────── graph build ─────────────────────────

def build_graph(checkpointer):
    g = StateGraph(IndexState)
    g.add_node("init", node_init)
    g.add_node("select_workspace", node_select_workspace)
    g.add_node("scan", node_scan)
    g.add_node("embed", node_embed)
    g.add_node("write", node_write)
    g.add_node("done", node_done)

    g.add_edge(START, "init")
    g.add_conditional_edges("init", workspace_done_branch,
                            {"select_workspace": "select_workspace", "done": "done"})
    g.add_edge("select_workspace", "scan")
    g.add_edge("scan", "embed")
    g.add_edge("embed", "write")
    g.add_conditional_edges("write", workspace_done_branch,
                            {"select_workspace": "select_workspace", "done": "done"})
    g.add_edge("done", END)
    return g.compile(checkpointer=checkpointer)


# ───────────────────────── entrypoint ─────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", action="append", default=[])
    args = ap.parse_args()

    if not PROJECTS_ROOT.exists():
        log(f"ERROR: PROJECTS_ROOT missing: {PROJECTS_ROOT}")
        return 1

    roots = (
        [str(PROJECTS_ROOT / w) for w in args.workspace]
        if args.workspace
        else [str(p) for p in PROJECTS_ROOT.iterdir() if p.is_dir()]
    )
    if not roots:
        log("no workspaces")
        return 0

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    thread_id = f"index:{_uuid.uuid4().hex[:8]}"
    graph = build_graph(checkpointer)

    final = graph.invoke(
        {"workspace_roots": roots},
        config={"configurable": {"thread_id": thread_id}, "recursion_limit": 200},
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        try:
            log(f"ERROR: {type(e).__name__}: {e}")
        except Exception:
            pass
        raise
