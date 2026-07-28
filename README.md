# hivemind

Cross-session memory for Claude Code on this machine. Every assistant turn is
chunked, embedded, and upserted into LanceDB so past work is semantically
searchable from any future session.

## Where the data lives

**The hive mind is a tenant in the one lakehouse.**

```
/mnt/projects/Deathstar-Lakehouse/lance/Hivemind/       ← canonical Lance tables
/mnt/projects/Deathstar-Lakehouse/duckdb/Hivemind.duckdb ← DuckDB catalog
```

| table | rows (2026-07-28) | dim | written by |
|---|---|---|---|
| `chat_messages` | 141,919 | 2048 | `persist_chat.py` (Stop hook) |
| `project_files` | 46,722 | 2048 | `index_projects.py` |

Every script here defaults to that path and honours `HIVEMIND_URI` to override:

```python
URI = os.environ.get("HIVEMIND_URI", "/mnt/projects/Deathstar-Lakehouse/lance/Hivemind")
```

Query it as SQL through the lakehouse:

```bash
cd /mnt/projects/Deathstar-Lakehouse
.venv/bin/python lakehouse.py Hivemind "SELECT role, count(*) FROM chat_messages GROUP BY role"
```

Or directly:

```python
import lancedb
db = lancedb.connect("/mnt/projects/Deathstar-Lakehouse/lance/Hivemind")
tbl = db.open_table("chat_messages")
```

## Embedding

`embedder.py` picks ONE backend per store and pins it in `<store>/.embedder`, because a
LanceDB table has a single fixed dimension and you cannot mix.

- **Primary:** Voyage `voyage-3-large` @ 2048 (current pin: `voyage:voyage-3-large:2048`)
- **Build-time fallback:** local `Qwen3-Embedding-8B` @ 4096, needs ~16 GB VRAM

Once a store is pinned to Voyage it **fails closed** if Voyage is unavailable rather than
writing mismatched dimensions. To change dimension you rebuild explicitly with
`HIVEMIND_EMBEDDER=qwen`.

`VOYAGE_API_KEY` is loaded by `voyage_embedder.py` from `~/.config/hivemind/voyage.env`
via `load_dotenv`. It is not exported in any shell rc, so a bare shell will not have it.

## The Stop hook

`~/.claude/settings.json` runs, async, on every assistant Stop:

```
uv --project /mnt/projects/dev/hivemind run python /mnt/projects/dev/hivemind/persist_chat.py
```

It reads `{session_id, transcript_path, cwd}` on stdin and runs a LangGraph `StateGraph`:

```
load_state → tail_transcript → flatten_chunk → embed → upsert → save_offset
```

Incrementality comes from `~/.claude/cache/hivemind-chat-state/<session_id>.offset`
(last ingested byte offset). Ingest log sits beside it at `ingest.log`.

## Do not add a checkpointer

The graph compiles with **no checkpointer**, deliberately. It is already crash-safe:
`upsert` is an idempotent `merge_insert("id")` and `save_offset` runs LAST, so a fault
anywhere mid-graph leaves the offset unadvanced and the next invocation re-reads the same
bytes and redoes the work.

The graph used to carry a `SqliteSaver` at
`~/.claude/cache/hivemind-chat-state/checkpoints.sqlite`. It minted a **fresh `thread_id`
every invocation**, so it could never resume anything. All it did was serialise the full
`embeddings` payload to disk at every node transition:

```
95 GB across 33,039 checkpoints and 74,113 writes  ≈ 2.9 MB per turn
```

On 2026-07-28 the 24/7 `proton-home-sync` job tried to upload that file whole
(`-f replace`, no delta). Sustained reads at ~192 MB/s took `bread/s` from 4,523 to
2,006,131 and `pswpout/s` from 15 to 1,798. The resulting reclaim stall pushed PSI memory
pressure on `user@1000.service` to 53.16%, past Ubuntu's 50% `systemd-oomd` limit, and
oomd SIGKILLed the entire GNOME session. See `docs/MIGRATION-2026-07-28.md`.

## Layout

| file | role |
|---|---|
| `persist_chat.py` | Stop hook. Transcript → `chat_messages`. |
| `index_projects.py` | Code indexer. `/mnt/projects/dev` → `project_files`. |
| `embedder.py` | Backend selection + dimension pinning. |
| `voyage_embedder.py` | Voyage SDK wrapper, batching + retries. |
| `backfill_chat.py` | Rebuild `chat_messages` from local transcripts. |
| `check_access.py` | Connectivity smoke test. |
| `consolidate_memories.py` | One-off memory table merge (GCS era). |
| `reembed_to_voyage.py` | Dimension migration helper. |
| `canonical_engineering.py`, `graph_templates.py` | Engineering-workflow graphs. |
| `monitor_resources.py` | Resource telemetry. |
| `recovery_neo4j_to_falkordb.py` | One-off pac migration graph. |
| `sync_to_proton.sh` | rclone backup to `proton:hivemind-lancedb`. NOT scheduled. |
