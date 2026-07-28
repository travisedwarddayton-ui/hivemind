"""One-shot backfill of chat_messages into the fresh LOCAL hive mind.

Reuses persist_chat's LangGraph verbatim (idempotent merge_insert on `id`),
but drives it over EVERY transcript on disk with a throwaway checkpointer so
we don't touch the 82 GB live checkpoints.sqlite. Offset files must be cleared
first (see reset step) so each transcript is read from byte 0.

    uv run python backfill_chat.py
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import time
import uuid as _uuid
from pathlib import Path

import persist_chat as pc
from langgraph.checkpoint.sqlite import SqliteSaver

TRANSCRIPTS = sorted(Path.home().glob(".claude/projects/**/*.jsonl"))


def main() -> int:
    if not TRANSCRIPTS:
        print("no transcripts found", flush=True)
        return 1

    tmp_db = Path(tempfile.gettempdir()) / f"hm_backfill_{_uuid.uuid4().hex[:8]}.sqlite"
    conn = sqlite3.connect(str(tmp_db), check_same_thread=False)
    graph = pc.build_graph(SqliteSaver(conn))

    n = len(TRANSCRIPTS)
    total_rows = 0
    fails = 0
    consecutive_fails = 0
    t0 = time.time()
    print(f"backfill: {n} transcripts -> {pc.URI} table={pc.TABLE}", flush=True)

    for i, tp in enumerate(TRANSCRIPTS, 1):
        sid = tp.stem
        try:
            final = graph.invoke(
                {"session_id": sid, "transcript_path": str(tp), "cwd": ""},
                config={"configurable": {"thread_id": f"backfill:{sid}:{_uuid.uuid4().hex[:8]}"}},
            )
            total_rows += int(final.get("rows_written", 0) or 0)
            consecutive_fails = 0
        except Exception as e:  # noqa: BLE001
            fails += 1
            consecutive_fails += 1
            pc.log(f"BACKFILL ERROR {sid}: {type(e).__name__}: {e}")
            # If the embedder itself is dying (e.g. Voyage down), bail loudly
            # rather than grind through 2600 failures.
            if consecutive_fails >= 10:
                print(f"ABORT: {consecutive_fails} consecutive failures — embedder likely down. "
                      f"Last: {type(e).__name__}: {e}", flush=True)
                return 2

        if i % 25 == 0 or i == n:
            rate = i / max(time.time() - t0, 1e-6)
            print(f"  {i}/{n} transcripts | rows={total_rows} | fails={fails} "
                  f"| {rate:.1f}/s | ETA {int((n-i)/max(rate,1e-6))}s", flush=True)

    print(f"DONE: {n} transcripts, rows={total_rows}, fails={fails}, "
          f"elapsed={int(time.time()-t0)}s", flush=True)
    try:
        tmp_db.unlink()
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
