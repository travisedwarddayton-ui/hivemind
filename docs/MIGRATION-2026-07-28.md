# 2026-07-28 — hivemind into the lakehouse, and the 95 GB checkpointer that killed the desktop

## What happened first

At **22:35:22 CEST** `systemd-oomd` SIGKILLed the entire GNOME session:

```
systemd-oomd: Killed /user.slice/user-1000.slice/user@1000.service/app.slice/
  app-gnome\x2dsession\x2dmanager.slice/gnome-session-manager@ubuntu.service
  due to memory pressure for /user.slice/user-1000.slice/user@1000.service
  being 53.16% > 50.00% for > 20s with reclaim activity
```

The machine never went down (uptime 4d 8h, zero failed units). Everything inside the GNOME
session did: terminals, Chrome, Proton Pass, Proton Mail, nautilus. Sessions running under
`mosh-server` survived. So did Xvfb `:99`, the Citrix client, the winin sidecar, vLLM, and
all 16 containers.

This was **not** memory exhaustion. 43 GB was available. It was PSI *pressure* from sustained
page reclaim.

## Root cause

`~/.claude/cache/hivemind-chat-state/checkpoints.sqlite` had grown to **95 GB**.

```
checkpoints:  33,039 rows
writes:       74,113 rows
95 GB / 33,039  ≈  2.9 MB per checkpoint
page_count 24,827,740 × page_size 4096, freelist_count 0   ← real data, VACUUM reclaims nothing
```

Two independent bugs compounded:

1. **`persist_chat.py` minted a fresh `thread_id` every invocation**
   (`chat:{session_id}:{uuid4}`), so the `SqliteSaver` could never resume anything. It was
   pure write amplification.
2. **`ChatState` carries `chunk_texts` and `embeddings`.** LangGraph serialises the whole
   state at every node transition, so each turn wrote its full 2048-float vector payload to
   SQLite six times over. Nothing ever pruned it.

Then `proton-home-sync.timer` (24/7, "at most minutes behind") uploaded that file **whole**
on every pass, `-f replace`, no delta. The run that was live during the crash had read
**120.9 GB in 10m30s** (~192 MB/s) off a 95 GB file.

`sar` across the crash window:

| metric | 22:20-22:30 | 22:30-22:40 | change |
|---|---|---|---|
| `bread/s` | 4,523 | 2,006,131 | 443x |
| `tps` | 142 | 10,680 | 75x |
| `pswpout/s` | 14.7 | 1,797.7 | 122x |
| `kbcached` | 31.7 GB | 28.4 GB | evicted |

Chain: **backup job → page cache flood → reclaim stall → PSI 53.16% → oomd kills the session.**

## What changed

### 1. Hivemind folded into the lakehouse

The store sat at `/mnt/projects/hivemind-lancedb/`, outside the lakehouse, which violated the
one-lakehouse rule. New home, tenant `Hivemind` (chosen explicitly, per the rule that tenant
placement is a business decision):

```
/mnt/projects/Deathstar-Lakehouse/lance/Hivemind/
/mnt/projects/Deathstar-Lakehouse/duckdb/Hivemind.duckdb
```

Row counts verified identical across the move:

| table | source | destination | match |
|---|---|---|---|
| `chat_messages` | 141,811 | 141,811 | yes |
| `project_files` | 46,722 | 46,722 | yes |

`.embedder` pin carried across unchanged (`voyage:voyage-3-large:2048`).

All 9 Python entrypoints plus `sync_to_proton.sh` were repointed with an `ast.parse` rollback
guard on every write. Zero residual references to the old path.

The old directory is kept as a frozen rollback copy with
`DEPRECATED_MOVED_TO_LAKEHOUSE.md` inside it. Nothing reads it. It is 2.1 GB and safe to
`rm -rf` once the new tenant has been serving for a while.

### 2. Checkpointer removed

`persist_chat.py` now compiles with no checkpointer. Removed: `import sqlite3`,
`import uuid as _uuid`, `from langgraph.checkpoint.sqlite import SqliteSaver`,
`CHECKPOINT_DB`, the `SqliteSaver` construction, the random `thread_id`, and the
`configurable.thread_id` invoke config.

Crash-safety is unchanged and now rests where it always actually rested: `upsert` is an
idempotent `merge_insert("id")` and `save_offset` runs LAST, so a mid-graph fault leaves the
offset unadvanced and the next invocation redoes the work.

### 3. The SQLite is gone

Deleted along with `-wal` and `-shm`. Nothing recreates it.

## Verification performed

1. Row counts matched exactly on both tables after the copy.
2. SQL through the lakehouse layer returned `assistant 87,986 / user 53,825 = 141,811`.
3. The Stop hook was disabled for the duration of the copy and restored afterwards.
4. `persist_chat.py` was run end to end against a live transcript with the real hook payload:
   exit 0, `embed: 108 chunks in 6.9s tokens=24659 via voyage-3-large@2048`,
   `offset=370248->658440`.
5. Write-path proof: the lakehouse tenant went 141,811 → **141,919** (+108) while the old
   store stayed at 141,811. New writes land in the lakehouse.
6. No `checkpoints.sqlite` was recreated by that run.

## Known follow-ups

- **The 95 GB has not been reclaimed yet.** `proton-drive` (PID 3098512) still held an open fd
  on the unlinked inode at deletion time, so `df` will not drop until that process exits
  (it runs under `timeout 3600`). Verify with `df -h /` afterwards.
- **`proton-home-sync` is untouched by explicit instruction.** It will keep uploading
  `~/.claude/cache/` on every pass. `hivemind-index-state` alone is still 6.2 GB. The
  standing recommendation is to exclude the cache directory from the sync set, since a cache
  does not belong in a backup.
- **`systemd-oomd` still kills the user session at 50% PSI.** Consider a drop-in on
  `user@1000.service` setting `ManagedOOMMemoryPressure=auto`, or raising the limit, so a
  future IO burst cannot execute the desktop.
- **`sync_to_proton.sh` is not scheduled.** No `hivemind-proton-sync.timer` exists and there
  is no crontab entry, contrary to an earlier note. The hive mind has no working backup.
- **This repo has no git remote.** Commits land on local `master` only.
