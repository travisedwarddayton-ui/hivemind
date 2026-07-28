#!/usr/bin/env bash
# Hourly one-way backup: local hive-mind LanceDB -> Proton Drive.
# Safe to run before the Proton remote exists (no-ops with a log line).
# Immutable Lance fragments mean each run only uploads new files (a few MB).

export HOME=/home/deathstar
RCLONE_CONF=/home/deathstar/.config/rclone/rclone.conf
SRC=/mnt/projects/Deathstar-Lakehouse/lance/Hivemind
REMOTE=proton
DST="${REMOTE}:lancedb"
LOG=/home/deathstar/.claude/cache/hivemind-proton-sync.log
LOCK=/tmp/hivemind-proton-sync.lock

mkdir -p "$(dirname "$LOG")"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "$(date -Is) SKIP: previous sync still running" >>"$LOG"
  exit 0
fi

if ! rclone --config "$RCLONE_CONF" listremotes 2>/dev/null | grep -qx "${REMOTE}:"; then
  echo "$(date -Is) SKIP: rclone remote '${REMOTE}:' not configured yet (run: rclone config)" >>"$LOG"
  exit 0
fi

echo "$(date -Is) START sync ${SRC} -> ${DST}" >>"$LOG"
rclone sync "$SRC" "$DST" \
  --config "$RCLONE_CONF" \
  --transfers 4 --checkers 8 \
  --exclude 'winin_ui_atlas.lance/**' \
  --exclude 'atlas-frames/**' \
  --log-file "$LOG" --log-level INFO --stats 0
rc=$?
echo "$(date -Is) END sync rc=${rc}" >>"$LOG"
exit "$rc"
