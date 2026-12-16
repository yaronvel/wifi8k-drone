#!/usr/bin/env bash
# stop.sh [instance]: stop what launch_headless.sh started (by PID only: never `pkill gz` / `killall`).
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
N="${1:-0}"; SFX=""; [ "$N" = 0 ] || SFX="$N"
f="$REPO_DIR/logs/run$SFX.pids"
[ -f "$f" ] || { echo "nothing running (no $f)"; exit 0; }
pids=$(cat "$f")
echo "stopping $pids"
kill $pids 2>/dev/null; sleep 2; kill -9 $pids 2>/dev/null
# PX4 / gz children of those PIDs
for p in $pids; do pkill -P "$p" 2>/dev/null; done
rm -f "$f"
