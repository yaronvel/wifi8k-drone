#!/usr/bin/env bash
# Wait until launch_headless.sh prints "Running." (or fails), then show its output.
# usage: bash scripts/wait_ready.sh [log] [timeout_s]
log="${1:-/root/cave-logs/launch.log}"
t="${2:-240}"
for _ in $(seq "$t"); do
  grep -qE "^Running|not ready|did not start|ERROR|unbound|No such" "$log" 2>/dev/null && break
  sleep 1
done
cat "$log"
