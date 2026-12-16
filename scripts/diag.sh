#!/usr/bin/env bash
# Summarise the latest run's logs: PX4 warnings/errors, Gazebo + CaveAero messages.
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
d="${1:-$(ls -d "$REPO_DIR"/logs/2* | tail -1)}"
echo "== $d"
echo "-- PX4"
grep -v uxrce_dds_client "$d/px4.log" | grep -E "WARN|ERROR|Ready|init\]|gz_bridge|Preflight|ekf2|commander" | head -${N:-50}
echo "-- Gazebo / CaveAero"
grep -iE "error|CaveAero|warn|PROP" "$d/gz.log" | head -${N:-30}
