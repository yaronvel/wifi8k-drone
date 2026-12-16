#!/usr/bin/env bash
# Start the sim with its log in /root/cave-logs/launch.log (used by restart_sim.sh).
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p /root/cave-logs
cd "$REPO_DIR" && exec bash scripts/launch_headless.sh "${1:-tunnel_box}" > /root/cave-logs/launch.log 2>&1
