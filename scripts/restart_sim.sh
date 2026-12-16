#!/usr/bin/env bash
# Full restart of the simulation (Gazebo + PX4): clears anything PX4 latches until reboot
# (flight termination, failure flags). The keyboard window can stay open; it reconnects.
#
# Under WSL the new sim is started through Windows (a hidden wsl.exe), because WSL kills every
# process of a session when that session's wsl.exe exits, even with setsid/nohup.
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WORLD="${1:-$(basename "$(readlink -f "$REPO_DIR/logs/latest")" | cut -d- -f3-)}"
WORLD="${WORLD:-tunnel_box}"
bash "$REPO_DIR/scripts/stop.sh" >/dev/null 2>&1
sleep 1
if [ -n "${WSL_DISTRO_NAME:-}" ] && command -v powershell.exe >/dev/null; then
  powershell.exe -NoProfile -Command     "Start-Process -WindowStyle Hidden wsl -ArgumentList '-d $WSL_DISTRO_NAME -- bash $REPO_DIR/scripts/run_sim.sh $WORLD'" </dev/null
  echo "restarting $WORLD (via Windows)"
else
  setsid nohup bash "$REPO_DIR/scripts/run_sim.sh" "$WORLD" </dev/null >/dev/null 2>&1 &
  echo "restarting $WORLD (pid $!)"
fi
