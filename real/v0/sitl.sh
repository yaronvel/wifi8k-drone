#!/usr/bin/env bash
# Run ArduCopter SITL (no Gazebo, ArduPilot's own physics) with the V0 setup, for testing v0.py:
#   bash real/v0/sitl.sh            # terminal 1: the simulated flight controller (TCP 5760)
#   python3 real/v0/v0.py fly --sitl --url tcp:127.0.0.1:5760      # terminal 2
# ARMING_CHECK=0 and the script's own takeoff (--sitl) are SIM ONLY: on the real drone the pilot arms.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
AP="${AP_DIR:-$HOME/ardupilot}"
WD="${SITL_WD:-$HOME/v0-sitl}"
mkdir -p "$WD" && cd "$WD"
rm -f eeprom.bin           # fresh parameters every run
exec "$AP/build/sitl/bin/arducopter" --model + --speedup 1 -I0 \
  --defaults "$AP/Tools/autotest/default_params/copter.parm,$HERE/sitl_flow.parm"
