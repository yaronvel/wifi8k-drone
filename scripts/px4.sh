#!/usr/bin/env bash
# Run a PX4 shell command on the running SITL instance, e.g.:
#   bash scripts/px4.sh commander check
#   bash scripts/px4.sh param set MPC_VEL_MANUAL 3
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
cmd="$1"; shift
exec "$PX4_DIR/build/px4_sitl_default/bin/px4-$cmd" --instance 0 "$@"
