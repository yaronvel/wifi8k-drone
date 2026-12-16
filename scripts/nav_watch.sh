#!/usr/bin/env bash
# nav_watch.sh [seconds] [interval]: print PX4 state every few seconds (mode, failsafe flags,
# optical-flow quality, range, EKF position validity) - for debugging GPS-less flight.
B="${PX4_DIR:-$HOME/PX4-Autopilot}/build/px4_sitl_default/bin"
L() { "$B/px4-listener" --instance 0 "$1" -n 1 2>/dev/null; }
end=$(( $(date +%s) + ${1:-30} ))
while [ "$(date +%s)" -lt "$end" ]; do
  flow=$(L sensor_optical_flow | awk '/quality:/{q=$2} /pixel_flow:/{p=$2$3} END{print "flowQ="q" px="p}')
  pos=$(L vehicle_local_position | awk '/ z:/{z=$2} /dist_bottom:/{d=$2} /^ *xy_valid:/{v=$2} END{printf "z=%.2f rng=%.2f xy_valid=%s", z, d, v}')
  st=$(L vehicle_status | awk '/nav_state:/{n=$2} /arming_state:/{a=$2} /failsafe:/{f=$2} END{print "nav="n" arm="a" fs="f}')
  fs=$(L failsafe_flags | awk '/: True/{gsub(":","");printf "%s ", $1}')
  echo "$(date +%T) $st | $flow | $pos | $fs"
  sleep "${2:-2}"
done
