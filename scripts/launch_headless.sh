#!/usr/bin/env bash
# launch_headless.sh: PX4 SITL + Gazebo Harmonic (no GUI) in a cave/tunnel world,
# with the CaveAero plugin, the uXRCE-DDS agent, and MAVLink out to QGroundControl.
#
# Usage:
#   bash scripts/launch_headless.sh [world]          # world: tunnel_box (default) | subt_cave | open_air
#
# Env:
#   QGC_IP=1.2.3.4    push MAVLink to QGroundControl at that IP, UDP 14550
#                     (WSL2: defaults to the Windows host; elsewhere: unset = listen only)
#   MAV_LISTEN=14555  PX4 also listens here: in QGC add a UDP link to <server-ip>:14555
#                     (the way to connect from home to EC2: open UDP 14555 to your IP only)
#   SPAWN="0,0,0.25"  spawn position x,y,z (m)
#   DRONE=flow        (default) x500_flow WITHOUT GPS: PX4's EKF2 navigates on optical flow
#                     (downward camera) + downward lidar + IMU/baro/mag, as in a real tunnel
#   DRONE=gps         plain x500 with simulated GPS (the old, easy mode)
#   BRIDGE=1          bridge /cave_aero/* to ROS 2 (std_msgs/Float64) for PlotJuggler
#   GZ_VERBOSE=1..4   Gazebo log level
#   LOG_DIR           default ./logs/<timestamp>
#
# Stop with Ctrl+C (or `bash scripts/stop.sh` from another shell): kills only what this script started.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WORLD="${1:-tunnel_box}"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
PX4_BUILD="$PX4_DIR/build/px4_sitl_default"
SPAWN="${SPAWN:-0,0,0.25}"
INSTANCE="${INSTANCE:-0}"   # parallel sims: 0, 1, 2 ... (own Gazebo partition, PX4 instance, ports)
SFX=""; [ "$INSTANCE" = 0 ] || SFX="$INSTANCE"
export GZ_PARTITION="cave$INSTANCE"
MAV_LISTEN="${MAV_LISTEN:-$((14555 + INSTANCE))}"
BRIDGE="${BRIDGE:-0}"
DRONE="${DRONE:-}"           # flow = x500_flow without GPS (default) | gps = plain x500 with GPS
                             # cage = x500_flow flight model with a 36 cm cage collision (models/, doors of 70 cm)
LOG_DIR="${LOG_DIR:-$REPO_DIR/logs/$(date +%Y%m%d-%H%M%S)${SFX:+-i$SFX}-$WORLD}"
RUN_PIDS="$REPO_DIR/logs/run$SFX.pids"
mkdir -p "$LOG_DIR"
ln -sfn "$LOG_DIR" "$REPO_DIR/logs/latest$SFX"

WORLD_SDF="$REPO_DIR/worlds/$WORLD.sdf"
# a world can carry its own start: worlds/<world>.json "start_m": [x, y] (e.g. yaron_flat)
if [ "$SPAWN" = "0,0,0.25" ] && [ -f "$REPO_DIR/worlds/$WORLD.json" ]; then
  ST=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); s=d.get('start_m'); print(f'{s[0]},{s[1]},0.25' if s else '')" "$REPO_DIR/worlds/$WORLD.json" 2>/dev/null || true)
  [ -n "$ST" ] && SPAWN="$ST"
fi
# a world can also name its drone: worlds/<world>.json "drone": "cage" (yaron_flat: 70 cm doors)
if [ -z "$DRONE" ] && [ -f "$REPO_DIR/worlds/$WORLD.json" ]; then
  DRONE=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('drone',''))" "$REPO_DIR/worlds/$WORLD.json" 2>/dev/null || true)
fi
DRONE="${DRONE:-flow}"
[ -f "$WORLD_SDF" ] || { echo "no such world: $WORLD_SDF"; exit 1; }
[ -x "$PX4_BUILD/bin/px4" ] || { echo "PX4 SITL not built: run scripts/setup_ubuntu.sh"; exit 1; }

ROS_DISTRO="${ROS_DISTRO:-$(ls /opt/ros | head -1)}"
set +u; . "/opt/ros/$ROS_DISTRO/setup.bash"; set -u

# ---- plugin
[ -f "$REPO_DIR/build/cave_aero/libCaveAero.so" ] || bash "$REPO_DIR/scripts/build_plugin.sh"

# ---- Gazebo environment: PX4's models/plugins + ours
set +u; . "$PX4_BUILD/rootfs/gz_env.sh"; set -u
export GZ_SIM_RESOURCE_PATH="$REPO_DIR/worlds:$REPO_DIR/models:${GZ_SIM_RESOURCE_PATH:-}"
if [[ "$DRONE" == cage* ]] && [ ! -f "$REPO_DIR/models/x500_flow_cage/model.sdf" ]; then
  python3 "$REPO_DIR/tools/apartment/make_cage_model.py"
fi
export GZ_SIM_SYSTEM_PLUGIN_PATH="$REPO_DIR/build/cave_aero:${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
export GZ_IP=127.0.0.1           # keep gz-transport on loopback (no multicast on EC2 / WSL)
export HEADLESS=1

# ---- QGC target
if [ -z "${QGC_IP:-}" ] && grep -qi microsoft /proc/version 2>/dev/null; then
  QGC_IP=$(ip route show default | awk '{print $3; exit}')   # Windows host under WSL2 NAT
fi

PIDS=()
cleanup() {
  echo; echo "stopping (${PIDS[*]:-})"
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null || true; done
  sleep 1
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill -9 "$p" 2>/dev/null || true; done
  rm -f "$RUN_PIDS"
}
trap cleanup EXIT INT TERM

# ---- 1. Gazebo server (headless). PX4 sees it running and just spawns the drone.
echo "[1/4] gz sim -s $WORLD  (log: $LOG_DIR/gz.log)"
# Rendering (flow camera, range finder): headless EGL needs a /dev/dri render node, which WSL has
# not, so it falls back to CPU software rendering (kms_swrast). GZ_GPU=1 renders through WSLg's
# display with Mesa's d3d12 driver instead: tried 2026-12-03 on Intel Arc, 10x SLOWER (RTF 0.014
# vs 0.15) and the flow camera gave quality 0. So it is off by default.
RENDER_ARGS=(--headless-rendering)
if [ "${GZ_GPU:-0}" = 1 ] && [ -e /dev/dxg ] && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
  export GALLIUM_DRIVER=d3d12 MESA_LOADER_DRIVER_OVERRIDE=d3d12
  RENDER_ARGS=()
  echo "      rendering on the GPU (WSLg + d3d12)"
fi
gz sim -s -r "${RENDER_ARGS[@]}" -v "${GZ_VERBOSE:-2}" "$WORLD_SDF" > "$LOG_DIR/gz.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 60); do
  gz service -l 2>/dev/null | grep -q "^/world/$WORLD/scene/info" && break
  sleep 1
done
gz service -l | grep -q "^/world/$WORLD/scene/info" || { echo "Gazebo did not start; see $LOG_DIR/gz.log"; exit 1; }

# ---- 2. uXRCE-DDS agent (PX4 <-> ROS 2)
if [ "$INSTANCE" = 0 ]; then       # one agent is enough (instance 0 only)
  echo "[2/4] MicroXRCEAgent udp4 :8888"
  MicroXRCEAgent udp4 -p 8888 > "$LOG_DIR/xrce.log" 2>&1 &
  PIDS+=($!)
fi
# PX4 working dir: rootfs for instance 0 (as before), its own folder for the others
PX4_WD="$PX4_BUILD/rootfs"
if [ "$INSTANCE" != 0 ]; then PX4_WD="$PX4_BUILD/instance_$INSTANCE"; mkdir -p "$PX4_WD"; fi

# ---- 3. PX4 SITL
# The drone is always named x500_0 (CaveAero, keyboard_fly, autopilot look for that name).
if [ "$DRONE" = flow ] || [ "$DRONE" = cage ] || [ "$DRONE" = cage_gps ]; then
  MODEL_SDF="$PX4_DIR/Tools/simulation/gz/models/x500_flow/model.sdf"
  [ "$DRONE" = cage ] && MODEL_SDF="$REPO_DIR/models/x500_flow_cage/model.sdf"
  AUTOSTART=4021; NAV="no GPS"
  # cage_gps: the same 36 cm cage with simulated GPS (airframe 4001): near-perfect position,
  # a clean baseline for a strategy (no optical-flow drift)
  if [ "$DRONE" = cage_gps ]; then MODEL_SDF="$REPO_DIR/models/x500_cage/model.sdf"; AUTOSTART=4001; NAV="GPS"; fi
  # x500_flow: we spawn it ourselves under the name x500_0, then PX4 (airframe 4021: GPS off,
  # EKF2 on optical flow + range finder) attaches to it.
  IFS=, read -r SX SY SZ <<<"$SPAWN"
  echo "[3/4] PX4 SITL $(basename "$(dirname "$MODEL_SDF")") ($NAV) at $SPAWN  (log: $LOG_DIR/px4.log)"
  gz service -s "/world/$WORLD/create" --reqtype gz.msgs.EntityFactory --reptype gz.msgs.Boolean \
    --timeout 10000 --req "sdf_filename: \"$MODEL_SDF\", name: \"x500_0\", allow_renaming: false, pose: {position: {x: $SX, y: $SY, z: $SZ}}" >/dev/null
  (
    cd "$PX4_WD"
    PX4_SYS_AUTOSTART=$AUTOSTART PX4_GZ_MODEL_NAME=x500_0 PX4_GZ_WORLD="$WORLD" \
      exec "$PX4_BUILD/bin/px4" -i "$INSTANCE" -d "$PX4_BUILD/etc" > "$LOG_DIR/px4.log" 2>&1
  ) &
else
  echo "[3/4] PX4 SITL gz_x500 (GPS) at $SPAWN  (log: $LOG_DIR/px4.log)"
  (
    cd "$PX4_WD"
    PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 PX4_GZ_WORLD="$WORLD" PX4_GZ_MODEL_POSE="$SPAWN" \
      exec "$PX4_BUILD/bin/px4" -i "$INSTANCE" -d "$PX4_BUILD/etc" > "$LOG_DIR/px4.log" 2>&1
  ) &
fi
PIDS+=($!)
echo "${PIDS[*]}" > "$RUN_PIDS"

# Ready = estimator up and only waiting for a ground station (QGC / keyboard_fly / fly_test
# connect next), or already "Ready for takeoff".
READY_RE="Ready for takeoff|No connection to the ground control station"
for _ in $(seq 90); do
  grep -qE "$READY_RE" "$LOG_DIR/px4.log" 2>/dev/null && break
  sleep 1
done
grep -qE "$READY_RE" "$LOG_DIR/px4.log" || { echo "PX4 not ready; see $LOG_DIR/px4.log"; grep -v uxrce "$LOG_DIR/px4.log" | tail -20; exit 1; }
echo "      PX4 ready"
# take off to 1 m, not PX4's default 2.5 m (above the 2.2 m tunnel ceiling)
"$PX4_BUILD/bin/px4-param" --instance "$INSTANCE" set MIS_TAKEOFF_ALT "${TAKEOFF_ALT:-1.0}" >/dev/null 2>&1 || true
# indoor / tunnel flying limits for manual (keyboard / RC) Position mode: PX4's defaults
# (10 m/s horizontal) put the drone into the first wall in a 2 m tunnel
# NOTE: PX4 flight termination (CBRK_FLIGHTTERM 0) is NOT used: it latches until a PX4 reboot,
# so after one crash nothing could take off again. keyboard_fly / fly_test kill the motors
# (force disarm) the moment CaveAero reports a broken prop instead, like a pilot's kill switch.
"$PX4_BUILD/bin/px4-param" --instance "$INSTANCE" set CBRK_FLIGHTTERM 121212 >/dev/null 2>&1 || true
# ESC failure detection: the sim has no real ESC telemetry; a broken prop (CaveAero) was read as an
# ESC failure -> flight termination, latched until a PX4 restart ("Flight termination active").
"$PX4_BUILD/bin/px4-param" --instance "$INSTANCE" set FD_ESCS_EN 0 >/dev/null 2>&1 || true
# the SITL battery sometimes reports "Battery unhealthy" (full charge, no fault) -> failsafe, no takeoff
"$PX4_BUILD/bin/px4-param" --instance "$INSTANCE" set CBRK_SUPPLY_CHK 894281 >/dev/null 2>&1 || true
# the SITL battery drains to SIM_BAT_MIN_PCT (50 %) in SIM_BAT_DRAIN (60 s): "battery warning" ->
# failsafe right at takeoff. Keep it full (flight time is not what we test here).
"$PX4_BUILD/bin/px4-param" --instance "$INSTANCE" set SIM_BAT_MIN_PCT 100 >/dev/null 2>&1 || true
# MPC_POS_MODE 0 = stick -> velocity directly (crisp stop when the key is released) instead of
# the default smoothed/jerk-limited mode, which needed ~0.65 m to stop in a 2 m wide tunnel.
if [ "$DRONE" = flow ] || [ "$DRONE" = cage ]; then
  # EKF2 without GPS: optical flow for horizontal velocity, range finder for height above the
  # floor (baro stays the height reference: the lidar also sees steps, not one flat ground)
  for kv in "EKF2_GPS_CTRL 0" "EKF2_OF_CTRL 1" "EKF2_RNG_CTRL 1" "COM_ARM_WO_GPS 1"; do
    "$PX4_BUILD/bin/px4-param" --instance "$INSTANCE" set $kv >/dev/null 2>&1 || true
  done
fi
if [[ "$DRONE" == cage* ]]; then
  # The cage drone stands in for Gal's ~0.7 kg, thrust/weight ~7 quad, not the 2 kg x500: a
  # stiffer velocity loop. Measured (30 cm/s -> stop): default P 1.8 = 1.17 s / 17.5 cm,
  # these = 0.5 s / ~10.5 cm. Calibrate against Gal's real logs later.
  for kv in "MPC_XY_VEL_P_ACC 4.0" "MPC_XY_VEL_D_ACC 0.4" "MPC_ACC_HOR 5.0"; do
    "$PX4_BUILD/bin/px4-param" --instance "$INSTANCE" set $kv >/dev/null 2>&1 || true
  done
fi
echo "$DRONE" > "$LOG_DIR/drone"
# RC loss does not stop an offboard (autopilot) flight: keyboard_fly streams MANUAL_CONTROL while
# you fly by keyboard and stops when the autopilot takes over, which PX4 read as "RC lost" -> land.
"$PX4_BUILD/bin/px4-param" --instance "$INSTANCE" set COM_RCL_EXCEPT 4 >/dev/null 2>&1 || true
for kv in "MPC_POS_MODE 0" "MPC_VEL_MANUAL ${MAN_VEL:-1.5}" "MPC_Z_VEL_MAX_UP 1.0" "MPC_Z_VEL_MAX_DN 0.8" "MPC_MAN_Y_MAX 90" "MPC_ACC_HOR_MAX 4.0"; do
  "$PX4_BUILD/bin/px4-param" --instance "$INSTANCE" set $kv >/dev/null 2>&1 || true
done

# ---- 4. MAVLink to QGroundControl
PX4CMD="$PX4_BUILD/bin/px4-mavlink"
# No "-m": PX4's default (normal) stream set. "-m normal" is not a valid value: the start
# printed usage and silently did nothing, so these ports never opened before.
"$PX4CMD" --instance "$INSTANCE" start -u "$MAV_LISTEN" -r 4000000 >/dev/null 2>&1 \
  && echo "[4/4] MAVLink: listening on UDP $MAV_LISTEN (QGC: add UDP link to <this-host>:$MAV_LISTEN)"
# local scripts (autopilot.py): PX4 sends to 127.0.0.1:14591 and listens on 14590
"$PX4CMD" --instance "$INSTANCE" start -u $((14590 + 10 * INSTANCE)) -o $((14591 + 10 * INSTANCE)) -r 4000000 -m onboard >/dev/null 2>&1 \
  && echo "      MAVLink: scripts on udpin:127.0.0.1:$((14591 + 10 * INSTANCE))"
if [ -n "${QGC_IP:-}" ] && [ "$INSTANCE" = 0 ]; then
  "$PX4CMD" --instance "$INSTANCE" start -u 14600 -t "$QGC_IP" -o 14550 -r 4000000 >/dev/null 2>&1 \
    && echo "      MAVLink: pushing to QGroundControl at $QGC_IP:14550"
fi

if [ "$BRIDGE" = 1 ]; then
  args=()
  for t in floor_dist ceil_dist wall_dist ground_ratio ceiling_ratio wall_force turb_force confinement dust thrust; do
    args+=("/cave_aero/$t@std_msgs/msg/Float64[gz.msgs.Double")
  done
  ros2 run ros_gz_bridge parameter_bridge "${args[@]}" > "$LOG_DIR/bridge.log" 2>&1 &
  PIDS+=($!)
  echo "      ROS 2 bridge: /cave_aero/* -> std_msgs/Float64 (open PlotJuggler: ros2 run plotjuggler plotjuggler)"
fi
echo "${PIDS[*]}" > "$RUN_PIDS"

cat <<EOF

Running. Logs: $LOG_DIR
  PX4 shell:     $PX4_BUILD/bin/px4-commander status   (any px4-<module> command)
  Aero topics:   gz topic -e -t /cave_aero/ground_ratio
  Hover test:    bash scripts/hover_test.sh 0.3        (in another shell)
Ctrl+C to stop.
EOF
wait
