#!/usr/bin/env bash
# setup_ubuntu.sh: one-shot environment for the cave-drone simulation.
#
# Installs, on Ubuntu 22.04 (ROS 2 Humble) or 24.04 (ROS 2 Jazzy):
#   - Gazebo Harmonic (gz-sim 8) + dev headers for our system plugin
#   - ROS 2 (ros-base + ros_gz bridge + PlotJuggler)
#   - PX4-Autopilot (SITL build, gz_x500 target)
#   - Micro XRCE-DDS Agent (PX4 <-> ROS 2 over uXRCE-DDS)
#   - px4_msgs in a colcon workspace (optional; ROS 2 types for PX4's uORB topics)
#
# Idempotent: safe to run again. Works headless (EC2) and in WSL2.
#
# Usage:
#   bash scripts/setup_ubuntu.sh               # everything
#   SKIP_ROS_WS=1 bash scripts/setup_ubuntu.sh # skip the px4_msgs workspace
#
# Env overrides:
#   PX4_DIR (default ~/PX4-Autopilot)   PX4_TAG (default v1.16.0)
#   XRCE_TAG (default v2.4.3)            ROS_WS (default ~/px4_ros_ws)

set -euo pipefail

PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
PX4_TAG="${PX4_TAG:-v1.16.0}"
XRCE_TAG="${XRCE_TAG:-v2.4.3}"
ROS_WS="${ROS_WS:-$HOME/px4_ros_ws}"
SKIP_ROS_WS="${SKIP_ROS_WS:-0}"

log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- OS check
. /etc/os-release
case "$VERSION_CODENAME" in
  jammy) ROS_DISTRO=humble ;;
  noble) ROS_DISTRO=jazzy ;;
  *) die "Ubuntu 22.04 (jammy) or 24.04 (noble) required, found $PRETTY_NAME" ;;
esac
log "Ubuntu $VERSION_ID ($VERSION_CODENAME) -> ROS 2 $ROS_DISTRO + Gazebo Harmonic"

export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends \
  curl wget gnupg lsb-release ca-certificates software-properties-common \
  git build-essential cmake ninja-build pkg-config python3-pip python3-venv \
  locales tmux jq python3-matplotlib python3-pygame

sudo locale-gen en_US en_US.UTF-8 >/dev/null
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8

# ---------------------------------------------------------------- Gazebo Harmonic
log "Gazebo Harmonic"
if [ ! -f /etc/apt/sources.list.d/gazebo-stable.list ]; then
  sudo curl -fsSL https://packages.osrfoundation.org/gazebo.gpg \
    -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $VERSION_CODENAME main" \
    | sudo tee /etc/apt/sources.list.d/gazebo-stable.list >/dev/null
fi

# ---------------------------------------------------------------- ROS 2
log "ROS 2 $ROS_DISTRO"
sudo add-apt-repository -y universe >/dev/null
if ! dpkg -s ros2-apt-source >/dev/null 2>&1; then
  ver=$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | jq -r .tag_name)
  [ -n "$ver" ] && [ "$ver" != null ] || die "could not read ros-apt-source version"
  tmp=$(mktemp -d)
  curl -fsSL -o "$tmp/ros2-apt-source.deb" \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ver}/ros2-apt-source_${ver}.${VERSION_CODENAME}_all.deb"
  sudo apt-get install -y "$tmp/ros2-apt-source.deb"
  rm -rf "$tmp"
fi

sudo apt-get update -y
sudo apt-get install -y \
  gz-harmonic libgz-sim8-dev libgz-transport13-dev libgz-msgs10-dev libgz-plugin2-dev \
  python3-gz-transport13 python3-gz-msgs10 \
  "ros-$ROS_DISTRO-ros-base" "ros-$ROS_DISTRO-ros-gz" \
  "ros-$ROS_DISTRO-plotjuggler-ros" \
  ros-dev-tools python3-colcon-common-extensions

# ---------------------------------------------------------------- PX4
log "PX4-Autopilot $PX4_TAG -> $PX4_DIR"
if [ ! -d "$PX4_DIR/.git" ]; then
  git clone --branch "$PX4_TAG" --recursive --depth 1 --shallow-submodules \
    https://github.com/PX4/PX4-Autopilot.git "$PX4_DIR"
fi
# A shallow clone has no tags, and PX4's version script (px_update_git_header.py)
# fails with "IndexError" without the PX4 tag and NuttX's nuttx-x.y.z tags.
git -C "$PX4_DIR" fetch -q --depth 1 origin "refs/tags/$PX4_TAG:refs/tags/$PX4_TAG" || true
git -C "$PX4_DIR/platforms/nuttx/NuttX/nuttx" fetch -q --depth 1 origin "refs/tags/nuttx-*:refs/tags/nuttx-*" || true
# PX4's own dependency script (no NuttX toolchain: SITL only).
# On 24.04 it would also install Gazebo Harmonic; already present, so it is a no-op there.
bash "$PX4_DIR/Tools/setup/ubuntu.sh" --no-nuttx
log "Building PX4 SITL (first build takes a while)"
make -C "$PX4_DIR" px4_sitl

# ---------------------------------------------------------------- Micro XRCE-DDS Agent
log "Micro XRCE-DDS Agent $XRCE_TAG"
if ! command -v MicroXRCEAgent >/dev/null; then
  src="$HOME/src/Micro-XRCE-DDS-Agent"
  [ -d "$src" ] || git clone --branch "$XRCE_TAG" --depth 1 \
    https://github.com/eProsima/Micro-XRCE-DDS-Agent.git "$src"
  cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$src/build" -j"$(nproc)"
  sudo cmake --install "$src/build"
  sudo ldconfig /usr/local/lib/
fi

# ---------------------------------------------------------------- px4_msgs workspace
if [ "$SKIP_ROS_WS" != 1 ]; then
  log "ROS 2 workspace with px4_msgs -> $ROS_WS"
  mkdir -p "$ROS_WS/src"
  [ -d "$ROS_WS/src/px4_msgs" ]    || git clone --depth 1 --branch "release/${PX4_TAG#v}" https://github.com/PX4/px4_msgs.git "$ROS_WS/src/px4_msgs" \
                                   || git clone --depth 1 https://github.com/PX4/px4_msgs.git "$ROS_WS/src/px4_msgs"
  # (px4_ros_com is only examples and its main branch does not build against release px4_msgs)
  rm -rf "$ROS_WS/src/px4_ros_com"
  ( set +u; . "/opt/ros/$ROS_DISTRO/setup.bash"; cd "$ROS_WS" && colcon build --symlink-install --packages-select px4_msgs ) || die "px4_msgs build failed"
fi

# ---------------------------------------------------------------- python tools (fly_test / keyboard_fly)
python3 -c "import pymavlink" 2>/dev/null || pip3 install --user --break-system-packages pymavlink

# ---------------------------------------------------------------- our plugin
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
log "Building the CaveAero Gazebo plugin"
bash "$REPO_DIR/scripts/build_plugin.sh"

# ---------------------------------------------------------------- shell env
if ! grep -q "cave-drone-gz env" "$HOME/.bashrc"; then
  cat >> "$HOME/.bashrc" <<EOF

# >>> cave-drone-gz env >>>
source /opt/ros/$ROS_DISTRO/setup.bash
[ -f "$ROS_WS/install/setup.bash" ] && source "$ROS_WS/install/setup.bash"
export PX4_DIR="$PX4_DIR"
# <<< cave-drone-gz env <<<
EOF
fi

log "Done. Versions:"
gz sim --versions || true
echo "ROS 2: $ROS_DISTRO"
command -v MicroXRCEAgent
ls "$PX4_DIR/build/px4_sitl_default/bin/px4"
echo
echo "Next: bash scripts/launch_headless.sh   (see README)"
