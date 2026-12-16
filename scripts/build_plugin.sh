#!/usr/bin/env bash
# Build plugins/cave_aero -> build/cave_aero/libCaveAero.so
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cmake -S "$REPO_DIR/plugins/cave_aero" -B "$REPO_DIR/build/cave_aero" -DCMAKE_BUILD_TYPE=Release
cmake --build "$REPO_DIR/build/cave_aero" -j"$(nproc)"
ls -l "$REPO_DIR/build/cave_aero/libCaveAero.so"
