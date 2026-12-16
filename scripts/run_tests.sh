#!/usr/bin/env bash
# run_tests.sh [parallel=3] [tests...]: Rob1 on the test caves, PARALLEL at a time (each its own
# sim + visible window). Default: test_01 .. test_10. Results: logs/tests/*.json, videos *.mp4.
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
P="${1:-3}"; shift || true
TESTS=("$@"); [ ${#TESTS[@]} -gt 0 ] || TESTS=(test_01 test_02 test_03 test_04 test_05 test_06 test_07 test_08 test_09 test_10)
for p in $(pgrep -f "python3 scripts/keyboard_fly.py"); do kill "$p" 2>/dev/null; done
echo "Rob1 tests: ${TESTS[*]} ($P in parallel)  $(date +%T)"
for ((s = 0; s < P; s++)); do
  (
    for ((i = s; i < ${#TESTS[@]}; i += P)); do
      bash "$REPO_DIR/scripts/run_test.sh" "$s" "${TESTS[$i]}"
    done
  ) &
done
wait
echo "all done $(date +%T)"
