#!/usr/bin/env bash
# test_summary.sh: one line per test result in logs/tests
cd "$(dirname "$0")/../logs/tests" || exit 1
for f in test_*.json; do
  python3 - "$f" <<'PY'
import json, sys
t = json.load(open(sys.argv[1], encoding="utf-8"))
st = "ERROR" if t.get("error") else ("PASS" if t.get("finished") else ("CRASH" if t.get("crashed") else ("TOUCHED" if t.get("reached_end") else "STUCK")))
print(f'{t["world"]}  {st:6s} time {t.get("time_s")}  progress {t.get("progress_m")}/{t.get("length_m")}  '
      f'prop-gap {t.get("closest_prop_gap_m")}  touches {t.get("touches")}')
PY
done
