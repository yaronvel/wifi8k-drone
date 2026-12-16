#!/usr/bin/env bash
# Publish the drone site on the shared EC2 host (Caddy file_server, HTTPS via sslip.io):
#   https://cave.16-76-185-174.sslip.io        web/index.html  (the drones menu)
#   .../tests.html                              Rob1 and its tests: results + one video per test
# Test results come from logs/tests/<test>.json + .mp4 (scripts/run_tests.sh); notes written by
# hand per test are in web/test_notes.json. Everything is rebuilt: what is not here is removed.
set -euo pipefail
HOST=ec2-user@16.76.185.174
KEY=~/.ssh/kakabot-exchange.pem
cd "$(dirname "$0")/.."
rm -rf /tmp/cave-web && mkdir -p /tmp/cave-web/tests
cp web/*.html /tmp/cave-web/
for f in logs/tests/test_*.mp4 logs/tests/blind_*.mp4 logs/final/*.mp4; do [ -f "$f" ] && cp "$f" /tmp/cave-web/tests/; done
# Gazebo runs of Yaron's strategy in his flat (apartment-drone-sim GZ_RECORD): .../gazebo/<name>.mp4
mkdir -p /tmp/cave-web/gazebo
for f in logs/gazebo/*.mp4 logs/gazebo/*.csv; do [ -f "$f" ] && cp "$f" /tmp/cave-web/gazebo/; done
PYTHON=$(for c in python python3; do "$c" -c 1 >/dev/null 2>&1 && { echo "$c"; break; }; done)
D=$(cygpath -w /tmp/cave-web/tests 2>/dev/null || echo /tmp/cave-web/tests) "$PYTHON" - <<'PY'
import glob, json, os
d = os.environ["D"]
notes = json.load(open("web/test_notes.json", encoding="utf-8")) if os.path.exists("web/test_notes.json") else {}
res = []
for f in sorted(glob.glob("logs/tests/test_*.json")):
    t = json.load(open(f, encoding="utf-8"))
    name = os.path.basename(f)[:-5]
    meta_p = f"worlds/{name}.json"
    if os.path.exists(meta_p):
        m = json.load(open(meta_p, encoding="utf-8"))
        t.setdefault("title", m.get("title", name)); t.setdefault("desc", m.get("desc", ""))
    vp = os.path.join(d, name + ".mp4")
    # version stamp in the URL: a browser holding an older video of the same name loads the new one
    t["video"] = f"{name}.mp4?v={int(os.path.getmtime(vp))}" if os.path.exists(vp) else None
    if name in notes:
        t["note"] = notes[name]
    res.append(t)
# the big one: the long winding tunnel (logs/final/tunnel_hard.json + .mp4)
final = None
if os.path.exists("logs/final/tunnel_hard.json"):
    final = json.load(open("logs/final/tunnel_hard.json", encoding="utf-8"))
    final["video"] = "tunnel_hard.mp4" if os.path.exists(os.path.join(d, "tunnel_hard.mp4")) else None
    final["note"] = notes.get("tunnel_hard", "")
# blind tests: caves Rob1 never saw, run without changing it (logs/tests/blind_*.json + .mp4)
blind = []
titles = notes.get("_titles", {})
order = lambda f: (os.path.basename(f).replace("_v0", "").replace(".json", ""), "_v0" not in f)  # v0 (before) first
for f in sorted(glob.glob("logs/tests/blind_*.json"), key=order):
    t = json.load(open(f, encoding="utf-8"))
    name = os.path.basename(f)[:-5]
    meta_p = f"worlds/{name}.json" if os.path.exists(f"worlds/{name}.json") else f"worlds/{t.get('world', name)}.json"
    if os.path.exists(meta_p):
        m = json.load(open(meta_p, encoding="utf-8"))
        t["title"], t["desc"], t["pillars"] = m.get("title", name), m.get("desc", ""), m.get("pillars")
    t["title"] = titles.get(name, t.get("title", name))
    vp = os.path.join(d, name + ".mp4")
    t["video"] = f"{name}.mp4?v={int(os.path.getmtime(vp))}" if os.path.exists(vp) else None
    t["note"] = notes.get(name, "")
    blind.append(t)
json.dump({"robot": "Rob1", "results": res, "final": final, "blind": blind},
          open(os.path.join(d, "results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(res), "test results")
PY
tar -czf /tmp/cave-web.tgz -C /tmp/cave-web . -C "$PWD/deploy" cave.caddy
scp -i "$KEY" -q /tmp/cave-web.tgz "$HOST":/tmp/
ssh -i "$KEY" "$HOST" '
  rm -rf /tmp/cave-web && mkdir /tmp/cave-web && tar -xzf /tmp/cave-web.tgz -C /tmp/cave-web &&
  sudo install -m 644 /tmp/cave-web/cave.caddy /etc/caddy/sites/cave.caddy && rm /tmp/cave-web/cave.caddy &&
  sudo rm -rf /srv/cave && sudo cp -r /tmp/cave-web /srv/cave &&
  sudo find /srv/cave -type d -exec chmod 755 {} + && sudo find /srv/cave -type f -exec chmod 644 {} + &&
  sudo caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null &&
  sudo systemctl reload caddy && rm -rf /tmp/cave-web /tmp/cave-web.tgz && echo deployed'
echo "https://cave.16-76-185-174.sslip.io"
