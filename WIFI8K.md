# WIFI_8K_ port — how to run

This repo is `cave-drone-gz` (wall-hover-roll-push + main UI) adapted for the
**WIFI_8K_W488b11** drone (UDP 8090 control, UDP 8080 MJPEG), not the old WIFI-UFO stack.

**Wall-hover algo source:** `cave-drone-gz` commit
`e3bf93bf3f193134c74abec04333d5391f583267` (`wall-hover-roll-push`). The console
always flies `wall_hover.py` from this repo’s working tree / `main` (never a
historical SHA). The UI shows the current `HEAD` hash.

Config: `real/ufo/drone_config.py` (`DRONE_SSID`, `DRONE_IP`, `TAKEOFF_THR`,
`CAMERA=front`, `VIDEO_ROTATE=180`, …).

**Video quality:** the WiFi feed is typically **VGA MJPEG** over UDP 8080 — “4K/HD”
on the box is marketing. Scaling the window up does not add detail. The console
prints the real `WxH` once the first frame arrives.

**MJPEG UDP framing:** each datagram has an 8-byte header (frame SN + EOF flag) and
the last fragment carries a 5-byte trailer with a little-endian JPEG length. The
receiver strips those and never mixes frame SNs. Optional strict mode drops
incomplete/corrupt assemblies instead of showing them:

```bash
WIFI8K_VIDEO_STRICT=1 WIFI8K_SAVE_JPEG=/tmp/wifi8k_jpg python console.py
# or offline integrity probe (no motors):
python wifi8k_video_probe.py --seconds 8 --strict --save /tmp/wifi8k_jpg
```

## One-time setup

```bash
cd ~/Projects/wifi8k-drone/real/ufo
python3 -m venv .venv
source .venv/bin/activate
pip install opencv-python pygame numpy
# whatever else wall-hover / console need (same as cave-drone-gz)
```

Join the drone WiFi (`WIFI_8K_W488b11`) manually or let the console switch for you.

## Quick sanity (before fancy modes)

From `ufo-control-test` (already proven on this airframe), or in this tree after WiFi join:

```bash
# keyboard / video uses ufo_fly with WIFI_8K profile
cd ~/Projects/wifi8k-drone/real/ufo
source .venv/bin/activate
python ufo_fly.py          # T = unlock + thr=200 takeoff pulse; SPACE = stop
```

## Full flight console (local)

The console is the main UI: live camera, run wall-hover / ref-hover / calibration,
black-box logging, and replay of past flights.

```bash
cd ~/Projects/wifi8k-drone/real/ufo
source .venv/bin/activate
python console.py
```

Open **http://127.0.0.1:8765** (or the port printed in the terminal).

Typical flow:

1. PC on drone WiFi (or use the console’s connect button).
2. Wait until status shows ready (link + video).
3. Pick a program (e.g. wall hover / ref) → **Run**.
4. Flights land under `real/ufo/flights/<timestamp>/` (`video.mp4`, `log.csv`, …).
5. Console can copy/share into `real/ufo/results/<day>/` for the team.

## Recording / view-only website (relay)

The public view site is the **ufo-relay** Node service behind Caddy:

- Code: `deploy/ufo-relay/server.mjs`
- Deploy script: `deploy/deploy-ufo.sh` → https://ufo.16-76-185-174.sslip.io/
- Token: `real/ufo/.secrets/relay_token` (gitignored; create locally)

While `console.py` runs with internet (phone tether + drone WiFi, or after returning home),
it can push live state / recordings to that relay so others watch without flying.

```bash
# on the laptop that has the token + SSH key to the EC2 host
bash deploy/deploy-ufo.sh
```

View-only mode of the console (no motors): open the deployed URL; the pilot machine
must be running console and publishing.

## Wall hover directly (no console)

```bash
cd ~/Projects/wifi8k-drone/real/ufo
python wall_hover.py --fly 8
# optional supervised takeoff calibration:
python wall_hover.py --fly 8 --calibrate
```

## Protocol notes vs old UFO

| | WIFI_8K_ (this drone) | old WIFI-UFO |
|---|---|---|
| SSID | `WIFI_8K_W488b11` | `WIFI-UFO-…` |
| IP | `192.168.4.153` | `192.168.1.1` |
| Control | UDP **8090** `66…99` | UDP **7099** `03 66…99` |
| Video | UDP **8080** MJPEG | RTSP `:7070` |
| App mode | `42 76` on 8080 | n/a |
| Takeoff thr | absolute ~**200** | flag + thr 128 |

Stick bytes are absolute **0..254**, center **128**.

## Safety

- Charge the battery; empty packs need higher thr and behave badly.
- First flights: hold the body or open space; SPACE / console Stop = emergency.
- LED off over WiFi is still unconfirmed on this firmware.
