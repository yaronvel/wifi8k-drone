# Real toy drone: WIFI-UFO (E88/E99 family)

Ori's toy drone (HST remote with a screen, case "X11-16(2.4G)") is an E88/E99 "WIFI-UFO" drone.
Its protocol is in github Juliii-p/e88-drone-pc-control PROTOCOL.md.

- **Network.** Open WiFi `WIFI-UFO-b08741`. The drone is at `192.168.1.1`, and the PC gets `192.168.1.100`.
- **Video.** `rtsp://192.168.1.1:7070/webcam`, MJPEG 240x320. It streams only while UDP 7099 sees traffic.
- **Control.** UDP `192.168.1.1:7099`.
  - The stick packet is `03 66 roll pitch thr yaw flags xor 99`, sent every 50 ms.
  - A heartbeat `01 01` goes every 1 s. `08 01` means control off: video stays alive and the motors stay off.
  - Flags: `01` takeoff, `02` land, `04` emergency stop.
  - The drone replies `53 01 00 00 00`. That is its module id only; it sends no telemetry.
- **Internet while flying.** The PC has one WiFi card. The iPhone on a USB cable gives the internet: install the Apple Devices app and turn on the Personal Hotspot. The WiFi then stays on the drone.

| Script | What it does |
|---|---|
| `ufo_join.py` | Joins the drone WiFi only if the internet keeps working, otherwise goes back to "Ori" |
| `ufo_fly.py` | Keyboard flight with live video. Black box in `flights/<time>/` (`video.mp4` and `log.csv`) |
| `ufo_live.py` | Live video window only, motors off |
| `ufo_hop.py` | One scripted hop: takeoff, land, motors off. It leaves and rejoins the home WiFi by itself |
| `ufo_probe.py`, `ufo_video.py` | The first probes. They leave and rejoin the home WiFi by themselves |

## Stabilization with the camera tilted to the floor (`--down`)

The same camera can be tilted down by hand. The hold in `vision_hold.py` then reads the floor:

| What the floor does in the picture | What it means | Correction |
|---|---|---|
| Shifts sideways | The drone drifted sideways | Roll |
| Shifts up or down | The drone drifted forward or back | Pitch |
| Shrinks | The drone is climbing | Throttle down |
| Grows | The drone is descending | Throttle up |
| Rotates | The drone turned | Yaw, enabled only after the hand test confirms the sign |

The learned trim is the drone's steady lean. It is saved in `trim.json`.

**Order of operations:**
1. `./fly.ps1 handtest`. Motors stay off. Follow the prompts: hold still, move forward, then right, then up, then turn. It writes `handtest.json` with PASS/FAIL for each direction.
2. `./fly.ps1 calibrate`. Put the drone flat on the floor.
3. `./fly.ps1 hop`. Takeoff 1 s, land at once (this keeps it low), and the hold runs on all axes.

Use `analyze_flight.py flights/<time>` to measure the drift afterwards from the black-box video. It writes `drift.png` and `drift.csv`.

## Manual takeoff: arming with the throttle gesture (found 2026-12-13)

On 2026-11-29 the `0x20` "unlock" flag and the four stick-corner combos did not start the motors, and the
conclusion was that over WiFi only the takeoff program starts them. That was wrong: a throttle gesture arms it.

- **Arm:** stick packets with throttle `0` for 1 s, `255` for 0.5 s, then `0`. The propellers idle (`arm_test2.py`).
- **After this arming the throttle is not "128 = hold".** `128 + 55` for 8 s did not lift it at all
  (20261213-141844). It lifted only near the top of the range (20261213-141715: at `255`, 3.4 s into a ramp),
  and then jumped about 50 cm/s. So this looks like direct throttle with no altitude hold.
- **Battery matters a lot here.** Later the same day the propellers spun at `255` for more than 2 s and it did
  not leave the floor (20261213-142057). Charge before measuring the liftoff throttle.

`rise10.py` uses this: `--teach` learns how many pixels 10 cm is (lift it by hand), `--dry` is a hand test,
`--fly --manual` arms, raises the throttle until the camera sees the floor frame move, then holds the taught
height against the reference frame. `ufo_session.py SCRIPT args` joins the drone WiFi, runs one script and always
returns to the home WiFi; run it in a terminal you can see. Not yet achieved: a controlled 10 cm climb.

## Live page and guided hand test (2026-12-13)

`python rise10_live.py`, then open http://localhost:8765 (PC on the drone WiFi, motors off). It shows the upright
camera picture with the measurement drawn on it and has one Start button: the page then tells you each step
(lift 10 cm, back, 10 cm right, back, 10 cm closer, back) with a countdown and a beep, and shows the result.

Hand test result, drone about 1 m from a small round table (`results/20261213/`):

| Move by hand | Measured against the floor reference frame | |
|---|---|---|
| 10 cm up | picture moved 57 px down | right direction |
| 10 cm right | picture moved a further 34 px left | right direction |
| 10 cm closer | picture grew 9 % | right direction |

- **The reference frame does not survive the move.** On the floor about 450 ORB points match; held 10 cm higher
  only 29 did. This is why both flights that lifted lost the picture within 0.2 s. Farther from the scene, or
  keeping intermediate frames (Yaron's idea), should help; not tested yet.
- **Yaw and sideways motion look the same** to one camera: the lift also showed 74 px sideways with almost no
  picture rotation, and it stayed after the drone was back on the floor.
- The pixels-per-10-cm value in `rise10.json` (47.5) came from a lift that was not straight; treat it as rough.

Flights of the day (`results/20261213/*.csv`, columns: t, matched, tx, ty, scale, points, roll, pitch, throttle,
lifted): auto takeoff climbed about 40 cm/s and flew toward the picture; manual arm lifted only at full throttle,
3.4 s into the ramp, then jumped about 50 cm/s; later the same throttle did not lift it at all (battery).

## Trying another matcher on real drone footage (no drone needed)

`results/20261213/*.mp4` are the upright camera recordings of two flights (320x240, 20 fps); the first frame is
the floor reference. `compare_matchers.py` runs two matchers on every frame against that first frame and prints
them side by side: ours (ORB, `vision_hold.py`) and Yaron's `wall_flow_v3.py` (LK with a forward-backward check
and a wide template search).

    python compare_matchers.py wall_flow_v3.py . results/20261213/flight_141715_manual_arm_liftoff.mp4

Result on both flights: the two agree on the shift within about 1 px, cost about 3 ms a frame each, and lose
the reference at about the same moment (the drone moving 50 cm/s). Yaron's size estimate is steadier: where ORB
said the picture grew 12-16 % on 20-40 points, his said 3-4 %, so our "got closer" fence fired too early.
To test a new version, replace `wall_flow_v3.py` (it must keep `fit(a, b)` and `similarity(x, y)`).

## Hover mode (not flown yet)

`python ufo_session.py rise10.py --hover 10 --pitch-trim -40`: the drone's own takeoff (it then holds its height
at throttle 128), the picture is locked IN THE AIR 2 s later, and `Anchor` keeps the position alive with
intermediate frames: when the match gets thin but is still good, the current frame becomes the new reference
and the offset so far is carried over.

## Flying with your own matcher, and watching the flight afterwards

- **Your matcher in the real flight:** put a file next to `rise10.py` with the same two functions as
  `wall_flow_v3.py` (`fit`, `similarity`) and push it. It is then flown with
  `python ufo_session.py rise10.py --hover 10 --pitch-trim -40 --matcher your_file.py`.
  Check it first on the recordings with `compare_matchers.py` (above); a matcher that raises anything other than
  `SystemExit`, or takes more than about 30 ms a frame, will not hold the drone.
- **The flight afterwards:** `ufo_session.py` copies every flight of the sitting to `results/<day>/` as
  `<time>-hover.mp4` (h264, plays in the browser on GitHub) and `<time>-hover.csv`, and pushes them.
  CSV columns of a hover: t, phase, matched, x, y (picture shift in px since the lock), s (size ratio), points,
  new anchors so far, and the roll / pitch / throttle offsets that were sent.
