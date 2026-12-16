"""Direction check for each channel: which way each remote channel really moves this drone, and how strongly.

Takeoff with the drone's takeoff flag (the one that lifts it), wait for the climb, then for each channel in turn:
+A for PULSE_S, center for REST_S, -A for PULSE_S, center for REST_S. Every frame is compared with the picture at
the start of that pulse (wall_flow_v3, the same matcher as Yaron's code), so the black box has, per pulse, how the
picture moved: x (sideways), y (height), s (size = distance to the wall). At the end the log says, per channel and
side, which way the picture went and how fast. Then land flag, throttle 0, motors off. SPACE = motors off.
"""
import csv, os, time

import cv2
import numpy as np

import wall_flow_v3 as wf
from rise10 import note

HERE = os.path.dirname(os.path.abspath(__file__))
CLIMB_WAIT_S = 4.5          # the takeoff program climbs ~2.8-4.5 s after the flag
PULSE_S, REST_S = 0.8, 1.2
AMP = {"roll": 35, "pitch": 35, "yaw": 45, "thr": 30}
ORDER = ["roll", "pitch", "yaw", "thr"]
FENCE_PX, FENCE_S = 150, 1.30
SIDE_WORDS = {"roll": ("right", "left"), "pitch": ("forward", "back"), "yaw": ("turn right", "turn left"), "thr": ("up", "down")}


def shift(ref, cur):
    """picture motion vs ref: (x, y, s, points) or None."""
    try:
        _, a, b, _ = wf.fit(ref, cur)
    except BaseException:
        return None
    d = np.median(b, axis=0) - np.median(a, axis=0)
    s = abs(wf.similarity(a, b))
    return float(d[0]), float(d[1]), float(s), len(a)


def plan():
    steps = [("climb", {}, CLIMB_WAIT_S)]
    for ch in ORDER:
        steps += [(f"{ch}+", {ch: AMP[ch]}, PULSE_S), (f"{ch}0", {}, REST_S),
                  (f"{ch}-", {ch: -AMP[ch]}, PULSE_S), (f"{ch}00", {}, REST_S)]
    return steps


def fly(drone, video, msvcrt):
    from ufo_fly import TAKEOFF, TAKEOFF_S, LAND
    out = os.path.join(HERE, "flights", time.strftime("%Y%m%d-%H%M%S") + "-chancheck")
    os.makedirs(os.path.join(out, "frames"))
    log = csv.writer(open(os.path.join(out, "log.csv"), "w", newline=""))
    log.writerow("t phase ok x y s n rekeys roll pitch thr yaw".split())
    vw = cv2.VideoWriter(os.path.join(out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    note(f"chancheck: takeoff flag, wait {CLIMB_WAIT_S}s, then per channel +A / center / -A / center "
         f"(A: {AMP}, pulse {PULSE_S}s, rest {REST_S}s)")
    drone.press(TAKEOFF, TAKEOFF_S)
    t0 = time.time()
    steps, k, k_t0 = plan(), 0, t0
    ref, last, reason, frame_i = None, None, None, 0
    results = {}
    while k < len(steps) and reason is None:
        now = time.time()
        if msvcrt is not None and msvcrt.kbhit():
            if msvcrt.getch() == b" ":
                drone.emergency(); note("SPACE: motors off"); time.sleep(1.6); vw.release()
                return "stop", out
            reason = "key: land"; break
        name, sticks, dur = steps[k]
        if now - k_t0 >= dur:
            k += 1; k_t0 = now; ref = None
            if k < len(steps):
                note(f"chancheck: {steps[k][0]} at t={now - t0:.2f}s")
            continue
        with drone.lock:
            drone.sticks.update(roll=128 + sticks.get("roll", 0), pitch=128 + sticks.get("pitch", 0),
                                thr=128 + sticks.get("thr", 0), yaw=128 + sticks.get("yaw", 0))
        fr = video.frame
        if fr is None or fr is last:
            time.sleep(0.005); continue
        last = fr
        small = cv2.resize(fr, (320, 240))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        vw.write(small)
        frame_i += 1
        t = now - t0
        cv2.imwrite(os.path.join(out, "frames", f"{frame_i:05d}_t{t:07.2f}.jpg"), small)
        if frame_i == 1:
            cv2.imwrite(os.path.join(out, "reference.jpg"), small)
        if ref is None:                                     # each step is measured from its own first picture
            ref, m = gray, (0.0, 0.0, 1.0, 0)
        else:
            m = shift(ref, gray)
        ok = m is not None
        x, y, s, n = m if ok else (0.0, 0.0, 1.0, 0)
        log.writerow([f"{t:.2f}", name, int(ok), f"{x:.1f}", f"{y:.1f}", f"{s:.3f}", n, k,
                      sticks.get("roll", 0), sticks.get("pitch", 0), sticks.get("thr", 0), sticks.get("yaw", 0)])
        if ok and name[-1] in "+-":
            results.setdefault(name, []).append((t - (k_t0 - t0), x, y, s))
            if name != "climb" and (abs(x) > FENCE_PX or abs(y) > FENCE_PX or s > FENCE_S):
                reason = f"fence during {name}: x{x:+.0f} y{y:+.0f} s{s:.2f}"
    vw.release()
    # what each pulse did, from the last measurement of that pulse
    for name in [f"{c}{p}" for c in ORDER for p in "+-"]:
        r = results.get(name)
        if not r:
            note(f"chancheck result {name}: no measurement"); continue
        dt, x, y, s = r[-1]
        ch, side = name[:-1], SIDE_WORDS[name[:-1]][0 if name[-1] == "+" else 1]
        note(f"chancheck result {name} (asked: {side}): picture x{x:+.0f} y{y:+.0f} px, size x{s:.3f} in {dt:.1f}s "
             f"-> picture moved {'left' if x < -5 else 'right' if x > 5 else 'not sideways'}, "
             f"{'up' if y < -5 else 'down' if y > 5 else 'not up/down'}, "
             f"{'closer' if s > 1.02 else 'farther' if s < 0.98 else 'same distance'}")
    drone.press(LAND, 1.0)
    t = time.time()
    while time.time() - t < 3.5:
        if time.time() - t >= 1.0:
            with drone.lock:
                drone.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
        time.sleep(0.05)
    drone.emergency(); time.sleep(1.6)
    end = reason or "all pulses done"
    note(f"chancheck end: {end} | black box: {out}")
    return end, out
