"""Hover against ONE fixed reference picture, locked from the start (Ori, 2026-12-13).

The reference is a saved frame of the wall seen from hover height (reference_wall.png: the macrame in the middle,
taken from the 15:14 flight while it was holding still). Nothing is "locked" during the flight: from liftoff on,
every frame is matched against that same picture, so the target is the same place in every flight and a late or
early lock moment no longer matters.

What the three flights of the afternoon showed, and what this does about it:
  - the picture slides sideways because the drone TURNS right (yaw), about 90 degrees in 2.5 s; roll cannot stop
    a turn  ->  the sideways error goes to the YAW stick (picture left = turned right = yaw left), with a slow
    trim that learns the steady turn. Roll stays level.
  - a reference taken on the floor or mid-climb is useless a moment later  ->  the reference is fixed, and when
    the direct match gets thin a recent frame that still matched it carries the position (Yaron's idea).
  - neutral sticks while landing let it drift into the wall  ->  yaw and pitch keep correcting while it lands.

    python ref_hover.py --check FLIGHT_DIR      no drone: replay a recorded flight, print what it would do
    python ufo_session.py ref_hover.py --fly 20 --pitch-trim -30
    options: --ref FILE (default reference_wall.png), --yaw-trim N (start value, negative = turn left)

SPACE = motors off at once. Any other key = land.
"""
import csv, os, sys, time

import cv2
import numpy as np

from rise10 import Rise, HERE, note, die, wait_frame

MIN_OK = 25            # matched points needed to trust a measurement
REKEY_BELOW = 90       # carry frame refreshed when its own match gets this thin
LIFTOFF_S = 2.6        # seconds after the takeoff command before matching starts (liftoff is at about 2.8)
FIND_BY_S = 6.5        # land if the reference was never seen by then
# armed by the infrastructure (no takeoff program): direct throttle, the code lifts off itself
CLIMB_START, CLIMB_STEP, CLIMB_GIVE_UP = 60, 10, 6.0   # throttle offset, +step every 0.5 s, give up after (s)
LIFT_PX = 6            # the floor picture moved this much = it left the floor
HOVER_BELOW = 10       # after liftoff the throttle is centred this much under the liftoff value
YAW_LIMIT, YAW_TRIM_LIMIT = 45, 40


class RefTracker:
    """Position of the picture relative to the fixed reference: direct match, or through a recent carry frame."""

    def __init__(self, ref_image):
        self.r = Rise(target_px=0)
        self.home = self.r.vh._feat(ref_image)
        self.key = None                      # (features, x, y, s) of a recent frame with a known position
        self.direct = self.carried = 0

    def measure(self, frame):
        f = self.r.vh._feat(frame)
        if f is None:
            return dict(ok=False, x=0.0, y=0.0, s=1.0, n=0, how="none")
        p = self.r.vh._between(self.home, f)
        if p is not None and p[3] >= MIN_OK:
            self.key = (f, p[0], p[1], p[2]); self.direct += 1
            return dict(ok=True, x=p[0], y=p[1], s=p[2], n=p[3], how="direct")
        if self.key is not None:
            q = self.r.vh._between(self.key[0], f)
            if q is not None and q[3] >= MIN_OK:
                x, y, s = self.key[1] + q[0], self.key[2] + q[1], self.key[3] * q[2]
                if q[3] < REKEY_BELOW:
                    self.key = (f, x, y, s)
                self.carried += 1
                return dict(ok=True, x=x, y=y, s=s, n=q[3], how="carry")
        return dict(ok=False, x=0.0, y=0.0, s=1.0, n=0 if p is None else p[3], how="lost")


class Control:
    """Sticks from the picture error. x -> yaw (+ learned trim), y -> throttle (mostly down), size -> pitch."""

    def __init__(self, pitch_trim, yaw_trim=0.0, k_yaw=0.45, kv_yaw=0.10, ki_yaw=0.15, kp_y=0.45, kv_y=0.2,
                 ks=120.0, kvs=8.0):
        self.pitch_trim, self.yaw_trim = pitch_trim, float(yaw_trim)
        self.k_yaw, self.kv_yaw, self.ki_yaw, self.kp_y, self.kv_y, self.ks, self.kvs = k_yaw, kv_yaw, ki_yaw, kp_y, kv_y, ks, kvs
        self.prev, self.vel = None, np.zeros(3)

    def step(self, m, dt):
        cur = np.array([m["x"], m["y"], m["s"]])
        if self.prev is not None and 0.02 < dt < 0.5:
            self.vel = 0.6 * self.vel + 0.4 * (cur - self.prev) / dt
            self.yaw_trim = float(np.clip(self.yaw_trim + self.ki_yaw * m["x"] * dt, -YAW_TRIM_LIMIT, YAW_TRIM_LIMIT))
        self.prev = cur
        c = lambda v, lo, hi: int(max(lo, min(hi, v)))
        yaw = c(self.k_yaw * m["x"] + self.kv_yaw * self.vel[0] + self.yaw_trim, -YAW_LIMIT, YAW_LIMIT)
        # the takeoff climb is the drone's own: only brake it, add little lift (picture down = above the reference)
        thr = c(-(self.kp_y * m["y"] + self.kv_y * self.vel[1]), -35, 12)
        # the reference was taken at one distance and each flight starts at another: small authority on distance
        pitch = c(self.pitch_trim + c(-(self.ks * (m["s"] - 1.0) + self.kvs * self.vel[2]), -15, 15), -90, 90)
        return yaw, pitch, thr

    def blind(self):
        """No picture: keep the learned turn correction and the lean-back, nothing else."""
        self.prev = None
        return int(self.yaw_trim), int(self.pitch_trim), 0


def fence(m, t_air):
    if abs(m["x"]) > 130: return f"turned or slid too far ({m['x']:+.0f} px)"
    if m["s"] > 1.20 and m["n"] >= 40: return f"got closer (x{m['s']:.2f})"
    if t_air > 2.5 and abs(m["y"]) > 110: return f"height off by {m['y']:+.0f} px"
    return None


def arm_motors(drone, msvcrt):
    """The throttle gesture that starts the motors without the takeoff program (found 2026-12-13): 0, 255, 0.
    -> False if a key stopped it (motors are then cut)."""
    for thr_arm, secs_arm in ((0, 1.0), (255, 0.5), (0, 1.5)):
        with drone.lock:
            drone.active = True
            drone.sticks.update(roll=128, pitch=128, yaw=128, thr=thr_arm)
        t = time.time()
        while time.time() - t < secs_arm:
            if msvcrt.kbhit():
                msvcrt.getch(); drone.emergency(); time.sleep(1.6); return False
            time.sleep(0.02)
    return True


def fly(drone, video, secs, ctl, tracker, msvcrt, takeoff="program"):
    """takeoff="program": the drone's takeoff flag. takeoff="arm": this code arms the motors itself and lifts
    off with the throttle (ramp until the floor picture moves), correcting from liftoff."""
    from ufo_fly import TAKEOFF, TAKEOFF_S, LAND
    out = os.path.join(HERE, "flights", time.strftime("%Y%m%d-%H%M%S") + "-refhover")
    os.makedirs(out)
    log = csv.writer(open(os.path.join(out, "log.csv"), "w", newline=""))
    log.writerow("t phase ok how x y s n yaw pitch thr yaw_trim".split())
    vw = cv2.VideoWriter(os.path.join(out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    armed = takeoff == "arm" or bool(getattr(drone, "armed", False))
    if takeoff == "arm":
        note("refhover: ARM by the code (throttle 0, 255, 0)")
        if not arm_motors(drone, msvcrt):
            vw.release(); return "stop", out
    elif not armed:
        drone.press(TAKEOFF, TAKEOFF_S)
    t0 = time.time()
    last, last_t, lost_since, reason, found_t, phase, t_land = None, t0, None, None, None, ("climb" if armed else "takeoff"), None
    floor_f, ramp, hover_thr, t_lift = None, 0, 0, None
    while True:
        now = time.time()
        if phase != "land" and (reason is not None or (found_t is not None and now - found_t > secs)):
            note(f"refhover end: {reason or 'time is up'} | held {0 if found_t is None else now - found_t:.1f} s of {secs:.0f} "
                 f"| direct {tracker.direct} carried {tracker.carried} | yaw trim {ctl.yaw_trim:+.1f} | black box: {out}")
            drone.press(LAND, 1.0); phase, t_land = "land", now
        if phase == "land" and now - t_land > 3.5:
            break
        if msvcrt.kbhit():
            if msvcrt.getch() == b" ":
                drone.emergency(); note("SPACE: motors off"); time.sleep(1.6); vw.release(); return "stop", out
            if phase != "land": reason = "key: land"
        fr = video.frame
        if fr is None or fr is last:
            time.sleep(0.005); continue
        dt = now - last_t; last, last_t = fr, now
        vw.write(cv2.resize(fr, (320, 240)))
        t = now - t0
        yaw, pitch, thr = 0, 0, 0
        m = dict(ok=False, x=0.0, y=0.0, s=1.0, n=0, how="floor")
        if armed and phase == "climb":
            # level sticks, throttle ramps up until the floor picture moves: that is liftoff
            ramp = min(127, CLIMB_START + int(t / 0.5) * CLIMB_STEP); thr = ramp
            f = tracker.r.vh._feat(fr)
            if floor_f is None:
                floor_f = f
            elif f is not None:
                q = tracker.r.vh._between(floor_f, f)
                if q is not None and q[3] >= 25 and (abs(q[0]) > LIFT_PX or abs(q[1]) > LIFT_PX):
                    hover_thr, t_lift, phase = ramp - HOVER_BELOW, now, "search"
                    note(f"refhover: liftoff at {t:.2f} s, throttle {ramp:+d}, holding around {hover_thr:+d}")
            if phase == "climb" and t > CLIMB_GIVE_UP:
                reason = f"no liftoff in {CLIMB_GIVE_UP:.0f} s (throttle reached {ramp:+d})"
        elif armed and phase in ("search", "hold"):
            # from liftoff on: correct at once, throttle around the value it lifted at
            m = tracker.measure(fr)
            if m["ok"]:
                if found_t is None:
                    found_t = now; phase = "hold"; note(f"refhover: reference found {now - t_lift:.2f} s after liftoff ({m['n']} points, {m['how']})")
                lost_since = None
                yaw, pitch, thr = ctl.step(m, dt); thr = hover_thr + thr
                if phase == "hold":
                    reason = fence(m, now - found_t)
            else:
                yaw, pitch, thr = ctl.blind(); thr = hover_thr - 5
                lost_since = lost_since or now
                if phase == "hold" and now - lost_since > 1.0: reason = "picture lost for 1 s"
                if found_t is None and now - t_lift > 3.5: reason = "reference never seen in 3.5 s after liftoff"
        elif not armed and t >= LIFTOFF_S:
            m = tracker.measure(fr)
            if m["ok"]:
                if found_t is None:
                    found_t = now; phase = "hold"; note(f"refhover: reference found at {t:.2f} s ({m['n']} points, {m['how']})")
                lost_since = None
                yaw, pitch, thr = ctl.step(m, dt)
                if phase == "hold":
                    reason = fence(m, now - found_t)
            else:
                yaw, pitch, thr = ctl.blind()
                lost_since = lost_since or now
                if phase == "hold" and now - lost_since > 1.0: reason = "picture lost for 1 s"
                if found_t is None and t > FIND_BY_S: reason = f"reference never seen in {FIND_BY_S:.1f} s"
        if phase == "land":
            thr = 0
        log.writerow([f"{t:.2f}", phase, int(m["ok"]), m["how"], f"{m['x']:.1f}", f"{m['y']:.1f}", f"{m['s']:.3f}", m["n"],
                      yaw, pitch, thr, f"{ctl.yaw_trim:.1f}"])
        low = phase == "land" and now - t_land > 1.0                 # after the LAND flag: throttle down to settle
        with drone.lock:
            drone.sticks.update(roll=128, pitch=128 + pitch, yaw=128 + yaw, thr=0 if low else 128 + thr)
    drone.emergency(); time.sleep(1.6)
    vw.release()
    return reason or "time is up", out


def check(flight_dir, ref_image):
    """Replay a recorded flight through the tracker and the controller. No drone."""
    tracker, ctl = RefTracker(ref_image), Control(pitch_trim=-30)
    rows = list(csv.DictReader(open(os.path.join(flight_dir, "log.csv"))))
    cap = cv2.VideoCapture(os.path.join(flight_dir, "video.mp4")); i, prev_t, seen = 0, None, 0
    print(f"reference points {len(tracker.home[0])} | {flight_dir}")
    while True:
        ok, fr = cap.read()
        if not ok: break
        t = float(rows[min(i, len(rows) - 1)]["t"]); i += 1
        if t < LIFTOFF_S: prev_t = t; continue
        m = tracker.measure(fr)
        yaw, pitch, thr = ctl.step(m, t - prev_t) if m["ok"] else ctl.blind()
        prev_t = t; seen += m["ok"]
        if i % 4 == 0:
            print(f"t{t:5.2f} {m['how']:6s} x{m['x']:+7.1f} y{m['y']:+7.1f} s{m['s']:.3f} n{m['n']:4d} -> yaw {yaw:+3d} pitch {pitch:+3d} "
                  f"thr {thr:+3d} | yaw trim {ctl.yaw_trim:+5.1f}")
    print(f"matched {seen} frames | direct {tracker.direct} carried {tracker.carried}")


def main():
    ref_path = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else "reference_wall.png"
    if not os.path.isabs(ref_path): ref_path = os.path.join(HERE, ref_path)
    ref = cv2.imread(ref_path)
    if ref is None: die(f"reference picture not found: {ref_path}")
    if "--check" in sys.argv:
        check(sys.argv[sys.argv.index("--check") + 1], ref); return
    if "--fly" not in sys.argv: sys.exit(__doc__)
    arg = lambda name, default: float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
    secs = arg("--fly", 20.0)
    tracker, ctl = RefTracker(ref), Control(pitch_trim=arg("--pitch-trim", -30.0), yaw_trim=arg("--yaw-trim", 0.0))
    if tracker.home is None: die("the reference picture has too little detail")
    import msvcrt
    from ufo_fly import Drone, Video
    drone, video = Drone(), Video()
    landed = True
    try:
        if not wait_frame(video): die("no video from the drone (is the PC on the drone WiFi?)")
        if not drone.last_reply or time.time() - drone.last_reply > 2: die("NOT READY: no reply from the drone -> no takeoff")
        note(f"refhover: reference {os.path.basename(ref_path)} ({len(tracker.home[0])} points), pitch trim {ctl.pitch_trim:+.0f}, yaw trim {ctl.yaw_trim:+.0f}")
        if input(f"REAL FLIGHT, hold {secs:.0f} s on the fixed reference. Press Enter to FLY (n + Enter cancels): ").strip().lower() in ("n", "no"):
            die("cancelled")
        landed = False
        fly(drone, video, secs, ctl, tracker, msvcrt)
        landed = True
    finally:
        if not landed:                      # only after an exception in the air
            drone.land_and_stop()
        drone.stop.set(); video.stop.set()


if __name__ == "__main__":
    main()
