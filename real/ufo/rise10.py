"""Rise 10 cm and stay in front of the picture, from the camera only (WIFI-UFO toy drone, no telemetry).

The drone sits on the floor facing something with detail (a picture, furniture). The frame seen on the floor
is the reference. Everything is measured against that one reference frame:
  picture moved down  (ty > 0) -> the drone climbed      -> throttle
  picture moved right (tx > 0) -> the drone slid left    -> roll
  picture grew        (s  > 1) -> the drone came closer  -> pitch
"10 cm" is taught, not computed (no known distance or lens): lift the drone 10 cm by hand once and the picture
shift in pixels is saved in rise10.json.

  python rise10.py --teach      motors OFF. Learn how many pixels 10 cm is, at this spot.
  python rise10.py --dry        motors OFF. Hold the drone, move it, read the sticks it WOULD send.
  python rise10.py --fly        REAL FLIGHT. Takeoff, climb to the taught height, hold --hold S (default 4), land.
  python rise10.py --selftest FRAME.jpg    no drone. Checks the measurement and the signs on a saved frame.
  add --cam-back if the camera looks out of the drone's back (flips roll and pitch).

In flight: SPACE = motors off at once, any other key = land. It lands by itself when the picture is lost for
0.4 s, when it climbed 3x the target, slid too far sideways or got 15 % closer.
"""
import csv, json, os, sys, time

import cv2
import numpy as np

from vision_hold import VisionHold

HERE = os.path.dirname(os.path.abspath(__file__))
TEACH = os.path.join(HERE, "rise10.json")
HOVER_DEFAULT_S = 5.0    # --hover without a number: hold this long (the 15:14 flight held 5 s)
MIN_POINTS = 60          # reference must have at least this many matched points to start
LOST_S = 0.4             # picture lost this long -> land
SIDE_FENCE_PX = 80       # slid this far sideways -> land
CLOSE_FENCE = 1.15       # picture grew this much -> land
FAR_FENCE = 0.80


class Rise:
    """Controller: sticks (offsets from 128) that bring the picture to (tx=0, ty=target_px, s=1)."""

    def __init__(self, target_px, cam_back=False, thr_only=False, kp=0.30, kv=0.15, kp_y=0.8, kv_y=0.25, ks=200.0, kvs=10.0,
                 limit=35, thr_up=45, thr_down=60):
        self.vh = VisionHold()          # only its feature finder and matcher are used
        self.target, self.cam_back, self.thr_only = float(target_px), cam_back, thr_only
        self.kp, self.kv, self.kp_y, self.kv_y, self.ks, self.kvs = kp, kv, kp_y, kv_y, ks, kvs
        self.limit, self.thr_up, self.thr_down = limit, thr_up, thr_down
        self.ref = self.prev = None
        self.vel = np.zeros(3)

    def lock(self, frame):
        self.ref = self.prev = self.vh._feat(frame)
        self.vel[:] = 0
        return 0 if self.ref is None else len(self.ref[0])

    def measure(self, frame):
        """-> (tx, ty, s, matched points) against the reference, or None when the picture is lost."""
        f = self.vh._feat(frame)
        if f is None or self.ref is None:
            return None, f
        p = self.vh._between(self.ref, f)
        return (p[:4] if p is not None else None), f

    def step(self, frame, dt):
        """-> ((roll, pitch, thr) offsets, measurement dict). Offsets are 0 when the picture is lost."""
        p, f = self.measure(frame)
        if f is not None and self.prev is not None and dt > 0.02:      # a tiny dt (first frame) blows the velocity up
            v = self.vh._between(self.prev, f)
            raw = np.array([v[0] / dt, v[1] / dt, (v[2] - 1.0) / dt]) if v is not None else np.zeros(3)
            self.vel = 0.5 * self.vel + 0.5 * raw
        if f is not None:
            self.prev = f
        if p is None:
            return (0, 0, 0), dict(ok=False, tx=0.0, ty=0.0, s=1.0, n=0)
        tx, ty, s, n = p
        vx, vy, vs = self.vel
        c = lambda x, lo, hi: int(max(lo, min(hi, x)))
        roll = c(self.kp * tx + self.kv * vx, -self.limit, self.limit)                    # picture right -> roll right
        thr = c(-(self.kp_y * (ty - self.target) + self.kv_y * vy), -self.thr_down, self.thr_up)
        pitch = c(-(self.ks * (s - 1.0) + self.kvs * vs), -self.limit, self.limit)        # closer -> pitch back
        if self.cam_back:
            roll, pitch = -roll, -pitch
        if self.thr_only:            # first flight: height only, sticks level, to see what the drone does by itself
            roll = pitch = 0
        return (roll, pitch, thr), dict(ok=True, tx=tx, ty=ty, s=s, n=n)

    def fence(self, m):
        """-> reason to land, or None."""
        if m["ty"] > min(3 * self.target, 100): return f"climbed far past the target ({m['ty']:.0f} px)"
        if abs(m["tx"]) > SIDE_FENCE_PX: return f"slid sideways {m['tx']:+.0f} px"
        if m["s"] > CLOSE_FENCE: return f"got closer (picture x{m['s']:.2f})"
        if m["s"] < FAR_FENCE: return f"backed off (picture x{m['s']:.2f})"
        return None



class PluginRise(Rise):
    """Same interface as Rise, but the frame-to-frame measurement comes from another file (--matcher FILE.py).

    The file must have fit(gray_a, gray_b) -> (wide, points_a, points_b, H or None), raising SystemExit when it
    cannot match, and similarity(points_a, points_b) -> complex scale*rotation. Yaron's wall_flow_v3.py is the model.
    """
    rekey_below, min_ok, lock_min = 14, 8, 15     # this matcher keeps ~25-35 points on a good frame: lower limits

    def __init__(self, path, **kw):
        super().__init__(**kw)
        import importlib.util
        spec = importlib.util.spec_from_file_location("matcher_plugin", path)
        self.m = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.m)

    @staticmethod
    def _gray(frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def lock(self, frame):
        self.ref = self.prev = self._gray(frame)
        p = cv2.goodFeaturesToTrack(self.ref, 300, .01, 10, blockSize=5)
        return 0 if p is None else len(p)

    def measure(self, frame):
        g = self._gray(frame)
        if self.ref is None:
            return None, g
        try:
            wide, x, y, H = self.m.fit(self.ref, g)
        except SystemExit:
            return None, g
        sc = self.m.similarity(x, y)
        c = (np.array(g.shape[::-1]) - 1) / 2
        if H is None:
            A = np.array([[sc.real, -sc.imag], [sc.imag, sc.real]]); sh = A @ (c - x.mean(0)) + y.mean(0) - c
        else:
            sh = cv2.perspectiveTransform(c.reshape(1, 1, 2), H).ravel() - c
        return (float(sh[0]), float(sh[1]), float(abs(sc)), len(x)), g


class Anchor:
    """Position against the frame locked IN THE AIR, kept alive with intermediate frames (Yaron's idea).

    One reference frame does not survive much motion (2026-12-13: 450 points on the floor, 29 after a 10 cm lift).
    So when the match gets thin but is still good, the current frame becomes the new reference and the offset
    measured so far is carried over. The position is always "offset so far" + "this frame against the reference".
    """

    def __init__(self, rise, rekey_below=None, min_ok=None):
        self.r = rise
        self.rekey_below = rekey_below if rekey_below is not None else getattr(rise, "rekey_below", 90)
        self.min_ok = min_ok if min_ok is not None else getattr(rise, "min_ok", 25)
        self.off = np.zeros(2); self.scale = 1.0; self.rekeys = 0

    def lock(self, frame):
        self.off[:] = 0; self.scale = 1.0; self.rekeys = 0
        return self.r.lock(frame)

    def update(self, frame):
        """-> dict(ok, x, y, s, n) : picture shift in px and size ratio since the lock."""
        p, f = self.r.measure(frame)
        if p is None or p[3] < self.min_ok:
            return dict(ok=False, x=float(self.off[0]), y=float(self.off[1]), s=self.scale, n=0 if p is None else p[3])
        tx, ty, s, n = p
        out = dict(ok=True, x=float(self.off[0] + tx), y=float(self.off[1] + ty), s=self.scale * s, n=n)
        if n < self.rekey_below and f is not None:          # thin but good: move the anchor here
            self.off += (tx, ty); self.scale *= s; self.r.ref = f; self.rekeys += 1
        return out


def hover_flight(drone, video, secs, trim_p, msvcrt, settle=2.0, matcher=None):
    """Take off with the drone's own program (it then holds its height by itself at throttle 128), lock the
    picture in the air, and hold place against it for `secs`. Returns the reason it ended."""
    from ufo_fly import TAKEOFF, TAKEOFF_S
    gains = dict(target_px=0, kp=0.25, kv=0.12, kp_y=0.5, kv_y=0.2, ks=160.0, kvs=8.0, limit=30, thr_up=30, thr_down=40)
    r = PluginRise(matcher, **gains) if matcher else Rise(**gains)
    a = Anchor(r)
    note(f"hover: matcher = {os.path.basename(matcher) if matcher else 'ORB (vision_hold.py)'}")
    out = os.path.join(HERE, "flights", time.strftime("%Y%m%d-%H%M%S") + "-hover")
    os.makedirs(out)
    log = csv.writer(open(os.path.join(out, "log.csv"), "w", newline=""))
    log.writerow("t phase ok x y s n rekeys roll pitch thr".split())
    vw = cv2.VideoWriter(os.path.join(out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    drone.press(TAKEOFF, TAKEOFF_S)
    t0 = time.time()
    t_lock = t0 + 1.5 + TAKEOFF_S + settle            # press() sends 1.5 s of neutral sticks first
    locked, last, last_t, lost_since, reason = False, None, time.time(), None, None
    prev, vel, end = None, np.zeros(3), t_lock + secs
    while time.time() < end and reason is None:
        if msvcrt.kbhit():
            if msvcrt.getch() == b" ":
                drone.emergency(); note("SPACE: motors off"); time.sleep(1.6); return "stop", out
            reason = "key: land"; break
        fr = video.frame
        if fr is None or fr is last:
            time.sleep(0.005); continue
        now = time.time(); dt = now - last_t; last, last_t = fr, now
        vw.write(cv2.resize(fr, (320, 240)))
        roll = thr = 0; pitch = trim_p; m = dict(ok=False, x=0.0, y=0.0, s=1.0, n=0)
        if not locked:
            if now >= t_lock:
                n = a.lock(fr)
                if n < getattr(r, "lock_min", MIN_POINTS):
                    reason = f"not enough detail in the air ({n} points)"
                else:
                    locked = True; note(f"hover: locked in the air on {n} points")
        else:
            m = a.update(fr)
            if not m["ok"]:
                lost_since = lost_since or now
                if now - lost_since > 1.0:
                    reason = "picture lost for 1 s"
            else:
                lost_since = None
                cur = np.array([m["x"], m["y"], m["s"]])
                if prev is not None and dt > 0.02:
                    vel = 0.6 * vel + 0.4 * (cur - prev) / dt
                prev = cur
                c = lambda v, lim: int(max(-lim, min(lim, v)))
                roll = c(r.kp * m["x"] + r.kv * vel[0], r.limit)                      # picture right -> roll right
                thr = c(-(r.kp_y * m["y"] + r.kv_y * vel[1]), 35)                     # picture down = climbed -> down
                pitch = c(trim_p - (r.ks * (m["s"] - 1.0) + r.kvs * vel[2]), 90)      # grew = closer -> back
                if abs(m["x"]) > 100: reason = f"slid sideways {m['x']:+.0f} px"
                elif abs(m["y"]) > 100: reason = f"height changed {m['y']:+.0f} px"
                elif m["n"] >= 2 * a.min_ok and m["s"] > 1.25: reason = f"got closer (x{m['s']:.2f})"
                elif m["n"] >= 2 * a.min_ok and m["s"] < 0.75: reason = f"backed off (x{m['s']:.2f})"
        log.writerow([f"{now - t0:.2f}", "hold" if locked else "takeoff", int(m["ok"]), f"{m['x']:.1f}", f"{m['y']:.1f}",
                      f"{m['s']:.3f}", m["n"], a.rekeys, roll, pitch, thr])
        with drone.lock:
            drone.sticks.update(roll=128 + roll, pitch=128 + pitch, thr=128 + thr, yaw=128)
    held = max(0.0, time.time() - t_lock)
    note(f"hover end: {reason or 'time is up'} | held {held:.1f} s of {secs:.0f} | new anchors {a.rekeys} | black box: {out}")
    # Land WITH the hold still running. 20261213-151450: the landing went back to neutral sticks, the lean-back
    # trim was gone, and the drone drifted forward into the wall. So: LAND flag, keep correcting roll and pitch
    # (never throttle) while the picture is still matched, fall back to the trim alone when it is lost.
    from ufo_fly import LAND
    drone.press(LAND, 1.0)
    t_land, last = time.time(), None
    while time.time() - t_land < 3.5:
        if msvcrt.kbhit() and msvcrt.getch() == b" ":
            drone.emergency(); note("SPACE: motors off"); time.sleep(1.6); vw.release(); return "stop", out
        fr = video.frame
        if fr is None or fr is last:
            time.sleep(0.005); continue
        last = fr
        vw.write(cv2.resize(fr, (320, 240)))
        roll, pitch = 0, trim_p
        m = a.update(fr) if locked else dict(ok=False, x=0.0, y=0.0, s=1.0, n=0)
        if m["ok"] and abs(m["x"]) < 120 and 0.7 < m["s"] < 1.3:
            c = lambda v, lim: int(max(-lim, min(lim, v)))
            roll = c(r.kp * m["x"], r.limit)
            pitch = c(trim_p - r.ks * (m["s"] - 1.0), 90)
        low = time.time() - t_land > 1.0                     # after the LAND flag: throttle down to settle
        log.writerow([f"{time.time() - t0:.2f}", "land", int(m["ok"]), f"{m['x']:.1f}", f"{m['y']:.1f}", f"{m['s']:.3f}",
                      m["n"], a.rekeys, roll, pitch, -128 if low else 0])
        with drone.lock:
            drone.sticks.update(roll=128 + roll, pitch=128 + pitch, yaw=128, thr=0 if low else 128)
    drone.emergency(); time.sleep(1.6)
    vw.release()
    return "landed: " + (reason or "time is up"), out


def selftest(path):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"cannot read {path}")
    if img.shape[0] > img.shape[1]:                       # a raw portrait frame: turn it upright like Video does
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    img = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
    r = Rise(target_px=20)
    print("reference points:", r.lock(img))
    def moved(dx, dy, zoom=1.0):
        M = np.float32([[zoom, 0, dx + 160 * (1 - zoom)], [0, zoom, dy + 120 * (1 - zoom)]])
        return cv2.warpAffine(img, M, (320, 240), borderMode=cv2.BORDER_REPLICATE)
    ok = True
    for name, (dx, dy, z), want in [
            ("still on the floor      ", (0, 0, 1.0), "thr>0"), ("climbed to the target   ", (0, 20, 1.0), "thr~0"),
            ("climbed past the target ", (0, 40, 1.0), "thr<0"), ("slid left (pic right)   ", (15, 20, 1.0), "roll>0"),
            ("slid right (pic left)   ", (-15, 20, 1.0), "roll<0"), ("came closer (pic grew)  ", (0, 20, 1.08), "pitch<0")]:
        r.prev, r.vel = r.ref, np.zeros(3)
        (roll, pitch, thr), m = r.step(moved(dx, dy, z), 0)
        good = m["ok"] and {"thr>0": thr > 5, "thr~0": abs(thr) <= 3, "thr<0": thr < -5, "roll>0": roll > 2,
                            "roll<0": roll < -2, "pitch<0": pitch < -5}[want]
        ok &= bool(good)
        print(f"{name} sent ({dx:+3d},{dy:+3d},x{z:.2f}) measured tx{m['tx']:+6.1f} ty{m['ty']:+6.1f} s{m['s']:.3f} "
              f"n={m['n']:3d} -> roll {roll:+3d} pitch {pitch:+3d} thr {thr:+3d}  want {want}: {'PASS' if good else 'FAIL'}")
    print("SELFTEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def wait_frame(video, secs=8):
    t = time.time()
    while video.frame is None and time.time() - t < secs:
        time.sleep(0.1)
    return video.frame is not None


def note(msg):
    """Print and keep in rise10_last.txt, so the result can be read after the terminal is closed."""
    print(msg)
    with open(os.path.join(HERE, "rise10_last.txt"), "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def die(msg):
    note("STOP: " + msg)
    sys.exit(1)


def main():
    if "--selftest" in sys.argv:
        selftest(sys.argv[sys.argv.index("--selftest") + 1])
    import msvcrt
    from ufo_fly import Drone, Video, TAKEOFF, LAND, TAKEOFF_S     # opens the link: 08 01 = motors off
    fly, dry, teach = "--fly" in sys.argv, "--dry" in sys.argv, "--teach" in sys.argv
    if "--hover" in sys.argv:
        # REAL FLIGHT: own takeoff + own height hold, picture locked in the air, hold place for N seconds
        i = sys.argv.index("--hover")
        secs = float(sys.argv[i + 1]) if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("-") else HOVER_DEFAULT_S
        trim = int(float(sys.argv[sys.argv.index("--pitch-trim") + 1])) if "--pitch-trim" in sys.argv else 0
        drone, video = Drone(), Video()
        flown = False
        try:
            if not wait_frame(video):
                die("no video from the drone (is the PC on the drone WiFi?)")
            if not drone.last_reply or time.time() - drone.last_reply > 2:
                die("NOT READY: no reply from the drone -> no takeoff")
            if input(f"REAL FLIGHT, hover {secs:.0f} s. Area clear, drone on the floor? Press Enter to FLY (n + Enter cancels): ").strip().lower() in ("n", "no"):
                die("cancelled")
            flown = True
            mt = sys.argv[sys.argv.index("--matcher") + 1] if "--matcher" in sys.argv else None
            if mt and not os.path.isabs(mt):
                mt = os.path.join(HERE, mt)
            hover_flight(drone, video, secs, trim, msvcrt, matcher=mt)
            flown = False          # it landed and stopped the motors itself (or SPACE did)
        finally:
            if flown:
                with drone.lock:
                    drone.sticks.update(roll=128, pitch=128, yaw=128, thr=128)
                drone.land_and_stop()
            drone.stop.set(); video.stop.set()
        return
    if fly + dry + teach != 1:
        sys.exit(__doc__)
    arg = lambda name, default: float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
    hold_s = arg("--hold", 4.0)
    # --manual: no takeoff program. Arm with the throttle gesture found on 2026-12-13 (arm_test2.py: full up 0.5 s,
    # then down -> the propellers idle), then lift with the throttle stick only, so the climb is ours from the start.
    manual = "--manual" in sys.argv
    trim_p = int(arg("--pitch-trim", 0))       # steady pitch offset; this drone creeps forward -> negative = lean back
    climb0 = int(arg("--climb-thr", 60))       # first throttle offset of the manual climb
    ramp = int(arg("--ramp", 15))              # added every 0.5 s until it lifts. 20261213-141715: the ramp reached
    #                                            +127 before it lifted (3.4 s) and it then jumped 50 cm/s -> try --ramp 0
    lift_wait = arg("--lift-wait", 5.0)        # give up when it has not left the floor after this long
    hover_drop = int(arg("--hover-drop", 8))   # after liftoff the throttle is centred this much under the liftoff value
    drone, video = Drone(), Video()
    took_off = False        # land + stop on exit only if a takeoff was really sent
    try:
        if not wait_frame(video):
            die("no video from the drone (is the PC on the drone WiFi?)")
        if teach:
            r = Rise(target_px=0)
            input("Motors are OFF. Put the drone on the floor facing the picture, then press Enter...")
            n = r.lock(video.frame)
            note(f"teach: reference points {n}")
            if n < MIN_POINTS:
                die("not enough detail in the picture: face something with more detail")
            input("Lift it STRAIGHT UP 10 cm (use a ruler), hold it still, then press Enter...")
            got = [m for m in (r.measure(video.frame)[0] for _ in range(10) if not time.sleep(0.1)) if m is not None]
            if len(got) < 5:
                die("the picture was lost while lifting: try again, keep it level")
            ty = float(np.median([g[1] for g in got])); tx = float(np.median([g[0] for g in got]))
            note(f"10 cm up = picture moved {ty:+.1f} px down ({tx:+.1f} px sideways), {len(got)}/10 frames matched")
            if ty < 6:
                die("under 6 px: too small to control (too far from the picture, or the sign is wrong)")
            json.dump(dict(px_per_10cm=ty, when=time.strftime("%Y-%m-%d %H:%M")), open(TEACH, "w"))
            print("saved", TEACH)
            return
        if not os.path.exists(TEACH):
            die("run --teach first (it learns how many pixels 10 cm is)")
        target = json.load(open(TEACH))["px_per_10cm"]
        r = Rise(target_px=target, cam_back="--cam-back" in sys.argv, thr_only="--thr-only" in sys.argv,
                 kv_y=arg("--kv-y", 0.25))
        n = r.lock(video.frame)
        print(f"target {target:.1f} px = 10 cm | reference points {n}")
        if n < MIN_POINTS:
            die("NOT READY: not enough detail in the picture -> no takeoff")
        if fly and (not drone.last_reply or time.time() - drone.last_reply > 2):
            die("NOT READY: no reply from the drone -> no takeoff")
        out = os.path.join(HERE, "flights", time.strftime("%Y%m%d-%H%M%S") + ("-rise10" if fly else "-rise10dry"))
        os.makedirs(out)
        log = csv.writer(open(os.path.join(out, "log.csv"), "w", newline=""))
        log.writerow("t ok tx ty s n roll pitch thr lifted".split())
        vw = cv2.VideoWriter(os.path.join(out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
        if fly:
            if input("REAL FLIGHT. Area clear, drone on the floor? Press Enter to FLY (or type n + Enter to cancel): ").strip().lower() in ("n", "no"):
                die("cancelled")
            if manual:
                took_off = True
                for thr_arm, secs in ((0, 1.0), (255, 0.5), (0, 1.5)):       # the arming gesture
                    with drone.lock:
                        drone.active = True
                        drone.sticks.update(roll=128, pitch=128, yaw=128, thr=thr_arm)
                    t_end = time.time() + secs
                    while time.time() < t_end:
                        if msvcrt.kbhit() and msvcrt.getch() == b" ":
                            drone.emergency(); took_off = False; note("SPACE during arming: motors off")
                            time.sleep(1.6); return
                        time.sleep(0.02)
                r.lock(video.frame)                 # idling propellers shake the picture a little: lock again
            else:
                drone.press(TAKEOFF, TAKEOFF_S); took_off = True
        t0, last, last_t, lost_since, reason, thr_ramp = time.time(), None, time.time(), None, None, 0
        airborne_from = t0 if manual else t0 + 1.5 + TAKEOFF_S     # press() sends 1.5 s of neutral sticks first
        lifted, hover = not manual, None
        end = (airborne_from + (lift_wait + 1 if manual else 0) + hold_s) if fly else t0 + 20
        while time.time() < end and reason is None:
            if msvcrt.kbhit():
                k = msvcrt.getch()
                if k == b" ":
                    drone.emergency(); took_off = False; print("SPACE: motors off"); time.sleep(1.6); return
                reason = "key: land"; break
            fr = video.frame
            if fr is None or fr is last:
                time.sleep(0.005); continue
            now = time.time()
            (roll, pitch, thr), m = r.step(fr, now - last_t)
            last, last_t = fr, now
            vw.write(cv2.resize(fr, (320, 240)))
            if not m["ok"]:
                lost_since = lost_since or now
                roll = pitch = thr = 0
                if now - lost_since > LOST_S and (fly and now > airborne_from):
                    reason = "picture lost"
            else:
                lost_since = None
                if fly and now > airborne_from and lifted and m["n"] >= 40:      # few points = unreliable size
                    reason = r.fence(m)
            if fly and manual and not lifted:
                if m["ok"] and (abs(m["ty"]) > 6 or abs(m["tx"]) > 6):       # the picture moved = it left the floor
                    lifted, end = True, now + hold_s
                    # 20261213-141844: +55 for 8 s never lifted, so after the gesture the throttle is NOT "128 = hold":
                    # it lifts only near the top. Keep flying around the throttle it lifted at, not around 128.
                    hover = thr_ramp - hover_drop
                    note(f"liftoff seen at +{now - airborne_from:.2f} s, throttle offset was {thr_ramp:+d}")
                elif now - airborne_from > lift_wait:
                    reason = f"no liftoff in {lift_wait:.0f} s"
                else:
                    thr_ramp = min(127, climb0 + int((now - airborne_from) / 0.5) * ramp)
                    roll, pitch, thr = 0, 0, thr_ramp
            if fly and manual and lifted and hover is not None:
                thr = max(-127, min(127, hover + max(-80, min(20, thr))))
            # the lean-back trim only once it flies: on the floor at full throttle a strong pitch command can only
            # slow two motors down, which takes away lift (trim -60: no liftoff at 255 in 20261213-142057 / -142301,
            # trim -30: liftoff in 20261213-141715)
            if lifted:
                pitch = max(-100, min(100, pitch + trim_p))
            log.writerow([f"{now - t0:.2f}", int(m["ok"]), f"{m['tx']:.1f}", f"{m['ty']:.1f}", f"{m['s']:.3f}", m["n"],
                          roll, pitch, thr, int(lifted)])
            if fly and now > airborne_from:
                with drone.lock:
                    drone.sticks.update(roll=128 + roll, pitch=128 + pitch, thr=128 + thr, yaw=128)
            if dry:
                print(f"{'ok  ' if m['ok'] else 'LOST'} tx{m['tx']:+6.1f} ty{m['ty']:+6.1f} (target {target:.0f}) "
                      f"s{m['s']:.3f} n={m['n']:3d} -> roll {roll:+3d} pitch {pitch:+3d} thr {thr:+3d}")
        note(f"end: {reason or 'time is up'} | black box: {out}")
        vw.release()
    finally:
        if took_off:
            with drone.lock:
                drone.sticks.update(roll=128, pitch=128, yaw=128, thr=128)
            drone.land_and_stop()
        drone.stop.set(); video.stop.set()


if __name__ == "__main__":
    main()
