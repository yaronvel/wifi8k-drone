"""Wall hover (phase 3): lock a front-camera wall reference at takeoff start, hold with clamped PD + trim.

Reference at t=0. Ignore image-y (altitude) through climb/stop-climb until |vy| is nearly zero, then
lock a fresh altitude reference and enable full x/y/s hold.

Match failures stay invalid (no synthetic x=0,y=0,s=1). Vision runs on a worker thread; the
control loop uses a monotonic clock and the latest measurement with an explicit age.
Image scale is monocular and may track distant scenery — see conf_s / documentation in
wall_hover_vision.py. Persistent tracking loss triggers a safe land (not a false hover).

Default console entry: classic HOLD — ARM, hold thr CLIMB_THR (+37.5) until |picture-y| moves;
PD pitch/roll active. Every frame is saved/pushed.
Pass --calibrate (or WALL_HOVER_CALIBRATE=1) for supervised takeoff-throttle staircase.
If lateral error is still growing (x and vx same sign), roll push ramps up until the slide reverses, then decays.

Signs (front camera, same as vision_hold / rise10):
  picture right (x > 0)  -> drone drifted left  -> roll right  (+)
  picture down  (y > 0)  -> drone climbed       -> throttle down (-)
  picture grows (s > 1)  -> drone came closer   -> pitch back    (-)
  (scale→distance is approximate; low conf_s means do not trust physical range)

  python wall_hover.py --selftest
  python wall_hover.py --dry 20
  python wall_hover.py --fly 120 --pitch-trim 0
  python wall_hover.py --fly 120 --load-trim
  python wall_hover.py --fly 8 --calibrate   # supervised takeoff-throttle staircase
  python wall_hover_replay.py --compare

Trim defaults to zeros for diagnostic flights. Pass --load-trim to restore trim.json.
SPACE = motors off at once; any other key = land.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from typing import Optional

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRIM_PATH = os.path.join(HERE, "trim.json")
DEFAULT_MATCHER = os.path.join(HERE, "wall_flow_v3.py")

# Tracking failure → safe land (flight 153420 had ~1.1s consecutive match loss).
TRACK_LOST_LAND_S = 1.0
MEASUREMENT_STALE_MS = 250.0


class WallHoverControl:
    """u = clamp(Kp*error + Kv*rate + trim + push). Trim integrates residual velocity (anti-drift).

    roll_push: while |x| grows (ex*vx > 0), add restoring stick and raise the roll clamp
    until vx flips; decay when recovering or near center.
    """

    def __init__(
        self,
        kp=0.21,  # 0.8× prior 0.2625 (roll −20%)
        kv=0.1008,  # 0.8× prior 0.126 (roll −20%)
        kp_y=0.5,
        kv_y=0.2,
        ks=322.56,  # 0.7× prior 460.8 (pitch −30%)
        kvs=18.816,  # 0.7× prior 26.88 (pitch −30%)
        ki=0.08,
        dead_px=3.0,
        dead_s=0.01,  # react once |s-1| > 1% (was 2%)
        limit=31,  # half of 63
        pitch_limit=72,  # 0.8× prior 90
        thr_limit=40,
        trim_limit=30,
        pitch_bias=0.0,  # diagnostic y-abort: no constant lean
        trim=(0.0, 0.0, 0.0),
        roll_limit_max=44,  # half of 89
        roll_push_rate=29.4,  # 0.8× prior 36.75 (roll −20%)
        roll_push_decay=50.0,
        # Attitude-over-altitude: when roll/pitch demand is high, add thr so motors
        # keep authority for lateral/pitch correction. Altitude thr-cuts are always
        # allowed when the PD wants to lower (no alternate allow/block).
        att_priority_start=0.25,
        att_priority_full=0.80,
        att_thr_boost=9.0,
        # Short-horizon scale prediction for earlier pitch-back when closing (vs > 0).
        scale_pred_horizon_s=0.25,
        scale_pred_min_vs=0.08,
    ):
        self.kp, self.kv = kp, kv
        self.kp_y, self.kv_y = kp_y, kv_y
        self.ks, self.kvs = ks, kvs
        self.ki = ki
        self.dead_px, self.dead_s = dead_px, dead_s
        self.limit, self.thr_limit = limit, thr_limit
        self.pitch_limit = int(pitch_limit)
        self.trim_limit = trim_limit
        self.pitch_bias = float(pitch_bias)
        self.roll_limit_max = float(roll_limit_max)
        self.roll_push_rate = float(roll_push_rate)
        self.roll_push_decay = float(roll_push_decay)
        self.att_priority_start = float(att_priority_start)
        self.att_priority_full = float(att_priority_full)
        self.att_thr_boost = float(att_thr_boost)
        self.scale_pred_horizon_s = float(scale_pred_horizon_s)
        self.scale_pred_min_vs = float(scale_pred_min_vs)
        self.roll_push = 0.0
        self.trim = np.array(trim, dtype=float)  # roll, pitch, thr offsets
        if self.trim.shape != (3,):
            tarr = np.zeros(3)
            tarr[: min(3, len(self.trim))] = self.trim.ravel()[:3]
            self.trim = tarr
        self.prev = None
        self.vel = np.zeros(3)

    @staticmethod
    def _dz(x, dead):
        if abs(x) < dead:
            return 0.0
        return float(x - np.sign(x) * dead)

    def reset_motion(self):
        self.prev = None
        self.vel[:] = 0
        self.roll_push = 0.0

    def step(self, x, y, s, dt, learn_trim=True, scale_weight=1.0, frame_id=None):
        """-> (roll, pitch, thr) stick offsets from 128, and a measurement dict.

        learn_trim: False on invalid/unconfirmed measurements (do not write trim).
        scale_weight: 0..1 monocular scale confidence — reduces pitch from s when low.
        frame_id: optional camera/measurement frame id.
        """
        cur = np.array([float(x), float(y), float(s)], dtype=float)
        if self.prev is not None and dt > 0.02:
            raw_v = (cur - self.prev) / dt
            # scale channel of prev/cur is absolute scale, rate is d(s)/dt
            self.vel = 0.6 * self.vel + 0.4 * raw_v
        self.prev = cur

        w_s = float(np.clip(scale_weight, 0.0, 1.0))
        ex = self._dz(x, self.dead_px)
        ey = self._dz(y, self.dead_px)
        vx, vy, vs = self.vel

        # Short-horizon predicted scale when reliably closing (positive vs). Feeds the same
        # ks channel — not a second derivative stack — so pitch reacts earlier to forward drift.
        s_pred = float(s)
        es_meas = self._dz(s - 1.0, self.dead_s) * w_s
        pitch_from_s = self.ks * es_meas
        pitch_from_vs = self.kvs * vs
        if w_s >= 0.25 and vs >= self.scale_pred_min_vs and self.scale_pred_horizon_s > 0.0:
            s_pred = float(s) + float(vs) * self.scale_pred_horizon_s
            es_pred = self._dz(s_pred - 1.0, self.dead_s) * w_s
            # Use the more urgent closing error (predicted or measured).
            if es_pred > es_meas:
                pitch_from_s = self.ks * es_pred
                es_meas = es_pred

        if dt > 0:
            if learn_trim:
                # Integrate residual image velocity into trim (same idea as vision_hold).
                self.trim += self.ki * np.array([vx, -16.0 * vs, -vy]) * dt  # 0.8× prior -20 pitch trim
                self.trim = np.clip(self.trim, -self.trim_limit, self.trim_limit)

            # Lateral slide still getting worse -> ramp extra restoring roll until vx flips.
            losing = abs(ex) > self.dead_px and ex * vx > 0.0
            max_push = max(0.0, self.roll_limit_max - self.limit)
            if losing:
                self.roll_push = min(max_push, self.roll_push + self.roll_push_rate * dt)
            else:
                self.roll_push = max(0.0, self.roll_push - self.roll_push_decay * dt)

        def clamp(v, lim):
            return int(max(-lim, min(lim, v)))

        raw_roll = self.kp * ex + self.kv * vx + self.trim[0]
        if self.roll_push > 0.0 and abs(ex) > self.dead_px:
            raw_roll += math.copysign(self.roll_push, ex)
        roll_lim = self.limit + self.roll_push
        roll = clamp(raw_roll, roll_lim)
        pitch = clamp(
            self.pitch_bias - (pitch_from_s + pitch_from_vs) + self.trim[1],
            self.pitch_limit,
        )
        # Altitude thr PD only (no attitude boost here).
        thr_alt_raw = float(-(self.kp_y * ey + self.kv_y * vy) + self.trim[2])
        thr_alt = thr_alt_raw

        # Attitude demand → separate thr compensation (applied by FlightCore in COAST/STOP/HOLD).
        roll_dem = abs(roll) / max(roll_lim, 1.0)
        pitch_dem = abs(pitch - self.pitch_bias) / max(float(self.pitch_limit), 1.0)
        att_demand = max(roll_dem, pitch_dem)
        lo, hi = self.att_priority_start, self.att_priority_full
        if att_demand <= lo or hi <= lo:
            att_yield = 0.0
        elif att_demand >= hi:
            att_yield = 1.0
        else:
            att_yield = (att_demand - lo) / (hi - lo)
        # When PD wants to lower altitude, always allow the full thr-cut (even under
        # attitude demand). thr_att still boosts motors for roll/pitch authority.
        alt_cut_eligible = bool(thr_alt_raw < 0.0 and att_yield > 0.0)
        alt_cut_allow = bool(alt_cut_eligible)
        thr_att = float(self.att_thr_boost * att_yield)  # >= 0; never restores climb_thr
        thr = clamp(thr_alt + thr_att, self.thr_limit)
        return (roll, pitch, thr), dict(
            x=float(x),
            y=float(y),
            s=float(s),
            vx=float(vx),
            vy=float(vy),
            vs=float(vs),
            trim_r=float(self.trim[0]),
            trim_p=float(self.trim[1]),
            trim_t=float(self.trim[2]),
            roll_push=float(self.roll_push),
            roll=roll,
            pitch=pitch,
            thr=thr,
            thr_alt=float(thr_alt),
            thr_alt_raw=float(thr_alt_raw),
            thr_att=float(thr_att),
            att_demand=float(att_demand),
            att_yield=float(att_yield),
            alt_cut_eligible=1.0 if alt_cut_eligible else 0.0,
            alt_cut_allow=1.0 if alt_cut_allow else 0.0,
            s_pred=float(s_pred),
            pitch_from_s=float(pitch_from_s),
            pitch_from_vs=float(pitch_from_vs),
            es_scale=float(es_meas),
        )



def load_trim(path=TRIM_PATH):
    if not os.path.exists(path):
        return (0.0, 0.0, 0.0)
    try:
        data = json.load(open(path))
        t = data.get("trim", [0, 0])
        out = [0.0, 0.0, 0.0]
        for i, v in enumerate(t[:3]):
            out[i] = float(v)
        return tuple(out)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return (0.0, 0.0, 0.0)


def save_trim(trim, path=TRIM_PATH, source="wall_hover"):
    payload = {
        "trim": [float(trim[0]), float(trim[1])]
        + ([float(trim[2])] if len(trim) > 2 and abs(trim[2]) > 1e-6 else []),
        "from": source,
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(payload, open(path, "w"), indent=2)
    note(f"saved trim {payload['trim']} -> {path}")


def default_flight_trim(load=False):
    """Diagnostic flights start at zero trim unless --load-trim / load=True."""
    return load_trim() if load else (0.0, 0.0, 0.0)


def _results_day_dir(out_dir):
    name = os.path.basename(out_dir)
    day = name[:8] if len(name) >= 8 else time.strftime("%Y%m%d")
    dst_dir = os.path.join(HERE, "results", day)
    os.makedirs(dst_dir, exist_ok=True)
    return name, day, dst_dir


def save_reference_frame(frame, out_dir):
    """Write the lock frame under the flight folder and under results/<day>/."""
    import shutil

    local = os.path.join(out_dir, "reference.jpg")
    cv2.imwrite(local, frame)
    name, _day, dst_dir = _results_day_dir(out_dir)
    shared = os.path.join(dst_dir, name + "-reference.jpg")
    shutil.copy2(local, shared)
    note(f"reference saved: {local} and {shared}")
    return local, shared


def save_local_reference_frame(frame, out_dir, *, index: int = 0, reference_id: int = -1):
    """Write an accepted independent local reference (distinct from origin reference.jpg).

    Filenames include both a sequential index and the LOCAL reference frame ID so
    each acquisition is identifiable after reacquisition.
    """
    import shutil

    rid = int(reference_id) if reference_id is not None else -1
    tag = f"{index:02d}_id{rid}" if rid >= 0 else f"{index:02d}"
    local = os.path.join(out_dir, f"local-reference-{tag}.jpg")
    cv2.imwrite(local, frame)
    name, _day, dst_dir = _results_day_dir(out_dir)
    shared = os.path.join(dst_dir, f"{name}-local-reference-{tag}.jpg")
    shutil.copy2(local, shared)
    note(f"local reference saved: {local} and {shared}")
    return local, shared


def save_flow_frame(frame, frames_dir, index, t_sec):
    """Save one frame that wall_flow / the matcher receives (resized JPEG)."""
    os.makedirs(frames_dir, exist_ok=True)
    path = os.path.join(frames_dir, f"{index:05d}_t{t_sec:07.2f}.jpg")
    small = frame
    if frame.shape[1] != 320 or frame.shape[0] != 240:
        small = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return path


def share_flow_frames(out_dir):
    """Copy flights/<run>/frames into results/<day>/<run>-frames/ for git sharing."""
    import shutil

    src = os.path.join(out_dir, "frames")
    if not os.path.isdir(src):
        return None
    name, _day, dst_dir = _results_day_dir(out_dir)
    shared = os.path.join(dst_dir, name + "-frames")
    if os.path.isdir(shared):
        shutil.rmtree(shared)
    shutil.copytree(src, shared)
    n = len([f for f in os.listdir(shared) if f.lower().endswith(".jpg")])
    note(f"flow frames shared: {n} jpgs -> {shared}")
    return shared


def push_flight_artifacts_to_git(out_dir):
    """Commit and push reference + wall_flow frames under results/<day>/ for this run."""
    import subprocess

    name, day, _dst = _results_day_dir(out_dir)
    share_flow_frames(out_dir)
    rel_day = os.path.join("real", "ufo", "results", day)
    repo = os.path.dirname(os.path.dirname(HERE))  # cave-drone-gz root
    abs_day = os.path.join(repo, rel_day)
    if not os.path.isdir(abs_day):
        note(f"skip git push: no results dir {abs_day}")
        return False
    # Share reference, frames, and Wi-Fi/UDP diagnostic artifacts for this run.
    import shutil

    flight_dir = out_dir
    for extra in (
        "udp-replies.csv",
        "flight_wifi_summary.json",
        "flight_local_summary.json",
        "flight_events.json",
        "flight_control_timing.json",
    ):
        src_extra = os.path.join(flight_dir, extra)
        if os.path.isfile(src_extra):
            dst_extra = os.path.join(abs_day, f"{name}-{extra}")
            try:
                shutil.copy2(src_extra, dst_extra)
            except OSError as e:
                note(f"copy {extra} failed: {e!r}")
    paths = []
    ref_rel = os.path.join(rel_day, name + "-reference.jpg")
    frames_rel = os.path.join(rel_day, name + "-frames")
    if os.path.exists(os.path.join(repo, ref_rel)):
        paths.append(ref_rel)
    if os.path.isdir(os.path.join(repo, frames_rel)):
        paths.append(frames_rel)
    for extra in (
        "udp-replies.csv",
        "flight_wifi_summary.json",
        "flight_local_summary.json",
        "flight_events.json",
        "flight_control_timing.json",
    ):
        extra_rel = os.path.join(rel_day, f"{name}-{extra}")
        if os.path.exists(os.path.join(repo, extra_rel)):
            paths.append(extra_rel)
    if not paths:
        note("skip git push: no reference/frames to share")
        return False
    try:
        add = ["git", "add", "--"] + paths
        r = subprocess.run(add, cwd=repo, capture_output=True, text=True)
        if r.returncode != 0:
            note("git add failed: " + ((r.stderr or r.stdout or "").strip()))
            return False
        r = subprocess.run(
            ["git", "commit", "-q", "-m", "Wall hover frames " + name],
            cwd=repo,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            blob = (r.stdout or "") + (r.stderr or "")
            if "nothing to commit" in blob:
                note("git: nothing new to commit for frames/reference")
                return False
            note("git commit failed: " + (blob.strip() or str(r.returncode)))
            return False
        r = subprocess.run(["git", "push", "-q"], cwd=repo, capture_output=True, text=True)
        if r.returncode != 0:
            note(
                "git push failed (often no internet on drone WiFi). "
                "Frames are local under flights/ and results/; ufo_session pushes after home WiFi. "
                + ((r.stderr or r.stdout or "").strip())
            )
            return False
        note(f"pushed to git: {', '.join(paths)}")
        return True
    except OSError as e:
        note(f"git push error: {e}")
        return False


def note(msg):
    print(msg)
    with open(os.path.join(HERE, "wall_hover_last.txt"), "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def die(msg):
    note("STOP: " + msg)
    sys.exit(1)


def wait_frame(video, secs=8):
    t = time.time()
    while video.frame is None and time.time() - t < secs:
        time.sleep(0.1)
    return video.frame is not None


def make_anchor(matcher_path):
    from rise10 import Anchor, PluginRise

    gains = dict(
        target_px=0,
        kp=0.25,
        kv=0.12,
        kp_y=0.5,
        kv_y=0.2,
        ks=160.0,
        kvs=8.0,
        limit=30,
        thr_up=30,
        thr_down=40,
    )
    rise = PluginRise(matcher_path, **gains)
    return Anchor(rise), rise


def fence(m, min_ok):
    if abs(m["x"]) > 100:
        return f"slid sideways {m['x']:+.0f} px"
    if abs(m["y"]) > 100:
        return f"height changed {m['y']:+.0f} px"
    if m["n"] >= 2 * min_ok and m["s"] > 1.25:
        return f"got closer (x{m['s']:.2f})"
    if m["n"] >= 2 * min_ok and m["s"] < 0.75:
        return f"backed off (x{m['s']:.2f})"
    return None


# Armed: hardcode thr until picture-y moves, brief stop cut, then float for wall pitch.
# Altitude (y) stays ignored until climb is stopped AND |vy| is nearly calm, then re-lock.
CLIMB_THR = 52.0  # hold this until y moves (= TAKEOFF_THR 180 − 128)
CLIMB_GIVE_UP = 25.0  # abort if no picture-y in this many seconds
Y_CLIMB_PX = 10  # |picture-y| vs t0/live this far => climb started (sign can flip)
LIFT_PX = 20  # stronger |y| move => definitely left the floor
STOP_CLIMB_AFTER_S = 0.5  # how long to hold the thr cut after y-change
STOP_CLIMB_THR = -20  # brief cut only — kill rise; -40 was too hard (far drift + rekeys in cut)
FLOAT_THR = 12  # after cut / hover: hold altitude while pitching/rolling
VY_LOCK_THRESH_PX_S = 12.0  # |vy_ema| must stay at/below this to enable y
VY_LOCK_STREAK = 4  # consecutive calm samples before altitude re-lock (~0.3–0.5 s)
ALT_LOCK_GIVE_UP_S = 8.0  # after stop-climb, abort if never calm enough to lock y
# Closing on the wall (s grows): escalate pitch-back until scale really moves away
# (same idea as thr until y moves / roll_push until vx flips) — not a soft time cap only.
CLOSE_START = 1.05  # begin push-back once picture is ~5% larger than ref
CLOSE_STEP = 10  # 0.8× prior 12 (was 4 before 3x)
CLOSE_STEP_S = 0.12
CLOSE_MAX_EXTRA = 204  # 0.8× prior 255 (was 85 before 3x)
CLOSE_SETTLE_DS = 0.04  # s must fall this far from peak = real push-back working
CLOSE_VS_RELIEF = -0.08  # or scale rate clearly shrinking
# Velocity-aware release of close_extra once approach reverses (stick units / s).
CLOSE_RELEASE_VS_START = -0.03
CLOSE_RELEASE_VS_FAST = -0.20
CLOSE_RELEASE_RATE_SLOW = 150.0
CLOSE_RELEASE_RATE_FAST = 800.0
CLOSE_RESUME_VS = 0.05  # hysteresis before re-escalating after relief
# During takeoff (ignore_y): keep pitch aggressive; do NOT slam roll (100428: roll +70
# with x→+54 while pitch already −90 and thr low — sideways thrash into the wall).
TAKEOFF_ROLL_GAIN = 1.0  # was 2.0 — lateral 2× was overpowering
TAKEOFF_PITCH_GAIN = 1.6  # 0.8× prior 2.0 (s-channel PD pitch)
TAKEOFF_ROLL_LIMIT = 74  # 3x then −30% (35→105→74)
CLOSE_ROLL_LIMIT = 25  # 3x then −30% (12→36→25)
TAKEOFF_CLOSE_STEP = 19  # 0.8× prior 24 (was 8 before 3x)
DEBUG_ROLL_ZERO = False  # debug: set True to force roll stick to 0 always


def frame_to_frame_shift(rise, prev_gray, frame):
    """Measure (tx, ty, s, n) of prev_gray -> frame using the same matcher as hold."""
    if prev_gray is None:
        return None
    old = rise.ref
    rise.ref = prev_gray
    try:
        p, _g = rise.measure(frame)
    finally:
        rise.ref = old
    return p


# Exact arm gesture durations — FlightCore advances these without blocking the control loop.
from wall_hover_core import ARM_STEPS, ARM_TOTAL_S  # noqa: E402


def arm_motors(drone, msvcrt):
    """Throttle gesture that starts motors without the takeoff program.

    Same idea as ref_hover (0 → full-up blip → settle), but we finish at thr=128 (stick
    center), not thr=0. Leaving absolute 0 (= −128 from center) for 1.5 s after a +127
    spike looked like it could trip throttle protection and then refuse to climb.
    -> False if a key stopped it (motors are then cut).

    Note: run_control_loop uses the same ARM_STEPS non-blockingly inside FlightCore so
    vision/watchdog keep running. This blocking helper remains for callers/tests that
    need the exact production timing in isolation.
    """
    note("wall_hover: ARM by the code (throttle 0, 255, 128)")
    # absolute stick bytes 0..255 (center 128). Not the ±127 offsets used after liftoff.
    for thr_arm, secs_arm in ARM_STEPS:
        with drone.lock:
            drone.active = True
            drone.sticks.update(roll=128, pitch=128, yaw=128, thr=thr_arm)
        t = time.time()
        while time.time() - t < secs_arm:
            if msvcrt is not None and msvcrt.kbhit():
                msvcrt.getch()
                drone.emergency()
                time.sleep(1.6)
                return False
            time.sleep(0.02)
    return True


def _want_stabilize(stabilize) -> bool:
    """Classic HOLD is the default. Opt into calibration with stabilize=False / WALL_HOVER_CALIBRATE=1."""
    if stabilize is not None:
        return bool(stabilize)
    env_cal = (os.environ.get("WALL_HOVER_CALIBRATE") or "").strip().lower()
    if env_cal in ("1", "true", "yes", "calibrate"):
        return False
    env = (os.environ.get("WALL_HOVER_STABILIZE") or "").strip().lower()
    if env in ("0", "false", "no", "off", "calibrate"):
        return False
    return True


def run_loop(
    drone,
    video,
    secs,
    ctrl,
    matcher_path,
    msvcrt,
    settle=3.0,
    fly=True,
    persist_trim=False,
    on_safety_action=None,
    stabilize=None,
):
    """Entry used by console and CLI.

    Default: classic wall-hover HOLD/stabilization.
    Pass stabilize=False (or WALL_HOVER_CALIBRATE=1 / --calibrate) for takeoff-throttle calibration.

    `settle` is kept as CLI compatibility but ignored in both modes.
    persist_trim: if False (default diagnostic), do not write trim.json.
    on_safety_action: optional callback invoked immediately on LAND/EMERGENCY,
    before cleanup/git (console should pass land_like_code and skip duplicate land).
    """
    del settle
    if not _want_stabilize(stabilize):
        from takeoff_calibration import run_supervised_calibration_flight

        land_done = {"v": False}

        def _land_fn():
            if land_done["v"]:
                return
            land_done["v"] = True
            if on_safety_action is not None:
                on_safety_action("land")
            else:
                try:
                    drone.land_and_stop()
                except Exception:
                    try:
                        drone.emergency()
                    except Exception:
                        pass

        note("wall_hover: supervised takeoff calibration")
        reason, out_dir = run_supervised_calibration_flight(
            drone,
            video,
            msvcrt,
            matcher_path=matcher_path,
            workspace_root=HERE,
            store_path=os.path.join(HERE, "flights", "takeoff_calibration.json"),
            observe_s=min(3.0, float(secs) if secs else 3.0),
            max_total_s=max(8.0, float(secs) if secs else 8.0),
            note=note,
            arm_fn=arm_motors,
            land_fn=_land_fn,
            preserve_connection=True,
        )
        if str(reason).startswith("emergency:") or reason == "stop" or str(reason).startswith("stop"):
            try:
                drone.emergency()
            except Exception:
                pass
            if on_safety_action is not None:
                try:
                    on_safety_action("emergency")
                except Exception:
                    pass
        try:
            run_loop.last_flight_terminated = True  # type: ignore[attr-defined]
            run_loop.last_reason = reason  # type: ignore[attr-defined]
        except Exception:
            pass
        return reason, out_dir

    # --- classic stabilization / HOLD path ---
    out = os.path.join(HERE, "flights", time.strftime("%Y%m%d-%H%M%S") + "-wallhover")
    os.makedirs(out)
    from wall_hover_runtime import run_control_loop

    return run_control_loop(
        drone=drone,
        video=video,
        secs=secs,
        ctrl=ctrl,
        matcher_path=matcher_path,
        msvcrt=msvcrt,
        fly=fly,
        persist_trim=persist_trim,
        out=out,
        note=note,
        save_reference_frame=save_reference_frame,
        save_local_reference_frame=save_local_reference_frame,
        push_flight_artifacts_to_git=push_flight_artifacts_to_git,
        arm_motors=arm_motors,
        save_trim=save_trim,
        fence=fence,
        CLIMB_THR=CLIMB_THR,
        CLIMB_GIVE_UP=CLIMB_GIVE_UP,
        Y_CLIMB_PX=Y_CLIMB_PX,
        LIFT_PX=LIFT_PX,
        STOP_CLIMB_AFTER_S=STOP_CLIMB_AFTER_S,
        STOP_CLIMB_THR=STOP_CLIMB_THR,
        FLOAT_THR=FLOAT_THR,
        VY_LOCK_THRESH_PX_S=VY_LOCK_THRESH_PX_S,
        VY_LOCK_STREAK=VY_LOCK_STREAK,
        ALT_LOCK_GIVE_UP_S=ALT_LOCK_GIVE_UP_S,
        CLOSE_START=CLOSE_START,
        CLOSE_STEP=CLOSE_STEP,
        CLOSE_STEP_S=CLOSE_STEP_S,
        CLOSE_MAX_EXTRA=CLOSE_MAX_EXTRA,
        CLOSE_SETTLE_DS=CLOSE_SETTLE_DS,
        CLOSE_VS_RELIEF=CLOSE_VS_RELIEF,
        CLOSE_RELEASE_VS_START=CLOSE_RELEASE_VS_START,
        CLOSE_RELEASE_VS_FAST=CLOSE_RELEASE_VS_FAST,
        CLOSE_RELEASE_RATE_SLOW=CLOSE_RELEASE_RATE_SLOW,
        CLOSE_RELEASE_RATE_FAST=CLOSE_RELEASE_RATE_FAST,
        CLOSE_RESUME_VS=CLOSE_RESUME_VS,
        TAKEOFF_ROLL_GAIN=TAKEOFF_ROLL_GAIN,
        TAKEOFF_PITCH_GAIN=TAKEOFF_PITCH_GAIN,
        TAKEOFF_ROLL_LIMIT=TAKEOFF_ROLL_LIMIT,
        CLOSE_ROLL_LIMIT=CLOSE_ROLL_LIMIT,
        TAKEOFF_CLOSE_STEP=TAKEOFF_CLOSE_STEP,
        DEBUG_ROLL_ZERO=DEBUG_ROLL_ZERO,
        on_safety_action=on_safety_action,
    )


def selftest():
    """Synthetic sign check: no drone. Picture motion -> stick directions from WallHoverControl."""
    ctrl = WallHoverControl(trim=(0, 0, 0), pitch_bias=0, ki=0.0)
    cases = [
        ("still", 0, 0, 1.0, lambda r, p, t: abs(r) <= 1 and abs(p) <= 1 and abs(t) <= 1),
        ("pic right (drone left)", 20, 0, 1.0, lambda r, p, t: r > 2),
        ("pic left (drone right)", -20, 0, 1.0, lambda r, p, t: r < -2),
        ("pic down (climbed)", 0, 20, 1.0, lambda r, p, t: t < -2),
        ("pic up (descended)", 0, -20, 1.0, lambda r, p, t: t > 2),
        ("pic grew (closer)", 0, 0, 1.08, lambda r, p, t: p < -2),
        ("pic shrank (farther)", 0, 0, 0.92, lambda r, p, t: p > 2),
    ]
    ok = True
    for name, x, y, s, check in cases:
        ctrl.reset_motion()
        (roll, pitch, thr), _ = ctrl.step(x, y, s, 0.05)
        (roll, pitch, thr), _ = ctrl.step(x, y, s, 0.05)  # second tick so rates settle
        good = check(roll, pitch, thr)
        ok &= bool(good)
        print(
            f"{name:28s} x{x:+3.0f} y{y:+3.0f} s{s:.2f} -> "
            f"roll {roll:+3d} pitch {pitch:+3d} thr {thr:+3d}  {'PASS' if good else 'FAIL'}"
        )
    # Trim should grow when a constant velocity persists (anti-drift).
    ctrl = WallHoverControl(trim=(0, 0, 0), ki=0.5, kp=0, kv=0, kp_y=0, kv_y=0, ks=0, kvs=0)
    x = 0.0
    for _ in range(20):
        x += 5.0  # ~100 px/s at dt=0.05
        ctrl.step(x, 0.0, 1.0, 0.05)
    trim_ok = ctrl.trim[0] > 1.0
    ok &= trim_ok
    print(f"{'trim learns from drift':28s} trim_r={ctrl.trim[0]:+.2f}  {'PASS' if trim_ok else 'FAIL'}")

    # Growing lateral error should ramp roll_push and exceed the base roll limit.
    ctrl = WallHoverControl(trim=(0, 0, 0), ki=0.0, pitch_bias=0, roll_push_rate=80.0)
    x = 0.0
    roll = 0
    info = {"roll_push": 0.0}
    for _ in range(40):
        x -= 4.0  # |x| growing, vx negative
        (roll, _, _), info = ctrl.step(x, 0.0, 1.0, 0.05)
    push_ok = info["roll_push"] > 5.0 and roll <= -31
    ok &= push_ok
    print(
        f"{'roll push while losing':28s} push={info['roll_push']:.1f} roll={roll:+d}  "
        f"{'PASS' if push_ok else 'FAIL'}"
    )
    print("SELFTEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def parse_args(argv):
    def arg(name, default=None, cast=float):
        if name not in argv:
            return default
        return cast(argv[argv.index(name) + 1])

    return arg


def main():
    argv = sys.argv
    if "--selftest" in argv:
        selftest()

    arg = parse_args(argv)
    fly = "--fly" in argv
    dry = "--dry" in argv
    if fly == dry:
        # allow `wall_hover.py --dry` or `--fly N`; also bare seconds after --dry/--fly
        sys.exit(__doc__)

    if fly:
        secs = arg("--fly", 120.0)
    else:
        secs = arg("--dry", 20.0)
        # `python wall_hover.py --dry` with optional duration as next token if numeric
        idx = argv.index("--dry")
        if idx + 1 < len(argv) and not argv[idx + 1].startswith("-"):
            try:
                secs = float(argv[idx + 1])
            except ValueError:
                pass

    pitch_bias = arg("--pitch-trim", 0.0, float)
    settle = arg("--settle", 3.0, float)
    load_trim_flag = "--load-trim" in argv
    if "--calibrate" in argv:
        stabilize = False
    elif "--stabilize" in argv:
        stabilize = True
    else:
        stabilize = None  # default: classic HOLD
    matcher = argv[argv.index("--matcher") + 1] if "--matcher" in argv else DEFAULT_MATCHER
    if not os.path.isabs(matcher):
        matcher = os.path.join(HERE, matcher)
    if not os.path.exists(matcher):
        die(f"matcher not found: {matcher}")

    trim = default_flight_trim(load=load_trim_flag)
    ctrl = WallHoverControl(pitch_bias=pitch_bias, trim=trim)

    import msvcrt
    from ufo_fly import Drone, Video

    drone, video = Drone(), Video()
    flown = False
    t_flight = time.time()
    try:
        if not wait_frame(video):
            die("no video from the drone (is the PC on the drone WiFi?)")
        if fly:
            if not drone.last_reply or time.time() - drone.last_reply > 2:
                die("NOT READY: no reply from the drone -> no takeoff")
            mode = "takeoff calibration probe" if stabilize is False else "classic wall-hover HOLD"
            if input(
                f"REAL FLIGHT, {mode}, {secs:.0f} s. Area clear, drone on the floor? "
                "Press Enter to FLY (n + Enter cancels): "
            ).strip().lower() in ("n", "no"):
                die("cancelled")
            flown = True
            t_flight = time.time()
        reason, _ = run_loop(
            drone,
            video,
            secs,
            ctrl,
            matcher,
            msvcrt,
            settle=settle,
            fly=fly,
            persist_trim=load_trim_flag,
            stabilize=stabilize,
        )
        if reason == "stop" or "stop" in str(reason):
            flown = False
    finally:
        if flown and (
            getattr(drone, "land_hold", False)
            or getattr(drone, "motors_cut_t", 0.0) >= t_flight
        ):
            flown = False
        if flown:
            with drone.lock:
                drone.sticks.update(roll=128, pitch=128, yaw=128, thr=128)
            drone.land_and_stop()
        drone.stop.set()
        video.stop.set()


if __name__ == "__main__":
    main()
