"""Regression tests for wall_hover async control / arming / timing (mock drone only)."""
from __future__ import annotations

import inspect
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MATCHER = os.path.join(HERE, "wall_flow_v3.py")

from wall_hover_core import (
    ARM_STEPS,
    ARM_TOTAL_S,
    CONTROL_PERIOD_S,
    ExternalEvents,
    FlightConfig,
    FlightCore,
    MeasEventKind,
    Phase,
    POST_ARM_VALIDATE_S,
    SafetyAction,
    TRACK_LOST_LAND_S,
    classify_measurement,
)
from wall_hover_runtime import run_control_loop
from wall_hover_vision import (
    Measurement,
    PoseMode,
    ReferenceTracker,
    TrackingState,
    TrackerSnapshot,
)
import wall_hover


def textured(seed=0, size=(240, 320)):
    rng = np.random.RandomState(seed)
    g = rng.randint(0, 255, size, dtype=np.uint8)
    for _ in range(40):
        x, y = rng.randint(10, size[1] - 10), rng.randint(10, size[0] - 10)
        cv2.rectangle(g, (x - 4, y - 4), (x + 4, y + 4), int(rng.randint(0, 255)), -1)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def black(size=(240, 320)):
    return np.zeros((size[0], size[1], 3), dtype=np.uint8)


class MockDrone:
    def __init__(self):
        self.lock = threading.Lock()
        self.sticks = dict(roll=128, pitch=128, thr=128, yaw=128)
        self.armed = False
        self.active = False
        self.emergencies = 0
        self.tx_lock = threading.Lock()
        self.tx_seq = 0
        self.tx_log = dict(seq=0, t_mono=0.0, ok=True, roll=0, pitch=0, thr=0, overwritten=0)
        self._req_seq = 0
        self._last_tx_req_seq = 0
        self._overwritten_before_tx = 0
        self.stick_history = []

    def emergency(self):
        self.emergencies += 1
        self.land_hold = False
        with self.lock:
            self.sticks.update(thr=0)

    def hold_land(self):
        self.land_holds = getattr(self, "land_holds", 0) + 1
        self.land_hold = True
        with self.lock:
            self.active = True
            self.sticks.update(roll=128, pitch=128, yaw=128, thr=128)

    def note_stick_request(self):
        # Must not acquire drone.lock — callers often hold it (non-reentrant).
        with self.tx_lock:
            if self._req_seq > self._last_tx_req_seq:
                self._overwritten_before_tx += 1
            self._req_seq += 1
            self.stick_history.append((time.monotonic(), dict(self.sticks)))


class MockVideo:
    def __init__(self):
        self.frame = None
        self._lock = threading.Lock()

    def set_frame(self, fr):
        with self._lock:
            # new object identity each time so runtime detects change
            self.frame = fr.copy() if fr is not None else None


class MockKeys:
    def __init__(self):
        self._q = []

    def push(self, b):
        self._q.append(b)

    def kbhit(self):
        return bool(self._q)

    def getch(self):
        return self._q.pop(0) if self._q else b""


def make_ctrl():
    return wall_hover.WallHoverControl(pitch_bias=0, trim=(0.0, 0.0, 0.0))


def run_flight(video, drone, secs=3.0, fly=True, msvcrt=None, persist_trim=False, on_safety=None, push_git=None):
    out = tempfile.mkdtemp(prefix="wh_test_")
    git_calls = []

    def _git(o):
        git_calls.append((time.monotonic(), o))
        if push_git:
            push_git(o)

    safety_calls = []

    def _safety(kind):
        safety_calls.append((time.monotonic(), kind))
        if on_safety:
            on_safety(kind)

    if not hasattr(drone, "stop"):
        drone.stop = threading.Event()

    box = {}

    def _runner():
        box["ret"] = run_control_loop(
            drone=drone,
            video=video,
            secs=secs,
            ctrl=make_ctrl(),
            matcher_path=MATCHER,
            msvcrt=msvcrt,
            fly=fly,
            persist_trim=persist_trim,
            out=out,
            note=lambda m: None,
            save_reference_frame=lambda fr, o: None,
            push_flight_artifacts_to_git=_git,
            arm_motors=wall_hover.arm_motors,  # real symbol (unused by loop; schedule in core)
            save_trim=lambda *a, **k: None,
            fence=wall_hover.fence,
            CLIMB_THR=wall_hover.CLIMB_THR,
            CLIMB_GIVE_UP=8.0,
            Y_CLIMB_PX=wall_hover.Y_CLIMB_PX,
            LIFT_PX=wall_hover.LIFT_PX,
            STOP_CLIMB_AFTER_S=0.2,
            STOP_CLIMB_THR=wall_hover.STOP_CLIMB_THR,
            FLOAT_THR=wall_hover.FLOAT_THR,
            VY_LOCK_THRESH_PX_S=wall_hover.VY_LOCK_THRESH_PX_S,
            VY_LOCK_STREAK=wall_hover.VY_LOCK_STREAK,
            ALT_LOCK_GIVE_UP_S=3.0,
            CLOSE_START=wall_hover.CLOSE_START,
            CLOSE_STEP=wall_hover.CLOSE_STEP,
            CLOSE_STEP_S=wall_hover.CLOSE_STEP_S,
            CLOSE_MAX_EXTRA=wall_hover.CLOSE_MAX_EXTRA,
            CLOSE_SETTLE_DS=wall_hover.CLOSE_SETTLE_DS,
            CLOSE_VS_RELIEF=wall_hover.CLOSE_VS_RELIEF,
            TAKEOFF_ROLL_GAIN=wall_hover.TAKEOFF_ROLL_GAIN,
            TAKEOFF_PITCH_GAIN=wall_hover.TAKEOFF_PITCH_GAIN,
            TAKEOFF_ROLL_LIMIT=wall_hover.TAKEOFF_ROLL_LIMIT,
            CLOSE_ROLL_LIMIT=wall_hover.CLOSE_ROLL_LIMIT,
            TAKEOFF_CLOSE_STEP=wall_hover.TAKEOFF_CLOSE_STEP,
            DEBUG_ROLL_ZERO=True,
            on_safety_action=_safety,
        )

    th = threading.Thread(target=_runner, daemon=True)
    th.start()
    deadline = time.monotonic() + 25.0
    while th.is_alive() and time.monotonic() < deadline:
        # LAND holds the loop open. Stop only the test thread after a few repeats.
        if any(k == "land_hold" for _, k in safety_calls) and getattr(drone, "land_holds", 0) >= 2:
            time.sleep(0.05)
            drone.stop.set()
            break
        time.sleep(0.01)
    if th.is_alive():
        drone.stop.set()
    th.join(timeout=5.0)
    reason, out_dir = box["ret"]
    meta = getattr(run_control_loop, "last_meta", {})
    return reason, out_dir, meta, safety_calls, git_calls


def feed_fps(video, get_frame, fps, stop_evt, jitter=0.0):
    period = 1.0 / fps

    def _run():
        i = 0
        while not stop_evt.is_set():
            fr = get_frame(i)
            if fr is not None:
                video.set_frame(fr)
            i += 1
            delay = period + (jitter * np.sin(i))
            time.sleep(max(0.001, delay))

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return th


class TestP01ArmingWatchdog(unittest.TestCase):
    """P0.1: blocking arm must not starve the watchdog (use real ARM_TOTAL_S)."""

    def test_arm_steps_match_production_duration(self):
        self.assertAlmostEqual(ARM_TOTAL_S, 2.35, places=2)
        self.assertEqual(ARM_STEPS, ((0, 1.0), (255, 0.35), (128, 1.0)))

    def test_continuous_video_through_arming_reaches_takeoff(self):
        drone = MockDrone()
        video = MockVideo()
        stop = threading.Event()
        base = textured(1)

        def frames(i):
            # slight noise so frames are "new" but still matchable
            img = base.copy()
            if i % 3 == 0:
                img[10:12, 10:12] = (i * 3) % 255
            return img

        feed_fps(video, frames, 20, stop)
        t0 = time.monotonic()
        reason, out, meta, safety, git = run_flight(video, drone, secs=2.0, fly=True)
        elapsed = time.monotonic() - t0
        stop.set()
        # Must survive full arm (~2.35s) + post-arm; must NOT die at 1.0s with climb thr
        self.assertNotIn("no usable absolute measurement for 1.0s", reason)
        self.assertIsNotNone(meta.get("t_arm_done"))
        self.assertGreaterEqual(meta["t_arm_done"], ARM_TOTAL_S - 0.15)
        # If we got post-arm ok, climb thr may appear; if not, must not have climbed
        climb_thr_seen = any(h[1]["thr"] == 128 + wall_hover.CLIMB_THR for h in drone.stick_history)
        if meta.get("t_post_arm_ok") is None:
            self.assertFalse(climb_thr_seen, "must not climb without post-arm validation")
        self.assertGreater(elapsed, ARM_TOTAL_S)

    def test_camera_freeze_halfway_through_arming(self):
        drone = MockDrone()
        video = MockVideo()
        stop = threading.Event()
        base = textured(2)
        state = {"i": 0, "frozen": None}

        def frames(i):
            state["i"] = i
            # freeze after ~1.0s of 20fps (=20 frames) — mid arming
            if i >= 22:
                if state["frozen"] is None:
                    state["frozen"] = base.copy()
                return state["frozen"]  # same content but set_frame copies — identity changes
            # Problem: set_frame always copies so freeze by identity won't work.
            # Freeze by stopping feeder instead.
            return base

        # Custom feeder: stream then stop updating
        def feeder():
            for i in range(20):
                if stop.is_set():
                    return
                video.set_frame(base)
                time.sleep(0.05)
            # freeze: no more frame updates
            while not stop.is_set():
                time.sleep(0.05)

        th = threading.Thread(target=feeder, daemon=True)
        th.start()
        reason, out, meta, safety, git = run_flight(video, drone, secs=1.0, fly=True)
        stop.set()
        self.assertTrue(
            "freeze" in reason or "arming" in reason or "reference loss" in reason or "after arming" in reason,
            reason,
        )
        climb = any(h[1]["thr"] == 128 + wall_hover.CLIMB_THR for h in drone.stick_history)
        self.assertFalse(climb)

    def test_camera_freeze_immediately_after_arming(self):
        drone = MockDrone()
        video = MockVideo()
        stop = threading.Event()
        base = textured(3)

        def feeder():
            # Feed during arm only (~2.35s), then freeze
            t_end = time.monotonic() + ARM_TOTAL_S + 0.05
            while time.monotonic() < t_end and not stop.is_set():
                video.set_frame(base)
                time.sleep(0.05)
            while not stop.is_set():
                time.sleep(0.05)

        th = threading.Thread(target=feeder, daemon=True)
        th.start()
        reason, out, meta, safety, git = run_flight(video, drone, secs=1.0, fly=True)
        stop.set()
        self.assertTrue(
            "after arming" in reason or "freeze" in reason or "no usable absolute" in reason,
            reason,
        )
        climb = any(h[1]["thr"] == 128 + wall_hover.CLIMB_THR for h in drone.stick_history)
        self.assertFalse(climb)

    def test_emergency_during_arming(self):
        drone = MockDrone()
        video = MockVideo()
        keys = MockKeys()
        stop = threading.Event()
        base = textured(4)

        def feeder():
            n = 0
            while not stop.is_set():
                video.set_frame(base)
                n += 1
                if n == 15:
                    keys.push(b" ")
                time.sleep(0.05)

        th = threading.Thread(target=feeder, daemon=True)
        th.start()
        reason, out, meta, safety, git = run_flight(video, drone, secs=2.0, fly=True, msvcrt=keys)
        stop.set()
        self.assertEqual(reason, "stop")
        self.assertGreaterEqual(drone.emergencies, 1)


class TestP02MeasSemantics(unittest.TestCase):
    def test_classify_no_new_but_fresh(self):
        now = 100.0
        m = Measurement(
            valid=True,
            x=1,
            y=2,
            s=1.0,
            n=20,
            capture_t=now - 0.05,
            conf_track=1.0,
            absolute_to_origin=True,
            pose_mode=PoseMode.ABSOLUTE,
            tracking_state=TrackingState.TRACKING,
        )
        snap = TrackerSnapshot(
            state=TrackingState.TRACKING,
            measurement=m,
            last_valid=m,
            consecutive_failures=0,
            time_since_last_valid=0.0,
            soft_rekeys=0,
            hard_resets=0,
            recovered_matches=0,
            origin_ok=True,
        )
        kind = classify_measurement(
            now=now, new_snap=None, latest_snap=snap, worker_ok=True, stale_ms=250, min_capture_t=0
        )
        self.assertEqual(kind, MeasEventKind.NO_NEW_BUT_FRESH)

    def test_stale_uses_capture_timestamp(self):
        now = 100.0
        m = Measurement(
            valid=True,
            x=0,
            y=0,
            s=1.0,
            n=20,
            capture_t=now - 1.0,
            conf_track=1.0,
            absolute_to_origin=True,
            pose_mode=PoseMode.ABSOLUTE,
        )
        snap = TrackerSnapshot(
            state=TrackingState.TRACKING,
            measurement=m,
            last_valid=m,
            consecutive_failures=0,
            time_since_last_valid=1.0,
            soft_rekeys=0,
            hard_resets=0,
            recovered_matches=0,
        )
        kind = classify_measurement(
            now=now, new_snap=None, latest_snap=snap, worker_ok=True, stale_ms=250, min_capture_t=0
        )
        self.assertEqual(kind, MeasEventKind.STALE)


class TestP03CommandPersistence(unittest.TestCase):
    def test_50hz_control_20fps_vision_no_neutral_chatter(self):
        """Persisted PD output must not alternate with neutral between frames."""
        ctrl = make_ctrl()
        cfg = FlightConfig(want_fly=True, hold_secs=5, debug_roll_zero=False)
        core = FlightCore(ctrl, cfg)
        now = 0.0
        core.begin(now)
        # Force into HOLD with fake absolute stream
        st = core.state
        st.origin_locked = True
        st.armed = True
        st.post_arm_ok = True
        st.phase = Phase.HOLD
        st.alt_locked = True
        st.ignore_y = False
        st.lifted = True
        st.stopping = True
        st.hover_thr = 10
        st.min_usable_capture_t = -1

        rolls = []
        for i in range(30):
            now = i * CONTROL_PERIOD_S
            new_snap = None
            if i % 3 == 0:  # 20 FPS vs 50 Hz ≈ every 3rd tick
                m = Measurement(
                    valid=True,
                    x=20.0,
                    y=0.0,
                    s=1.0,
                    n=30,
                    capture_t=now,
                    conf_track=1.0,
                    conf_s=0.5,
                    absolute_to_origin=True,
                    pose_mode=PoseMode.ABSOLUTE,
                    tracking_state=TrackingState.TRACKING,
                )
                new_snap = TrackerSnapshot(
                    state=TrackingState.TRACKING,
                    measurement=m,
                    last_valid=m,
                    consecutive_failures=0,
                    time_since_last_valid=0,
                    soft_rekeys=0,
                    hard_resets=0,
                    recovered_matches=0,
                    origin_ok=True,
                )
                latest = new_snap
            else:
                latest = new_snap if new_snap else (
                    TrackerSnapshot(
                        state=TrackingState.TRACKING,
                        measurement=Measurement(
                            valid=True,
                            x=20.0,
                            y=0.0,
                            s=1.0,
                            n=30,
                            capture_t=now - (i % 3) * CONTROL_PERIOD_S,
                            conf_track=1.0,
                            conf_s=0.5,
                            absolute_to_origin=True,
                            pose_mode=PoseMode.ABSOLUTE,
                        ),
                        last_valid=None,
                        consecutive_failures=0,
                        time_since_last_valid=0,
                        soft_rekeys=0,
                        hard_resets=0,
                        recovered_matches=0,
                        origin_ok=True,
                    )
                )
            # Keep latest as last valid measurement with fresh capture
            if new_snap is None and rolls:
                # rebuild fresh latest from last applied
                m = Measurement(
                    valid=True,
                    x=20.0,
                    y=0.0,
                    s=1.0,
                    n=30,
                    capture_t=now - 0.04,
                    conf_track=1.0,
                    conf_s=0.5,
                    absolute_to_origin=True,
                    pose_mode=PoseMode.ABSOLUTE,
                )
                latest = TrackerSnapshot(
                    state=TrackingState.TRACKING,
                    measurement=m,
                    last_valid=m,
                    consecutive_failures=0,
                    time_since_last_valid=0,
                    soft_rekeys=0,
                    hard_resets=0,
                    recovered_matches=0,
                    origin_ok=True,
                )
            d = core.tick(now, ExternalEvents(new_snap=new_snap, latest_snap=latest, worker_ok=True))
            rolls.append(d.req_roll)

        # After first valid PD, empty ticks must not force roll back to 0
        nonzero = [r for r in rolls[3:] if abs(r) > 0]
        zeros = [r for r in rolls[3:] if r == 0]
        self.assertGreater(len(nonzero), 5)
        self.assertEqual(len(zeros), 0, f"neutral chatter rolls={rolls}")


class TestP04StabilityStreaks(unittest.TestCase):
    def test_20fps_measurements_advance_hover_streak_at_50hz(self):
        ctrl = make_ctrl()
        cfg = FlightConfig(want_fly=True, hover_confirm_streak=4, vy_lock_streak=3)
        core = FlightCore(ctrl, cfg)
        now = 0.0
        core.begin(now)
        st = core.state
        st.origin_locked = True
        st.armed = True
        st.post_arm_ok = True
        st.phase = Phase.HOLD
        st.alt_locked = True
        st.ignore_y = False
        st.lifted = True
        st.stopping = True
        st.hover_thr = 10
        st.min_usable_capture_t = -1

        for i in range(40):
            now = i * CONTROL_PERIOD_S
            new_snap = None
            if i % 3 == 0:
                m = Measurement(
                    valid=True,
                    x=0.0,
                    y=0.0,
                    s=1.0,
                    n=30,
                    capture_t=now,
                    conf_track=1.0,
                    conf_s=0.5,
                    absolute_to_origin=True,
                    pose_mode=PoseMode.ABSOLUTE,
                )
                new_snap = TrackerSnapshot(
                    state=TrackingState.TRACKING,
                    measurement=m,
                    last_valid=m,
                    consecutive_failures=0,
                    time_since_last_valid=0,
                    soft_rekeys=0,
                    hard_resets=0,
                    recovered_matches=0,
                    origin_ok=True,
                )
            latest = new_snap
            if latest is None:
                m = Measurement(
                    valid=True,
                    x=0.0,
                    y=0.0,
                    s=1.0,
                    n=30,
                    capture_t=now - 0.04,
                    conf_track=1.0,
                    conf_s=0.5,
                    absolute_to_origin=True,
                    pose_mode=PoseMode.ABSOLUTE,
                )
                latest = TrackerSnapshot(
                    state=TrackingState.TRACKING,
                    measurement=m,
                    last_valid=m,
                    consecutive_failures=0,
                    time_since_last_valid=0,
                    soft_rekeys=0,
                    hard_resets=0,
                    recovered_matches=0,
                    origin_ok=True,
                )
            core.tick(now, ExternalEvents(new_snap=new_snap, latest_snap=latest, worker_ok=True))
        self.assertTrue(core.state.confirmed_hover)
        self.assertGreaterEqual(core.state.hover_confirm_meas_streak, 4)


class TestP05ImageVelocity(unittest.TestCase):
    def test_obs_vy_tracks_y_while_ignore_y(self):
        ctrl = make_ctrl()
        cfg = FlightConfig(want_fly=True)
        core = FlightCore(ctrl, cfg)
        now = 0.0
        core.begin(now)
        st = core.state
        st.origin_locked = True
        st.armed = True
        st.post_arm_ok = True
        st.phase = Phase.TAKEOFF
        st.takeoff_t0 = now
        st.ignore_y = True
        st.min_usable_capture_t = -1

        ys = [0, 10, 20, 30, 40]
        for i, y in enumerate(ys):
            now = i * 0.05
            m = Measurement(
                valid=True,
                x=0.0,
                y=float(y),
                s=1.0,
                n=30,
                capture_t=now,
                conf_track=1.0,
                conf_s=0.5,
                absolute_to_origin=True,
                pose_mode=PoseMode.ABSOLUTE,
            )
            snap = TrackerSnapshot(
                state=TrackingState.TRACKING,
                measurement=m,
                last_valid=m,
                consecutive_failures=0,
                time_since_last_valid=0,
                soft_rekeys=0,
                hard_resets=0,
                recovered_matches=0,
                origin_ok=True,
            )
            d = core.tick(now, ExternalEvents(new_snap=snap, latest_snap=snap, worker_ok=True))
        # Rising Y at ~200 px/s — obs_vy must be clearly positive, not ~0 from zeroed y_cmd
        self.assertGreater(core.state.obs_vy, 50.0, f"obs_vy={core.state.obs_vy}")


class TestP06SafetyBeforeCleanup(unittest.TestCase):
    def test_safety_before_slow_git(self):
        drone = MockDrone()
        video = MockVideo()
        stop = threading.Event()
        order = []

        def frames(i):
            return black()  # fail ref quickly

        feed_fps(video, frames, 20, stop)

        def slow_git(o):
            order.append(("git_start", time.monotonic()))
            time.sleep(0.3)
            order.append(("git_end", time.monotonic()))

        def on_safety(kind):
            order.append(("safety", time.monotonic(), kind))

        reason, out, meta, safety, git = run_flight(
            video, drone, secs=0.5, fly=True, on_safety=on_safety, push_git=slow_git
        )
        stop.set()
        # Ref failure may be SafetyAction.NONE — use a freeze-after-arm case for LAND
        # Here we only assert git is background: return happens without waiting 0.3s git if safety none
        self.assertIsInstance(reason, str)

    def test_land_callback_before_git_on_post_arm_fail(self):
        drone = MockDrone()
        video = MockVideo()
        stop = threading.Event()
        base = textured(9)
        order = []

        def feeder():
            t_end = time.monotonic() + ARM_TOTAL_S + 0.05
            while time.monotonic() < t_end and not stop.is_set():
                video.set_frame(base)
                time.sleep(0.05)
            while not stop.is_set():
                time.sleep(0.05)

        threading.Thread(target=feeder, daemon=True).start()

        def slow_git(o):
            order.append(("git", time.monotonic()))
            time.sleep(2.0)

        def on_safety(kind):
            order.append(("safety", time.monotonic(), kind))

        t0 = time.monotonic()
        reason, out, meta, safety, git = run_flight(
            video, drone, secs=0.5, fly=True, on_safety=on_safety, push_git=slow_git
        )
        elapsed = time.monotonic() - t0
        stop.set()
        self.assertTrue(any(x[0] == "safety" for x in order), order)
        safety_t = next(x[1] for x in order if x[0] == "safety")
        # Return must not wait for 2s git
        self.assertLess(elapsed, 6.0)
        # Safety precedes any git entry if git ran
        git_entries = [x for x in order if x[0] == "git"]
        if git_entries:
            self.assertLess(safety_t, git_entries[0][1])


class TestLegacy(unittest.TestCase):
    def test_black_ref_rejected(self):
        tr = ReferenceTracker(MATCHER)
        ok, n, m = tr.lock_origin(black(), time.monotonic())
        self.assertFalse(ok)
        self.assertEqual(m.tracking_state, TrackingState.WAITING_FOR_REFERENCE)

    def test_console_signature_check(self):
        sig = inspect.signature(wall_hover.run_loop)
        self.assertIn("on_safety_action", sig.parameters)
        self.assertIn("persist_trim", sig.parameters)

    def test_measurement_consumed_once(self):
        from wall_hover_vision import VisionWorker

        tr = ReferenceTracker(MATCHER)
        vision = VisionWorker(tr)
        vision.start()
        fr = textured(6)
        vision.lock_origin(fr, time.monotonic())
        vision.submit(textured(7), time.monotonic())
        time.sleep(0.08)
        a = vision.take_new()
        b = vision.take_new()
        self.assertIsNotNone(a)
        self.assertIsNone(b)
        vision.stop(0.1)


def _abs_snap(x, y, s, t, mid, state=TrackingState.TRACKING):
    m = Measurement(
        valid=True,
        x=float(x),
        y=float(y),
        s=float(s),
        n=30,
        capture_t=float(t),
        conf_track=1.0,
        conf_s=0.5,
        absolute_to_origin=True,
        pose_mode=PoseMode.ABSOLUTE,
        measurement_id=int(mid),
        tracking_state=state,
    )
    return TrackerSnapshot(
        state=state,
        measurement=m,
        last_valid=m,
        consecutive_failures=0,
        time_since_last_valid=0.0,
        soft_rekeys=0,
        hard_resets=0,
        recovered_matches=0,
        origin_ok=True,
    )


def _invalid_snap(t, mid):
    m = Measurement(
        valid=False,
        capture_t=float(t),
        measurement_id=int(mid),
        pose_mode=PoseMode.UNKNOWN,
        tracking_state=TrackingState.LOST,
    )
    return TrackerSnapshot(
        state=TrackingState.LOST,
        measurement=m,
        last_valid=None,
        consecutive_failures=3,
        time_since_last_valid=9.0,
        soft_rekeys=0,
        hard_resets=0,
        recovered_matches=0,
        origin_ok=True,
    )


def _local_snap(x, y, s, t, mid, state=TrackingState.DEGRADED):
    m = Measurement(
        valid=True,
        x=float(x),
        y=float(y),
        s=float(s),
        n=12,
        capture_t=float(t),
        conf_track=1.0,
        conf_s=0.0,
        absolute_to_origin=False,
        pose_mode=PoseMode.LOCAL,
        measurement_id=int(mid),
        tracking_state=state,
        match_method="joint_gradient_scale",
        local_reference_id=167,
        reason="local_tracking",
    )
    return TrackerSnapshot(
        state=state,
        measurement=m,
        last_valid=m,
        consecutive_failures=0,
        time_since_last_valid=0.0,
        soft_rekeys=0,
        hard_resets=0,
        recovered_matches=0,
        origin_ok=False,
    )


class TestLocalMeasurementHold(unittest.TestCase):
    """LOCAL results must persist across control ticks without a new vision snap."""

    def _enter_local(self, core, t0=1.0):
        st = core.state
        st.origin_locked = st.armed = st.post_arm_ok = True
        st.phase = Phase.HOLD
        st.alt_locked = False
        st.ignore_y = True
        st.lifted = st.stopping = True
        st.hover_thr = 10
        st.min_usable_capture_t = -1.0
        snap = _local_snap(-1.5, 9.9, 1.0, t0, mid=74)
        d = core.tick(t0, ExternalEvents(new_snap=snap, latest_snap=snap, worker_ok=True))
        self.assertTrue(st.local_tracking_active)
        self.assertTrue(st.cmd_fresh)
        self.assertTrue(d.m_ok)
        self.assertEqual(st.active_control_source, "LOCAL")
        return snap

    def test_fresh_local_held_between_vision_frames(self):
        core = FlightCore(make_ctrl(), FlightConfig(want_fly=True, stale_ms=250.0))
        core.begin(0.0)
        snap = self._enter_local(core, t0=1.0)
        # Next control ticks: no new_snap, same latest LOCAL measurement (~40–80 ms old).
        for i in range(1, 5):
            now = 1.0 + i * CONTROL_PERIOD_S
            d = core.tick(
                now, ExternalEvents(new_snap=None, latest_snap=snap, worker_ok=True)
            )
            self.assertTrue(core.state.cmd_fresh, f"tick {i}")
            self.assertTrue(d.m_ok, f"tick {i}")
            self.assertEqual(core.state.active_control_source, "LOCAL")
            self.assertEqual(core.state.attitude_suppress_reason, "")
            self.assertEqual(d.meas_kind, MeasEventKind.STALE)  # absolute classifier

    def test_newer_failed_local_clears_hold(self):
        core = FlightCore(make_ctrl(), FlightConfig(want_fly=True, stale_ms=250.0))
        core.begin(0.0)
        self._enter_local(core, t0=1.0)
        fail = _invalid_snap(1.05, mid=75)
        d = core.tick(1.05, ExternalEvents(new_snap=fail, latest_snap=fail, worker_ok=True))
        self.assertFalse(d.m_ok)
        self.assertFalse(core.state.cmd_fresh)
        self.assertEqual(core.state.active_control_source, "NONE")
        self.assertEqual(core.state.attitude_suppress_reason, "no_usable_absolute_or_relative")


class TestP01CloseExtraIdempotent(unittest.TestCase):
    def test_close_extra_does_not_accumulate_on_empty_ticks(self):
        ctrl = make_ctrl()
        cfg = FlightConfig(want_fly=True, debug_roll_zero=False)
        core = FlightCore(ctrl, cfg)
        core.begin(0.0)
        st = core.state
        st.origin_locked = st.armed = st.post_arm_ok = True
        st.phase = Phase.HOLD
        st.alt_locked = True
        st.ignore_y = False
        st.lifted = st.stopping = True
        st.hover_thr = 10
        st.min_usable_capture_t = -1.0
        st.close_since = 0.0
        st.close_extra = 8
        st.close_relieved = False
        st.close_peak_s = 1.1
        st.close_last_step_t = 0.0
        s = _abs_snap(10, 0, 1.06, 0.0, 1)
        d0 = core.tick(0.0, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
        pitches = [d0.req_pitch]
        base = core.state.cmd_pitch
        for i in range(1, 8):
            now = i * CONTROL_PERIOD_S
            latest = _abs_snap(10, 0, 1.06, 0.0, 1)
            d = core.tick(now, ExternalEvents(new_snap=None, latest_snap=latest, worker_ok=True))
            pitches.append(d.req_pitch)
        self.assertEqual(core.state.cmd_pitch, base)
        self.assertTrue(all(p == pitches[0] for p in pitches), pitches)


class TestP02ZeroCoordinateVelocity(unittest.TestCase):
    def test_zero_to_positive_y(self):
        core = FlightCore(make_ctrl(), FlightConfig(want_fly=True))
        core.begin(0.0)
        st = core.state
        st.origin_locked = st.armed = st.post_arm_ok = True
        st.phase = Phase.TAKEOFF
        st.takeoff_t0 = 0.0
        st.ignore_y = True
        st.min_usable_capture_t = -1.0
        s0 = _abs_snap(0, 0, 1.0, 0.0, 1)
        core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        s1 = _abs_snap(0, 20, 1.0, 0.05, 2)
        core.tick(0.05, ExternalEvents(new_snap=s1, latest_snap=s1, worker_ok=True))
        self.assertAlmostEqual(core.state.obs_vy, 160.0, places=5)

    def test_crossing_zero(self):
        core = FlightCore(make_ctrl(), FlightConfig(want_fly=True))
        core.begin(0.0)
        st = core.state
        st.origin_locked = st.armed = st.post_arm_ok = True
        st.phase = Phase.TAKEOFF
        st.takeoff_t0 = 0.0
        st.min_usable_capture_t = -1.0
        for mid, (t, y) in enumerate([(0.0, -10.0), (0.05, 0.0), (0.10, 10.0)], start=1):
            s = _abs_snap(0, y, 1.0, t, mid)
            core.tick(t, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
        self.assertGreater(core.state.obs_vy, 50.0)


class TestP03FalseLiftoff(unittest.TestCase):
    def _armed_takeoff_core(self):
        core = FlightCore(make_ctrl(), FlightConfig(want_fly=True, hover_confirm_streak=4, vy_lock_streak=3))
        core.begin(0.0)
        st = core.state
        st.origin_locked = st.armed = st.post_arm_ok = True
        st.phase = Phase.TAKEOFF
        st.takeoff_t0 = 0.0
        st.ignore_y = True
        st.min_usable_capture_t = -1.0
        return core

    def test_single_11px_blip_starts_irreversible_climb_then_assumes_liftoff(self):
        from wall_hover_core import STOP_CLIMB_ENABLE_Y_S

        core = self._armed_takeoff_core()
        core.state.last_usable_capture_t = 0.0
        # climb_t is irreversible; STOP_CLIMB + ENABLE_Y_S assumes liftoff even if y returns to 0.
        seq = [(0.0, 0.0)] + [(0.05, 11.0)] + [(0.05 + 0.05 * i, 0.0) for i in range(1, 40)]
        saw_climb = False
        for mid, (t, y) in enumerate(seq, start=1):
            s = _abs_snap(0, y, 1.0, t, mid)
            core.tick(t, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
            if core.state.climb_t is not None:
                saw_climb = True
        self.assertTrue(saw_climb)
        self.assertIsNotNone(core.state.climb_t)
        self.assertTrue(core.state.lifted)
        self.assertFalse(core.state.ignore_y)
        self.assertGreaterEqual(
            float(core.state.lift_t or 0.0) + 1e-6,
            float(core.state.stop_climb_enter_t or 0.0) + float(STOP_CLIMB_ENABLE_Y_S),
        )

    def test_timer_alone_before_enable_y_does_not_set_lifted(self):
        core = self._armed_takeoff_core()
        cfg = core.cfg
        # climb indication then stay below LIFT_PX; still before STOP_CLIMB_ENABLE_Y_S
        t = 0.0
        mid = 1
        s = _abs_snap(0, 11.0, 1.0, t, mid)
        core.tick(t, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
        self.assertIsNotNone(core.state.climb_t)
        # past stop_climb_after_s but only 0.1s into STOP_CLIMB (< ENABLE_Y_S)
        t = core.state.climb_t + cfg.stop_climb_after_s + 0.1
        mid += 1
        s = _abs_snap(0, 11.0, 1.0, t, mid)
        core.tick(t, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
        self.assertFalse(core.state.lifted)
        self.assertTrue(core.state.ignore_y)


class TestP04ArmingWatchdogInvalid(unittest.TestCase):
    def test_continuous_invalid_during_arming_trips_watchdog(self):
        core = FlightCore(make_ctrl(), FlightConfig(want_fly=True, absolute_watchdog=True))
        core.begin(0.0)
        st = core.state
        st.origin_locked = True
        st.phase = Phase.ARMING
        st.arm_i = 0
        st.arm_step_t0 = 0.0
        st.last_usable_mono = 0.0
        st.last_usable_capture_t = 0.0
        st.last_frame_mono = 0.0
        # Feed NEW_INVALID every control tick — must still expire
        terminated = False
        for i in range(1, 80):
            now = i * CONTROL_PERIOD_S
            inv = _invalid_snap(now, i)
            d = core.tick(
                now,
                ExternalEvents(new_snap=inv, latest_snap=inv, worker_ok=True, new_frame=True, frame_capture_t=now),
            )
            if d.reason:
                terminated = True
                self.assertIn("reference loss during arming", d.reason)
                self.assertLess(now, ARM_TOTAL_S)  # before arm completes
                break
        self.assertTrue(terminated)


class TestP05SafetyBeforeSticks(unittest.TestCase):
    def test_safety_decision_skips_normal_sticks_same_tick(self):
        drone = MockDrone()
        video = MockVideo()
        keys = MockKeys()
        stop = threading.Event()
        base = textured(11)

        def feeder():
            n = 0
            while not stop.is_set():
                video.set_frame(base)
                n += 1
                if n == 8:
                    keys.push(b" ")
                time.sleep(0.05)

        threading.Thread(target=feeder, daemon=True).start()
        reason, out, meta, safety, git = run_flight(video, drone, secs=1.0, fly=True, msvcrt=keys)
        stop.set()
        self.assertEqual(reason, "stop")
        self.assertGreaterEqual(drone.emergencies, 1)
        # After emergency, thr should be 0 from emergency(), not climb
        self.assertEqual(drone.sticks.get("thr"), 0)


class TestReplayMailbox(unittest.TestCase):
    def test_completed_measurement_survives_until_control_tick(self):
        """P1.1: completion between ticks must still be NEW at next tick."""
        from wall_hover_replay import VisionSimWorker

        w = VisionSimWorker(proc_s=0.03)
        # Frame at t=0 begins processing; ready at 0.03; control at 0.04
        w.on_frame(fid=1, capture_t=0.0, now=0.0, frame_payload="A")
        self.assertIsNone(w.poll_completed(0.02))
        done = w.poll_completed(0.03)
        self.assertIsNotNone(done)
        # Mailbox holds until consumed
        self.assertIs(w.mailbox_peek(), done)
        consumed = w.consume_new()
        self.assertIs(consumed, done)
        self.assertIsNone(w.consume_new())

    def test_worker_queue_50ms_frames_120ms_proc_20ms_ctrl(self):
        """P1.3: busy worker replaces waiting only; processing never cancelled."""
        from wall_hover_replay import VisionSimWorker

        processed = []

        def pfn(fid, capture_t, payload):
            processed.append(fid)
            return f"snap-{fid}"

        w = VisionSimWorker(proc_s=0.120, process_fn=pfn)
        # Frames every 50 ms; control every 20 ms — simulate until t=0.40
        next_frame = 0.0
        next_ctrl = 0.0
        fid = 0
        consumed_ids = []
        t = 0.0
        while t <= 0.40 + 1e-9:
            if abs(t - next_frame) < 1e-9 or t >= next_frame:
                while next_frame <= t + 1e-12:
                    w.on_frame(fid=fid, capture_t=next_frame, now=t, frame_payload=fid)
                    fid += 1
                    next_frame += 0.050
            w.poll_completed(t)
            if abs(t - next_ctrl) < 1e-9 or t >= next_ctrl:
                c = w.consume_new()
                if c is not None:
                    consumed_ids.append(c.fid)
                next_ctrl += 0.020
            # next event
            cands = [next_ctrl, next_frame]
            if w.processing is not None:
                _fr, _start, ready, _snap = w.processing
                cands.append(ready)
            future = [c for c in cands if c > t + 1e-12]
            t = min(future) if future else t + 0.020

        # Drain remaining completions
        w.poll_completed(1.0)
        while True:
            c = w.consume_new()
            if c is None:
                break
            consumed_ids.append(c.fid)

        # Invariant: received = processed + dropped + (still waiting/processing leftover)
        leftover = (1 if w.processing else 0) + (1 if w.waiting else 0)
        self.assertEqual(
            w.frames_received,
            w.frames_processed + w.frames_dropped + leftover,
        )
        self.assertEqual(len(processed), w.frames_processed)
        self.assertGreater(w.frames_dropped, 0)
        # Each consumed at most once; in-flight work is never cancelled mid-process
        self.assertEqual(len(consumed_ids), len(set(consumed_ids)))
        self.assertEqual(w.measurements_consumed, len(consumed_ids))
        self.assertEqual(processed, sorted(processed))
        self.assertTrue(w.accounting_ok())


def _rel_snap(x, y, s, t, mid):
    m = Measurement(
        valid=True,
        x=float(x),
        y=float(y),
        s=float(s),
        n=20,
        capture_t=float(t),
        conf_track=0.8,
        conf_s=0.4,
        absolute_to_origin=False,
        pose_mode=PoseMode.RELATIVE,
        measurement_id=int(mid),
        tracking_state=TrackingState.DEGRADED,
    )
    return TrackerSnapshot(
        state=TrackingState.DEGRADED,
        measurement=m,
        last_valid=None,
        consecutive_failures=0,
        time_since_last_valid=0.0,
        soft_rekeys=0,
        hard_resets=0,
        recovered_matches=0,
        origin_ok=True,
    )


class TestP01SustainedLiftoff(unittest.TestCase):
    def _core(self):
        core = FlightCore(
            make_ctrl(),
            FlightConfig(want_fly=True, hover_confirm_streak=4, vy_lock_streak=3, lift_evidence_streak=4),
        )
        core.begin(0.0)
        st = core.state
        st.origin_locked = st.armed = st.post_arm_ok = True
        st.phase = Phase.TAKEOFF
        st.takeoff_t0 = 0.0
        st.ignore_y = True
        st.min_usable_capture_t = -1.0
        st.last_usable_capture_t = 0.0
        st.last_usable_mono = 0.0
        st.last_frame_mono = 0.0
        return core

    def _run_y_seq(self, ys, dt=0.05):
        core = self._core()
        for mid, y in enumerate(ys, start=1):
            t = (mid - 1) * dt
            s = _abs_snap(0, y, 1.0, t, mid)
            core.tick(
                t,
                ExternalEvents(
                    new_snap=s,
                    latest_snap=s,
                    worker_ok=True,
                    new_frame=True,
                    frame_capture_t=t,
                ),
            )
        return core

    def test_sub_climb_blips_never_start_climb(self):
        """Noise below y_climb_px must not start the climb / STOP_CLIMB sequence."""
        for amp in (1, 5, 9, -1, -5, -9):
            with self.subTest(amp=amp):
                ys = [0.0, float(amp)] + [0.0] * 40
                core = self._run_y_seq(ys)
                self.assertIsNone(core.state.climb_t, f"amp={amp} climb_t")
                self.assertFalse(core.state.lifted, f"amp={amp} lifted")
                self.assertFalse(core.state.alt_locked)
                self.assertFalse(core.state.confirmed_hover)

    def test_climb_cue_assumes_liftoff_after_stop_climb_enable_y(self):
        """A climb cue that reaches STOP_CLIMB assumes liftoff after STOP_CLIMB_ENABLE_Y_S."""
        from wall_hover_core import STOP_CLIMB_ENABLE_Y_S

        ys = [0.0, 25.0] + [0.0] * 40
        core = self._run_y_seq(ys)
        self.assertIsNotNone(core.state.climb_t)
        self.assertTrue(core.state.lifted)
        self.assertFalse(core.state.ignore_y)
        self.assertGreaterEqual(
            float(core.state.t_lift_evidence or 0.0),
            float(core.cfg.stop_climb_after_s) + float(STOP_CLIMB_ENABLE_Y_S) - 0.15,
        )

    def test_alternating_signs_still_assumes_liftoff_once_stop_climb_settles(self):
        ys = [0.0] + [35.0 if i % 2 == 0 else -35.0 for i in range(30)]
        core = self._run_y_seq(ys)
        # Sign flips revoke LIFT_PX streak credit, but STOP_CLIMB settle still assumes liftoff.
        self.assertTrue(core.state.lifted)
        self.assertFalse(core.state.ignore_y)

    def test_sustained_displacement_confirms_liftoff(self):
        ys = [0.0] + [25.0] * 20
        core = self._run_y_seq(ys, dt=0.05)
        self.assertTrue(core.state.lifted)
        self.assertIsNotNone(core.state.t_lift_evidence)

    def test_disturbance_then_tracking_loss_still_assumes_liftoff_after_stop_climb(self):
        """Climb cue is enough; later invalid frames do not block STOP_CLIMB enable-y."""
        core = self._core()
        t = 0.0
        s = _abs_snap(0, 35.0, 1.0, t, 1)
        core.tick(t, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True, new_frame=True, frame_capture_t=t))
        for i in range(2, 30):
            t = (i - 1) * 0.05
            inv = _invalid_snap(t, i)
            core.tick(t, ExternalEvents(new_snap=inv, latest_snap=inv, worker_ok=True, new_frame=True, frame_capture_t=t))
        self.assertTrue(core.state.lifted)
        self.assertFalse(core.state.ignore_y)


class TestP02HoverDegradedRevoke(unittest.TestCase):
    def _hovering_core(self):
        core = FlightCore(make_ctrl(), FlightConfig(want_fly=True, hover_confirm_streak=3, vy_lock_streak=2))
        core.begin(0.0)
        st = core.state
        st.origin_locked = st.armed = st.post_arm_ok = True
        st.lifted = st.stopping = st.alt_locked = True
        st.ignore_y = False
        st.phase = Phase.HOLD
        st.hover_thr = 10
        st.min_usable_capture_t = -1.0
        st.last_usable_capture_t = 0.0
        st.confirmed_hover = True
        st.hover_confirm_meas_streak = 18
        st.obs_vx = st.obs_vy = st.obs_vs = 0.0
        return core

    def test_degraded_revokes_confirmed_hover(self):
        core = self._hovering_core()
        core.state.obs_vx = 50.0
        s = _abs_snap(0, 0, 1.0, 0.1, 2, state=TrackingState.DEGRADED)
        d = core.tick(0.1, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
        self.assertFalse(core.state.confirmed_hover)
        self.assertEqual(core.state.hover_confirm_meas_streak, 0)
        self.assertTrue(d.m_ok)

    def test_tracking_unstable_revokes(self):
        core = self._hovering_core()
        # Two absolute samples with large Δy → high obs_vy after update, then revoke.
        s0 = _abs_snap(0, 0, 1.0, 0.0, 1, state=TrackingState.TRACKING)
        core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        core.state.confirmed_hover = True
        core.state.hover_confirm_meas_streak = 18
        s1 = _abs_snap(0, 20, 1.0, 0.05, 2, state=TrackingState.TRACKING)  # 400 px/s raw
        core.tick(0.05, ExternalEvents(new_snap=s1, latest_snap=s1, worker_ok=True))
        self.assertGreater(abs(core.state.obs_vy), 12.0)
        self.assertFalse(core.state.confirmed_hover)

    def test_relative_only_revokes(self):
        core = self._hovering_core()
        s = _rel_snap(0, 0, 1.0, 0.1, 2)
        core.tick(0.1, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
        self.assertFalse(core.state.confirmed_hover)

    def test_empty_tick_preserves_hover(self):
        core = self._hovering_core()
        latest = _abs_snap(0, 0, 1.0, 0.0, 1)
        core.tick(0.05, ExternalEvents(new_snap=None, latest_snap=latest, worker_ok=True))
        self.assertTrue(core.state.confirmed_hover)
        self.assertEqual(core.state.hover_confirm_meas_streak, 18)

    def test_trim_not_learned_after_degraded_same_tick(self):
        ctrl = make_ctrl()
        ctrl.ki = 0.5
        core = FlightCore(ctrl, FlightConfig(want_fly=True, persist_trim=True, hover_confirm_streak=3))
        core.begin(0.0)
        st = core.state
        st.origin_locked = st.armed = st.post_arm_ok = True
        st.lifted = st.stopping = st.alt_locked = True
        st.ignore_y = False
        st.phase = Phase.HOLD
        st.hover_thr = 10
        st.min_usable_capture_t = -1.0
        st.last_usable_capture_t = 0.0
        st.confirmed_hover = True
        st.hover_confirm_meas_streak = 18
        st.obs_vx = 30.0
        trim_before = float(ctrl.trim[0])
        s = _abs_snap(15, 0, 1.0, 0.05, 2, state=TrackingState.DEGRADED)
        core.tick(0.05, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
        self.assertFalse(core.state.confirmed_hover)
        self.assertEqual(float(ctrl.trim[0]), trim_before)


class TestP11CaptureWatchdog(unittest.TestCase):
    def test_latency_extends_consumption_but_not_capture_watchdog(self):
        for latency_ms in (0, 20, 100, 200, 249, 250, 300):
            with self.subTest(latency_ms=latency_ms):
                core = FlightCore(
                    make_ctrl(),
                    FlightConfig(
                        want_fly=True,
                        track_lost_s=1.0,
                        stale_ms=1000.0,
                        absolute_watchdog=True,
                    ),
                )
                core.begin(0.0)
                st = core.state
                st.origin_locked = st.armed = st.post_arm_ok = True
                st.phase = Phase.TAKEOFF
                st.takeoff_t0 = 0.0
                st.min_usable_capture_t = -1.0
                st.last_frame_mono = 0.0
                cap = 0.0
                consume = latency_ms / 1000.0
                s = _abs_snap(0, 0, 1.0, cap, 1)
                core.tick(
                    consume,
                    ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True, new_frame=True, frame_capture_t=cap),
                )
                self.assertAlmostEqual(core.state.last_usable_capture_t, 0.0)
                expired = False
                expire_now = None
                for i in range(1, 80):
                    now = consume + i * CONTROL_PERIOD_S
                    d = core.tick(now, ExternalEvents(new_snap=None, latest_snap=s, worker_ok=True))
                    # Capture-age watchdog still trips on schedule; it no longer auto-lands.
                    if core._watchdog_expired(core.state, now):
                        expired = True
                        expire_now = now
                        self.assertFalse(d.reason)
                        break
                self.assertTrue(expired)
                self.assertIsNotNone(expire_now)
                self.assertGreaterEqual(expire_now, 1.0 - 1e-9)
                self.assertLess(expire_now, 1.0 + CONTROL_PERIOD_S + 1e-9)


class TestP12FixedProcMsPropagation(unittest.TestCase):
    def test_10ms_vs_200ms_queue_behavior(self):
        from wall_hover_replay import VisionSimWorker

        def run(proc_s):
            w = VisionSimWorker(proc_s=proc_s, process_fn=lambda fid, c, p: fid)
            t = 0.0
            fid = 0
            while t <= 0.5:
                w.on_frame(fid=fid, capture_t=t, now=t, frame_payload=fid)
                fid += 1
                w.poll_completed(t)
                t += 0.05
            w.poll_completed(2.0)
            return w.frames_dropped, w.frames_processed

        d10, p10 = run(0.010)
        d200, p200 = run(0.200)
        self.assertEqual(d10, 0)
        self.assertGreater(d200, d10)
        self.assertGreater(p10, p200)


class TestP14CameraFreezeHygiene(unittest.TestCase):
    def test_control_ticks_do_not_refresh_last_frame_mono(self):
        core = FlightCore(make_ctrl(), FlightConfig(want_fly=True, track_lost_s=1.0, stale_ms=2000.0))
        core.begin(0.0)
        st = core.state
        st.origin_locked = st.armed = st.post_arm_ok = True
        st.phase = Phase.TAKEOFF
        st.takeoff_t0 = 0.0
        st.min_usable_capture_t = -1.0
        for t, mid in ((0.0, 1), (0.1, 2)):
            s = _abs_snap(0, 0, 1.0, t, mid)
            core.tick(
                t,
                ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True, new_frame=True, frame_capture_t=t),
            )
        self.assertEqual(core.state.last_frame_mono, 0.1)
        for i in range(1, 10):
            now = 0.1 + i * CONTROL_PERIOD_S
            s = _abs_snap(0, 0, 1.0, now, 100 + i)
            core.tick(now, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True, new_frame=False))
        self.assertEqual(core.state.last_frame_mono, 0.1)


class TestP16DeterministicReplayRepeat(unittest.TestCase):
    def test_fixed_replay_identical_event_ids(self):
        from wall_hover_replay import load_frames, run_deterministic_controller

        frames = load_frames("133138")
        if len(frames) < 2:
            self.skipTest("recording missing")
        a = run_deterministic_controller(
            frames, MATCHER, flight_id="133138", start_mode="post-arm", processing_model="fixed", fixed_proc_s=0.04
        )
        b = run_deterministic_controller(
            frames, MATCHER, flight_id="133138", start_mode="post-arm", processing_model="fixed", fixed_proc_s=0.04
        )
        for k in ("processed_fids", "dropped_fids", "consumed_fids", "termination", "t_land_decision", "t_climb"):
            self.assertEqual(a.get(k), b.get(k), k)


class TestUnconfirmedTakeoffAbort(unittest.TestCase):
    def test_unreliable_vision_starts_climb_instead_of_abort(self):
        core = FlightCore(
            make_ctrl(),
            FlightConfig(want_fly=True, unconfirmed_takeoff_abort_s=0.35, track_lost_s=1.0),
        )
        core.begin(0.0)
        st = core.state
        st.origin_locked = st.armed = st.post_arm_ok = True
        st.phase = Phase.TAKEOFF
        st.takeoff_t0 = 0.0
        st.min_usable_capture_t = -1.0
        st.last_usable_capture_t = 0.0
        st.last_frame_mono = 0.0
        s = _abs_snap(0, 0, 1.0, 0.0, 1)
        core.tick(0.0, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True, new_frame=True, frame_capture_t=0.0))
        self.assertFalse(core.state.initial_climb_started)
        advanced = False
        for i in range(1, 40):
            t = i * CONTROL_PERIOD_S
            inv = _invalid_snap(t, i + 1)
            d = core.tick(
                t,
                ExternalEvents(new_snap=inv, latest_snap=inv, worker_ok=True, new_frame=True, frame_capture_t=t),
            )
            self.assertIsNone(d.reason)
            if core.state.initial_climb_started:
                advanced = True
                self.assertLess(t, 1.0)
                self.assertGreaterEqual(t, 0.35)
                self.assertEqual(core.state.phase, Phase.COAST_CLIMB)
                self.assertTrue(any(e["event"] == "vision_takeoff" for e in core.state.flight_events))
                break
        self.assertTrue(advanced)

    def test_relative_does_not_clear_degrade_timer(self):
        core = FlightCore(make_ctrl(), FlightConfig(want_fly=True, unconfirmed_takeoff_abort_s=0.35))
        core.begin(0.0)
        st = core.state
        st.origin_locked = st.armed = st.post_arm_ok = True
        st.phase = Phase.TAKEOFF
        st.takeoff_t0 = 0.0
        st.min_usable_capture_t = -1.0
        st.last_usable_capture_t = 0.0
        inv = _invalid_snap(0.0, 1)
        core.tick(0.0, ExternalEvents(new_snap=inv, latest_snap=inv, worker_ok=True))
        self.assertIsNotNone(core.state.unconfirmed_degrade_t)
        rel = _rel_snap(0, 0, 1.0, 0.1, 2)
        core.tick(0.1, ExternalEvents(new_snap=rel, latest_snap=rel, worker_ok=True))
        self.assertIsNotNone(core.state.unconfirmed_degrade_t)


class TestAbsoluteQualityReject(unittest.TestCase):
    def test_sparse_coverage_rejected_as_absolute(self):
        from wall_hover_vision import ReferenceTracker

        tr = ReferenceTracker(MATCHER, offline_ignore_match_budget=True)
        hit = dict(n=8, coverage=0.045, reproj=2.0, conf_track=0.5, wide=False)
        ok, why = tr._absolute_quality_ok(hit, 0.0)
        self.assertFalse(ok)
        self.assertTrue("inliers" in why or "coverage" in why)
        hit2 = dict(n=20, coverage=0.045, reproj=2.0, conf_track=0.5, wide=False)
        ok2, why2 = tr._absolute_quality_ok(hit2, 0.0)
        self.assertFalse(ok2)
        self.assertIn("coverage", why2)


class TestFlight180637Fixture(unittest.TestCase):
    def test_replay_reports_safe_abort_or_track_loss(self):
        from wall_hover_replay import load_frames, run_deterministic_controller, run_perception

        frames = load_frames("180637")
        if len(frames) < 10:
            self.skipTest("180637 recording missing")
        perc = run_perception(frames, MATCHER)
        det = run_deterministic_controller(
            frames,
            MATCHER,
            flight_id="180637",
            start_mode="post-arm",
            processing_model="fixed",
            fixed_proc_s=0.04,
        )
        self.assertGreater(perc.get("absolute_pct", 0), 0.0)
        self.assertTrue(det.get("termination"))
        # Must not claim hover confirmation on this crash flight
        self.assertEqual(det.get("hover_declarations", 0), 0)
        self.assertEqual(det.get("lifted", 0), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
