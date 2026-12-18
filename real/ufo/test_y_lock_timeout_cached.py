"""STOP_CLIMB Y-lock timeout may use a still-fresh cached absolute measurement."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from wall_hover_core import (
    STOP_CLIMB_Y_LOCK_TIMEOUT_S,
    ExternalEvents,
    FlightConfig,
    FlightCore,
    MeasEventKind,
    Phase,
)
from wall_hover_vision import Measurement, PoseMode, TrackerSnapshot, TrackingState


class _Ctrl:
    pitch_bias = 0
    limit = 30
    trim = [0.0, 0.0, 0.0]
    prev = None
    vel = np.zeros(3)

    def reset_motion(self):
        self.prev = None
        self.vel[:] = 0.0

    def step(self, *a, **k):
        return (0, 0, 0), {"thr_alt": 0.0, "thr_att": 0.0, "vs": 0.0}


def _abs_snap(t, mid, y=50.0, frame_id=174):
    m = Measurement(
        valid=True,
        x=10.0,
        y=float(y),
        s=1.0,
        n=30,
        inlier_count=30,
        capture_t=float(t),
        conf_track=1.0,
        conf_s=0.5,
        absolute_to_origin=True,
        pose_mode=PoseMode.ABSOLUTE,
        measurement_id=int(mid),
        frame_id=int(frame_id),
        tracking_state=TrackingState.TRACKING,
    )
    return TrackerSnapshot(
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


def _lifted_stop_climb(enter_t=3.50):
    core = FlightCore(_Ctrl(), FlightConfig(want_fly=True, stale_ms=250.0))
    core.begin(0.0)
    st = core.state
    st.origin_locked = st.armed = st.post_arm_ok = True
    st.lifted = st.stopping = True
    st.initial_climb_started = True
    st.phase = Phase.STOP_CLIMB
    st.stop_climb_enter_t = float(enter_t)
    st.hover_thr = 10
    st.min_usable_capture_t = -1.0
    st.last_usable_capture_t = float(enter_t)
    st.last_frame_mono = float(enter_t)
    st.ignore_y = True
    return core


class YLockTimeoutCachedTests(unittest.TestCase):
    def test_cached_fresh_absolute_locks_after_timeout(self):
        """Reproduce 145425: NEW_VALID at t=timeout-12ms, then NO_NEW_BUT_FRESH after timeout."""
        enter = 3.50
        core = _lifted_stop_climb(enter)
        # Last NEW_VALID just before timeout (988ms elapsed if timeout=1.0 → at enter+0.988).
        t_new = enter + STOP_CLIMB_Y_LOCK_TIMEOUT_S - 0.012
        s = _abs_snap(t_new, 10, y=252.5, frame_id=174)
        d0 = core.tick(t_new, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
        self.assertFalse(core.state.alt_locked, d0.note)
        # Next control tick: no new snap, previous still fresh, elapsed > 1.0s.
        t_cached = enter + STOP_CLIMB_Y_LOCK_TIMEOUT_S + 0.009
        d1 = core.tick(t_cached, ExternalEvents(new_snap=None, latest_snap=s, worker_ok=True))
        self.assertTrue(core.state.alt_locked, d1.note)
        self.assertEqual(core.state.y_lock_timeout_source, "cached")
        self.assertEqual(core.state.y_lock_reason, "stop_climb_timeout_cached")
        self.assertEqual(core.state.y_lock_timeout_frame_id, 174)
        self.assertAlmostEqual(core.state.y_baseline, 252.5, places=1)
        self.assertEqual(core.state.phase, Phase.HOLD)
        # Timeout path must not require the normal calm streak (≥4).
        self.assertLess(core.state.alt_lock_meas_streak, 4)

    def test_stale_or_non_absolute_still_locks_after_timeout(self):
        """Timeout Y-lock no longer requires fresh absolute — stale/LOCAL also lock."""
        enter = 3.50
        core = _lifted_stop_climb(enter)
        t_new = enter + 0.05
        s = _abs_snap(t_new, 10, y=100.0, frame_id=100)
        core.tick(t_new, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
        # Past the timeout; absolute sample is older than stale_ms — still lock on obs_y.
        t_late = enter + STOP_CLIMB_Y_LOCK_TIMEOUT_S + 0.05
        d = core.tick(t_late, ExternalEvents(new_snap=None, latest_snap=s, worker_ok=True))
        self.assertTrue(core.state.alt_locked, d.note)
        self.assertAlmostEqual(core.state.y_baseline, 100.0, places=1)

    def test_local_degraded_locks_after_timeout(self):
        enter = 3.50
        core = _lifted_stop_climb(enter)
        t = enter + STOP_CLIMB_Y_LOCK_TIMEOUT_S + 0.05
        m = Measurement(
            valid=True,
            x=5.0,
            y=88.0,
            s=1.05,
            n=20,
            inlier_count=20,
            capture_t=float(t),
            conf_track=0.8,
            conf_s=0.0,
            absolute_to_origin=False,
            pose_mode=PoseMode.LOCAL,
            measurement_id=50,
            frame_id=250,
            tracking_state=TrackingState.DEGRADED,
        )
        snap = TrackerSnapshot(
            state=TrackingState.DEGRADED,
            measurement=m,
            last_valid=m,
            consecutive_failures=0,
            time_since_last_valid=0.0,
            soft_rekeys=0,
            hard_resets=0,
            recovered_matches=0,
            origin_ok=True,
        )
        d = core.tick(t, ExternalEvents(new_snap=snap, latest_snap=snap, worker_ok=True))
        self.assertTrue(core.state.alt_locked, d.note)
        self.assertEqual(core.state.y_lock_reason, "stop_climb_timeout")
        self.assertAlmostEqual(core.state.y_baseline, 88.0, places=1)
        self.assertEqual(core.state.phase, Phase.HOLD)

    def test_new_valid_after_timeout_still_locks(self):
        enter = 3.50
        core = _lifted_stop_climb(enter)
        t = enter + STOP_CLIMB_Y_LOCK_TIMEOUT_S + 0.05
        s = _abs_snap(t, 11, y=40.0, frame_id=180)
        d = core.tick(t, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
        self.assertTrue(core.state.alt_locked, d.note)
        self.assertEqual(core.state.y_lock_timeout_source, "new")
        self.assertEqual(core.state.y_lock_reason, "stop_climb_timeout")

    def test_timeout_locks_without_confirmed_liftoff(self):
        """Climb cue only (|y| under LIFT_PX). After timeout, lock Y and enter HOLD."""
        enter = 3.21
        core = _lifted_stop_climb(enter)
        core.state.lifted = False
        core.state.lift_t = None
        t = enter + STOP_CLIMB_Y_LOCK_TIMEOUT_S + 0.02
        s = _abs_snap(t, 12, y=14.9, frame_id=200)
        d = core.tick(t, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
        self.assertTrue(core.state.alt_locked, d.note)
        self.assertEqual(core.state.phase, Phase.HOLD)
        self.assertEqual(core.state.y_lock_reason, "stop_climb_timeout")
        self.assertAlmostEqual(core.state.y_baseline, 14.9, places=1)
        self.assertTrue(core.state.lifted)
        self.assertIsNone(d.reason)

    def test_climb_cue_does_not_take_unconfirmed_abort(self):
        """Once the climb cue has fired, a short vision loss must not abort before the Y lock."""
        core = _lifted_stop_climb(3.21)
        core.state.lifted = False
        core.state.phase = Phase.COAST_CLIMB
        core.state.initial_climb_started = True
        lost = TrackerSnapshot(
            state=TrackingState.LOST,
            measurement=Measurement(
                valid=False,
                capture_t=3.30,
                measurement_id=20,
                pose_mode=PoseMode.UNKNOWN,
                tracking_state=TrackingState.LOST,
            ),
            last_valid=None,
            consecutive_failures=3,
            time_since_last_valid=0.4,
            soft_rekeys=0,
            hard_resets=0,
            recovered_matches=0,
            origin_ok=True,
        )
        d = core.tick(3.70, ExternalEvents(new_snap=lost, latest_snap=lost, worker_ok=True))
        self.assertIsNone(d.reason)
        self.assertNotIn("unconfirmed", str(d.reason))


if __name__ == "__main__":
    unittest.main()
