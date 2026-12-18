"""STOP_CLIMB +0.5s clears ignore_y and assumes liftoff."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from wall_hover_core import (
    STOP_CLIMB_ENABLE_Y_S,
    ExternalEvents,
    FlightConfig,
    FlightCore,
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

    def step(self, x, y, s, dt, learn_trim=False, scale_weight=1.0, frame_id=None):
        # Negative thr when y>0 (climb in image → cut throttle).
        thr = int(max(-30, min(30, round(-0.4 * y))))
        return (0, 0, thr), {"thr_alt": float(thr), "thr_att": 0.0, "vs": 0.0}


def _abs(t, mid, *, y=0.0, frame_id=10):
    m = Measurement(
        valid=True,
        x=0.0,
        y=float(y),
        s=1.0,
        n=30,
        conf_track=1.0,
        conf_x=1.0,
        conf_y=1.0,
        conf_s=0.5,
        absolute_to_origin=True,
        pose_mode=PoseMode.ABSOLUTE,
        measurement_id=int(mid),
        frame_id=int(frame_id),
        reference_id=1,
        tracking_state=TrackingState.TRACKING,
        capture_t=float(t),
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


class StopClimbEnableYTests(unittest.TestCase):
    def _core_in_stop_climb(self, enter_t=1.0):
        core = FlightCore(_Ctrl(), FlightConfig(want_fly=True))
        core.begin(0.0)
        st = core.state
        st.origin_locked = st.armed = st.post_arm_ok = True
        st.initial_climb_started = True
        st.climb_t = enter_t - 0.6
        st.t_climb = st.climb_t
        st.takeoff_t0 = 0.0
        st.phase = Phase.STOP_CLIMB
        st.stopping = True
        st.stop_climb_enter_t = float(enter_t)
        st.hover_thr = 12
        st.ignore_y = True
        st.lifted = False
        st.min_usable_capture_t = -1.0
        st.last_usable_capture_t = float(enter_t)
        st.last_frame_mono = float(enter_t)
        return core

    def test_before_delay_keeps_ignore_y(self):
        enter = 1.0
        core = self._core_in_stop_climb(enter)
        t = enter + STOP_CLIMB_ENABLE_Y_S - 0.05
        s = _abs(t, 1, y=40.0, frame_id=20)
        core.tick(t, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
        self.assertTrue(core.state.ignore_y)
        self.assertFalse(core.state.lifted)

    def test_after_delay_enables_y_and_liftoff(self):
        enter = 1.0
        core = self._core_in_stop_climb(enter)
        # y≈0 so Y-lock timeout does not race; enable-y still assumes liftoff.
        t = enter + STOP_CLIMB_ENABLE_Y_S + 0.02
        s0 = _abs(t, 2, y=0.0, frame_id=21)
        d = core.tick(t, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        self.assertFalse(core.state.ignore_y)
        self.assertTrue(core.state.lifted)
        self.assertIn("enable y", d.note or "")
        # Next absolute sample with climb should cut throttle via altitude PD.
        t2 = t + 0.05
        s1 = _abs(t2, 3, y=40.0, frame_id=22)
        d2 = core.tick(t2, ExternalEvents(new_snap=s1, latest_snap=s1, worker_ok=True))
        self.assertLess(core.state.cmd_thr_pd, 0)
        # Mixer must apply thr_alt (not drop it until alt_locked / HOLD).
        base = float(
            core.state.hover_thr
            if core.state.hover_thr is not None
            else core.cfg.float_thr
        )
        self.assertLess(int(d2.req_thr), int(round(base)))

    def test_local_pd_uses_y_after_stop_climb_enable(self):
        enter = 1.0
        core = self._core_in_stop_climb(enter)
        core.state.ignore_y = False
        core.state.lifted = True
        core.state.y_baseline = 0.0
        meas = Measurement(
            valid=True,
            x=5.0,
            y=40.0,
            s=1.0,
            n=28,
            conf_track=0.9,
            conf_x=1.0,
            conf_y=1.0,
            conf_s=0.5,
            absolute_to_origin=False,
            pose_mode=PoseMode.LOCAL,
            measurement_id=9,
            frame_id=55,
            reference_id=50,
            local_reference_id=50,
            capture_t=enter + 1.0,
        )
        core._apply_pd(core.state, core.cfg, meas, now=enter + 1.0)
        self.assertLess(core.state.cmd_thr_pd, 0)


if __name__ == "__main__":
    unittest.main()
