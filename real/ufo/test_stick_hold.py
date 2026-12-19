"""Hold thr/pitch/roll until a successful current≠ref vision match."""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from wall_hover_core import (
    ExternalEvents,
    FlightConfig,
    FlightCore,
    Phase,
)
from wall_hover_vision import Measurement, PoseMode, TrackerSnapshot, TrackingState


class _NullCtrl:
    pitch_bias = 0
    limit = 30
    trim = [0.0, 0.0, 0.0]
    prev = None
    vel = __import__("numpy").zeros(3)

    def reset_motion(self):
        self.prev = None
        self.vel[:] = 0.0

    def step(self, x, y, s, dt, learn_trim=False, scale_weight=1.0, frame_id=None):
        roll = int(max(-30, min(30, round(0.5 * x))))
        pitch = int(max(-30, min(30, round(0.5 * y))))
        thr = int(max(-20, min(20, round(-0.2 * y))))
        return (roll, pitch, thr), {"thr_alt": float(thr), "thr_att": 0.0, "vs": 0.0}


def _snap(meas, state=TrackingState.TRACKING):
    return TrackerSnapshot(
        state=state,
        measurement=meas,
        last_valid=meas if meas.valid else None,
        consecutive_failures=0,
        time_since_last_valid=0.0,
        soft_rekeys=0,
        hard_resets=0,
        recovered_matches=0,
        origin_ok=True,
    )


def _abs(t, mid, *, frame_id, ref_id, x=0.0, y=0.0, s=1.0):
    return _snap(
        Measurement(
            valid=True,
            x=float(x),
            y=float(y),
            s=float(s),
            n=30,
            inlier_count=30,
            capture_t=float(t),
            conf_track=1.0,
            conf_s=0.5,
            absolute_to_origin=True,
            pose_mode=PoseMode.ABSOLUTE,
            measurement_id=int(mid),
            frame_id=int(frame_id),
            reference_id=int(ref_id),
            tracking_state=TrackingState.TRACKING,
        )
    )


def _local(
    t,
    mid,
    *,
    frame_id,
    ref_id,
    x=0.0,
    y=0.0,
    s=1.0,
    reason="",
    reset=False,
):
    return _snap(
        Measurement(
            valid=True,
            x=float(x),
            y=float(y),
            s=float(s),
            n=28,
            inlier_count=28,
            capture_t=float(t),
            conf_track=0.9,
            conf_s=0.5,
            absolute_to_origin=False,
            pose_mode=PoseMode.LOCAL,
            measurement_id=int(mid),
            frame_id=int(frame_id),
            reference_id=int(ref_id),
            tracking_state=TrackingState.TRACKING,
            local_reference_id=int(ref_id),
            local_reference_active=True,
            local_reset_count=1,
            local_coordinate_reset=bool(reset),
            reason=str(reason or ""),
            local_x=float(x),
            local_y=float(y),
            local_scale=float(s),
        )
    )


def _invalid(t, mid, *, frame_id=0):
    return _snap(
        Measurement(
            valid=False,
            capture_t=float(t),
            measurement_id=int(mid),
            frame_id=int(frame_id),
            pose_mode=PoseMode.UNKNOWN,
            tracking_state=TrackingState.LOST,
        ),
        state=TrackingState.LOST,
    )


def _hover_core():
    core = FlightCore(_NullCtrl(), FlightConfig(want_fly=True, track_lost_s=1.0))
    core.begin(0.0)
    st = core.state
    st.origin_locked = st.armed = st.post_arm_ok = True
    st.lifted = st.stopping = True
    st.initial_climb_started = True
    st.phase = Phase.STOP_CLIMB
    st.stop_climb_enter_t = 0.5
    st.hover_thr = 12
    st.takeoff_t0 = 0.0
    st.min_usable_capture_t = -1.0
    st.last_usable_capture_t = 0.0
    st.last_frame_mono = 0.0
    st.diag_last_absolute_capture_t = 0.0
    return core


class StickHoldTests(unittest.TestCase):
    def test_invalid_holds_previous_sticks(self):
        core = _hover_core()
        s0 = _abs(0.0, 1, frame_id=10, ref_id=1, x=20.0, y=10.0)
        d0 = core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        prev = d0.stick_bytes
        self.assertFalse(core.state.sticks_hold_active)
        self.assertNotEqual(prev[0], 128)  # roll moved

        s1 = _invalid(0.05, 2, frame_id=11)
        d1 = core.tick(0.05, ExternalEvents(new_snap=s1, latest_snap=s1, worker_ok=True))
        self.assertTrue(core.state.sticks_hold_active)
        self.assertEqual(core.state.sticks_hold_reason, "no_usable_absolute_or_relative")
        self.assertEqual(d1.stick_bytes, prev)

        d2 = core.tick(0.07, ExternalEvents(new_snap=None, latest_snap=s1, worker_ok=True))
        self.assertEqual(d2.stick_bytes, prev)

    def test_new_local_ref_holds_sticks(self):
        core = _hover_core()
        s0 = _abs(0.0, 1, frame_id=10, ref_id=1, x=16.0, y=8.0)
        d0 = core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        prev = d0.stick_bytes

        s1 = _local(
            0.05,
            2,
            frame_id=50,
            ref_id=50,
            x=0.0,
            y=0.0,
            reason="local_reference_acquired",
            reset=True,
        )
        d1 = core.tick(0.05, ExternalEvents(new_snap=s1, latest_snap=s1, worker_ok=True))
        self.assertTrue(core.state.sticks_hold_active)
        self.assertEqual(core.state.sticks_hold_reason, "new_reference")
        self.assertEqual(d1.stick_bytes, prev)

    def test_current_eq_ref_keeps_altitude_cut(self):
        """Identity rekey must not drop a still-valid altitude cut for one frame."""
        core = _hover_core()
        core.state.ignore_y = False
        core.state.y_baseline = 0.0
        s_ref = _local(
            0.0,
            1,
            frame_id=40,
            ref_id=40,
            x=10.0,
            y=80.0,
            reason="local_reference_acquired",
            reset=True,
        )
        core.tick(0.0, ExternalEvents(new_snap=s_ref, latest_snap=s_ref, worker_ok=True))

        s_cut = _local(0.05, 2, frame_id=41, ref_id=40, x=10.0, y=80.0)
        d_cut = core.tick(0.05, ExternalEvents(new_snap=s_cut, latest_snap=s_cut, worker_ok=True))
        self.assertFalse(core.state.sticks_hold_active)
        self.assertLess(int(core.state.cmd_thr_pd), 0)
        cut_thr = int(d_cut.req_thr)
        cut_alt = int(core.state.cmd_thr_pd)

        s_same = _local(
            0.10,
            3,
            frame_id=50,
            ref_id=50,
            x=10.0,
            y=80.0,
            reason="current_frame_ref_scale_loss",
        )
        d_same = core.tick(0.10, ExternalEvents(new_snap=s_same, latest_snap=s_same, worker_ok=True))
        self.assertTrue(core.state.sticks_hold_active)
        self.assertEqual(core.state.sticks_hold_reason, "current_eq_ref")
        self.assertEqual(int(core.state.cmd_thr_pd), cut_alt)
        self.assertEqual(int(d_same.req_thr), cut_thr)
        self.assertEqual(float(d_same.info.get("thr_alt", 0.0)), float(cut_alt))

    def test_unlocks_on_current_ne_ref_local_match(self):
        core = _hover_core()
        s0 = _abs(0.0, 1, frame_id=10, ref_id=1, x=16.0, y=8.0)
        d0 = core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        prev = d0.stick_bytes

        s1 = _local(
            0.05,
            2,
            frame_id=50,
            ref_id=50,
            x=0.0,
            y=0.0,
            reason="local_reference_acquired",
            reset=True,
        )
        core.tick(0.05, ExternalEvents(new_snap=s1, latest_snap=s1, worker_ok=True))
        self.assertTrue(core.state.sticks_hold_active)

        # Same frame as ref — still hold.
        s_same = _local(0.07, 3, frame_id=50, ref_id=50, x=4.0, y=-2.0)
        d_same = core.tick(0.07, ExternalEvents(new_snap=s_same, latest_snap=s_same, worker_ok=True))
        self.assertTrue(core.state.sticks_hold_active)
        self.assertEqual(d_same.stick_bytes, prev)

        # Different current frame — sticks may update from PD.
        s2 = _local(0.10, 4, frame_id=55, ref_id=50, x=30.0, y=-20.0)
        d2 = core.tick(0.10, ExternalEvents(new_snap=s2, latest_snap=s2, worker_ok=True))
        self.assertFalse(core.state.sticks_hold_active)
        self.assertNotEqual(d2.stick_bytes, prev)

    def test_arming_schedule_still_changes_without_vision(self):
        core = FlightCore(
            _NullCtrl(),
            FlightConfig(
                want_fly=True,
                arm_steps=((140, 0.05), (150, 0.05), (160, 0.05)),
            ),
        )
        core.begin(0.0)
        st = core.state
        st.origin_locked = True
        st.phase = Phase.ARMING
        st.arm_i = 0
        st.arm_step_t0 = 0.0
        st.last_frame_mono = 0.0
        st.last_usable_mono = 0.0
        st.last_usable_capture_t = 0.0
        st.min_usable_capture_t = -1.0

        d0 = core.tick(0.0, ExternalEvents(worker_ok=True))
        d1 = core.tick(0.06, ExternalEvents(worker_ok=True))
        self.assertEqual(core.state.phase, Phase.ARMING)
        self.assertFalse(core.state.sticks_hold_active)
        # Arm thr bytes change across steps (128+offset).
        self.assertNotEqual(d0.stick_bytes[2], d1.stick_bytes[2])


class CoastClimbAttitudeThrTests(unittest.TestCase):
    """COAST_CLIMB with nonzero attitude uses the same thr base as STOP_CLIMB."""

    def _core(self):
        cfg = FlightConfig(want_fly=True, float_thr=12, stop_climb_thr=-20)
        core = FlightCore(_NullCtrl(), cfg)
        core.begin(0.0)
        st = core.state
        st.armed = True
        st.post_arm_ok = True
        st.initial_climb_started = True
        st.cmd_fresh = True
        st.cmd_thr_att = 0
        st.ramp = cfg.stop_climb_thr
        st.hover_thr = cfg.float_thr
        return core

    def test_coast_idle_attitude_uses_ramp(self):
        core = self._core()
        st = core.state
        st.phase = Phase.COAST_CLIMB
        st.cmd_roll = 0
        st.cmd_pitch = 0
        _r, _p, thr = core._compute_applied(st)
        self.assertEqual(thr, -20)

    def test_coast_nonzero_attitude_matches_stop_climb_base(self):
        core = self._core()
        st = core.state
        st.phase = Phase.COAST_CLIMB
        st.cmd_roll = 0
        st.cmd_pitch = -10
        _r, _p, thr_coast = core._compute_applied(st)
        st.phase = Phase.STOP_CLIMB
        st.cmd_roll = 0
        st.cmd_pitch = -10
        _r, _p, thr_stop = core._compute_applied(st)
        self.assertEqual(thr_coast, thr_stop)
        self.assertEqual(thr_coast, 12)


if __name__ == "__main__":
    unittest.main()
