"""DEGRADED_HOVER mode: absolute timeout with LOCAL/RELATIVE stabilization."""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from wall_hover_core import (
    CONTROL_PERIOD_S,
    TRACK_LOST_LAND_S,
    ExternalEvents,
    FlightConfig,
    FlightCore,
    Phase,
    SafetyAction,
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
        roll = int(max(-30, min(30, round(0.1 * x))))
        pitch = int(max(-30, min(30, round(0.1 * y))))
        thr = int(max(-20, min(20, round(-0.05 * y))))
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


def _abs(t, mid, x=0.0, y=0.0, s=1.0):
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
            tracking_state=TrackingState.TRACKING,
        )
    )


def _rel(t, mid, x=0.0, y=0.0, s=1.0, n=20, conf=0.8):
    return _snap(
        Measurement(
            valid=True,
            x=float(x),
            y=float(y),
            s=float(s),
            n=int(n),
            inlier_count=int(n),
            capture_t=float(t),
            conf_track=float(conf),
            conf_s=0.4,
            absolute_to_origin=False,
            pose_mode=PoseMode.RELATIVE,
            measurement_id=int(mid),
            tracking_state=TrackingState.DEGRADED,
        ),
        state=TrackingState.DEGRADED,
    )


def _local(t, mid, x=0.0, y=0.0, s=1.0, reset_count=1, ref_id=50):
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
            tracking_state=TrackingState.TRACKING,
            local_reference_id=int(ref_id),
            local_reference_active=True,
            local_reset_count=int(reset_count),
            local_x=float(x),
            local_y=float(y),
            local_scale=float(s),
        )
    )


def _unknown(t, mid):
    return _snap(
        Measurement(
            valid=False,
            capture_t=float(t),
            measurement_id=int(mid),
            pose_mode=PoseMode.UNKNOWN,
            tracking_state=TrackingState.LOST,
        ),
        state=TrackingState.LOST,
    )


def _lifted_core(**cfg_kw):
    core = FlightCore(
        _NullCtrl(),
        FlightConfig(want_fly=True, track_lost_s=1.0, absolute_watchdog=True, **cfg_kw),
    )
    core.begin(0.0)
    st = core.state
    st.origin_locked = st.armed = st.post_arm_ok = True
    st.lifted = st.stopping = True
    st.initial_climb_started = True
    st.phase = Phase.STOP_CLIMB
    st.stop_climb_enter_t = 0.5
    st.hover_thr = 10
    st.takeoff_t0 = 0.0
    st.min_usable_capture_t = -1.0
    st.last_usable_capture_t = 0.0
    st.last_frame_mono = 0.0
    st.diag_last_absolute_capture_t = 0.0
    return core


class DegradedHoverEntryExitTests(unittest.TestCase):
    def test_enters_degraded_on_absolute_timeout_with_relative(self):
        core = _lifted_core()
        # Seed absolute then feed consecutive relative while abs ages out.
        s0 = _abs(0.0, 1)
        core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True, new_frame=True, frame_capture_t=0.0))
        mid = 2
        last = None
        entered = False
        for i in range(1, 80):
            now = i * 0.05
            cap = now
            s = _rel(cap, mid, x=float(i), y=0.0)
            mid += 1
            d = core.tick(
                now,
                ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True, new_frame=True, frame_capture_t=cap),
            )
            last = d
            if core.state.degraded_hover_active:
                entered = True
                self.assertGreaterEqual(now, TRACK_LOST_LAND_S - 1e-6)
                self.assertEqual(core.state.phase, Phase.DEGRADED_HOVER)
                self.assertEqual(core.state.active_control_source, "RELATIVE")
                self.assertIn("no usable absolute", core.state.degraded_hover_entry_reason)
                self.assertIsNone(core.state.reason)
                break
        self.assertTrue(entered, "expected DEGRADED_HOVER entry")
        self.assertIsNotNone(last)
        self.assertEqual(last.safety, SafetyAction.NONE)

    def test_enters_degraded_with_local(self):
        core = _lifted_core()
        s0 = _abs(0.0, 1)
        core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        entered = False
        mid = 2
        for i in range(1, 80):
            now = i * 0.05
            s = _local(now, mid, x=1.0, y=-2.0, reset_count=1)
            mid += 1
            core.tick(now, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
            if core.state.degraded_hover_active:
                entered = True
                self.assertEqual(core.state.active_control_source, "LOCAL")
                self.assertEqual(core.state.phase, Phase.DEGRADED_HOVER)
                break
        self.assertTrue(entered)

    def test_no_degraded_without_reliable_visual_continues(self):
        """Absolute timeout without LOCAL/REL no longer auto-lands."""
        core = _lifted_core()
        s0 = _abs(0.0, 1)
        core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        saw_abs_timeout = False
        for i in range(1, 80):
            now = i * CONTROL_PERIOD_S
            s = _unknown(now, 100 + i)
            d = core.tick(now, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
            if core._watchdog_expired(core.state, now):
                saw_abs_timeout = True
                self.assertFalse(d.reason)
                self.assertFalse(core.state.degraded_hover_active)
                break
        self.assertTrue(saw_abs_timeout)

    def test_stale_relative_rejected_for_entry_continues(self):
        core = _lifted_core(degraded_min_streak=2)
        s0 = _abs(0.0, 1)
        core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        # One fresh relative, then only stale/duplicate — no degraded entry, no land.
        s1 = _rel(0.05, 2, x=1.0)
        core.tick(0.05, ExternalEvents(new_snap=s1, latest_snap=s1, worker_ok=True))
        saw_abs_timeout = False
        for i in range(2, 80):
            now = i * 0.05
            # Re-publish same stale relative snap (no new capture).
            d = core.tick(now, ExternalEvents(new_snap=None, latest_snap=s1, worker_ok=True))
            if core._watchdog_expired(core.state, now):
                saw_abs_timeout = True
                self.assertFalse(d.reason)
                self.assertFalse(core.state.degraded_hover_active)
                break
        self.assertTrue(saw_abs_timeout)

    def test_absolute_recovery_exits_degraded(self):
        core = _lifted_core()
        s0 = _abs(0.0, 1)
        core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        mid = 2
        for i in range(1, 80):
            now = i * 0.05
            s = _local(now, mid, x=0.5)
            mid += 1
            core.tick(now, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
            if core.state.degraded_hover_active:
                break
        self.assertTrue(core.state.degraded_hover_active)
        t = float(core.state.degraded_hover_enter_t) + 0.1
        s_abs = _abs(t, mid, x=2.0, y=3.0)
        d = core.tick(t, ExternalEvents(new_snap=s_abs, latest_snap=s_abs, worker_ok=True))
        self.assertFalse(core.state.degraded_hover_active)
        self.assertEqual(core.state.degraded_hover_exit_reason, "absolute_recovered")
        self.assertEqual(core.state.active_control_source, "ABSOLUTE")
        self.assertIn(core.state.phase, (Phase.STOP_CLIMB, Phase.HOLD))
        self.assertIsNone(d.reason)
        # Recovery clears episode drift.
        self.assertEqual(core.state.accumulated_relative_displacement, 0.0)

    def test_never_returns_to_takeoff(self):
        core = _lifted_core()
        s0 = _abs(0.0, 1)
        core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        mid = 2
        for i in range(1, 80):
            now = i * 0.05
            s = _rel(now, mid)
            mid += 1
            core.tick(now, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
            if core.state.degraded_hover_active:
                break
        self.assertTrue(core.state.degraded_hover_active)
        bad = core._set_phase(core.state, Phase.TAKEOFF)
        self.assertIsNotNone(bad)
        self.assertEqual(core.state.phase, Phase.DEGRADED_HOVER)


class DegradedHoverSafetyBoundsTests(unittest.TestCase):
    def _enter_degraded_relative(self, **cfg_kw):
        core = _lifted_core(**cfg_kw)
        s0 = _abs(0.0, 1)
        core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        mid = 2
        for i in range(1, 80):
            now = i * 0.05
            s = _rel(now, mid, x=float(i) * 0.5)
            mid += 1
            core.tick(now, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
            if core.state.degraded_hover_active:
                return core, mid, now
        self.fail("did not enter degraded")

    def test_visual_watchdog_lands(self):
        core, mid, t0 = self._enter_degraded_relative(degraded_visual_lost_s=0.3)
        # Stop feeding reliable visual; empty ticks age the visual watchdog.
        landed = False
        for i in range(1, 40):
            now = t0 + i * CONTROL_PERIOD_S
            d = core.tick(now, ExternalEvents(worker_ok=True))
            if d.reason:
                landed = True
                self.assertIn("no reliable visual", d.reason)
                self.assertEqual(core.state.landing_trigger_reason, d.reason)
                break
        self.assertTrue(landed)

    def test_relative_only_bound_lands(self):
        core, mid, t0 = self._enter_degraded_relative(degraded_relative_only_max_s=0.4)
        landed = False
        for i in range(1, 40):
            now = t0 + i * 0.05
            s = _rel(now, mid + i, x=float(i))
            d = core.tick(now, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
            if d.reason:
                landed = True
                self.assertIn("relative-only exceeded", d.reason)
                break
        self.assertTrue(landed)

    def test_accumulated_displacement_lands(self):
        core, mid, t0 = self._enter_degraded_relative(degraded_max_displacement_px=5.0)
        landed = False
        x = 0.0
        for i in range(1, 40):
            now = t0 + i * 0.05
            x += 3.0
            s = _rel(now, mid + i, x=x)
            d = core.tick(now, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
            if d.reason:
                landed = True
                self.assertIn("accumulated relative displacement", d.reason)
                break
        self.assertTrue(landed)

    def test_local_reference_replacement_does_not_reset_displacement(self):
        core = _lifted_core(degraded_max_displacement_px=1000.0, degraded_max_uncertainty=1000.0)
        s0 = _abs(0.0, 1)
        core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        mid = 2
        # Build relative displacement before/during degraded.
        for i in range(1, 50):
            now = i * 0.05
            s = _rel(now, mid, x=float(i) * 2.0)
            mid += 1
            core.tick(now, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
            if core.state.degraded_hover_active:
                break
        self.assertTrue(core.state.degraded_hover_active)
        disp_before = float(core.state.accumulated_relative_displacement)
        self.assertGreater(disp_before, 0.0)
        unc_before = float(core.state.accumulated_tracking_uncertainty)
        t = float(core.state.degraded_hover_enter_t) + 0.05
        # LOCAL replacement with higher reset_count — must not zero displacement.
        s_l = _local(t, mid, x=0.0, y=0.0, reset_count=3, ref_id=99)
        core.tick(t, ExternalEvents(new_snap=s_l, latest_snap=s_l, worker_ok=True))
        self.assertEqual(core.state.active_control_source, "LOCAL")
        self.assertGreaterEqual(core.state.accumulated_relative_displacement, disp_before - 1e-6)
        self.assertGreater(core.state.accumulated_tracking_uncertainty, unc_before)

    def test_uncertainty_bound_lands(self):
        core, mid, t0 = self._enter_degraded_relative(
            degraded_max_uncertainty=1.0, degraded_relative_only_max_s=30.0
        )
        landed = False
        for i in range(1, 40):
            now = t0 + i * 0.05
            s = _rel(now, mid + i, x=0.1 * i)
            d = core.tick(now, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
            if d.reason:
                landed = True
                self.assertIn("tracking uncertainty", d.reason)
                break
        self.assertTrue(landed)


class DegradedHoverDiagnosticsTests(unittest.TestCase):
    def test_decision_info_exposes_csv_fields(self):
        core = _lifted_core()
        s0 = _abs(0.0, 1)
        core.tick(0.0, ExternalEvents(new_snap=s0, latest_snap=s0, worker_ok=True))
        mid = 2
        d = None
        for i in range(1, 80):
            now = i * 0.05
            s = _rel(now, mid)
            mid += 1
            d = core.tick(now, ExternalEvents(new_snap=s, latest_snap=s, worker_ok=True))
            if core.state.degraded_hover_active:
                break
        self.assertTrue(core.state.degraded_hover_active)
        info = d.info
        for key in (
            "degraded_hover_active",
            "degraded_hover_duration_ms",
            "active_control_source",
            "degraded_hover_entry_reason",
            "degraded_hover_exit_reason",
            "reliable_visual_age_ms",
            "relative_only_duration_ms",
            "accumulated_relative_displacement",
            "accumulated_tracking_uncertainty",
            "landing_trigger_reason",
        ):
            self.assertIn(key, info)
        self.assertEqual(float(info["degraded_hover_active"]), 1.0)
        self.assertEqual(info["active_control_source"], "RELATIVE")


if __name__ == "__main__":
    unittest.main()
