"""Jump liftoff: a fast image jump followed by vision loss during unconfirmed takeoff."""
from __future__ import annotations

import unittest

from test_wall_hover_safety import _abs_snap, _invalid_snap, make_ctrl
from wall_hover_core import CONTROL_PERIOD_S, ExternalEvents, FlightConfig, FlightCore, Phase


def _core():
    core = FlightCore(
        make_ctrl(),
        FlightConfig(
            want_fly=True,
            unconfirmed_takeoff_abort_s=0.35,
            track_lost_s=1.0,
            absolute_watchdog=True,
        ),
    )
    core.begin(0.0)
    st = core.state
    st.origin_locked = st.armed = st.post_arm_ok = True
    st.phase = Phase.TAKEOFF
    st.takeoff_t0 = 0.0
    st.min_usable_capture_t = -1.0
    st.last_usable_capture_t = 0.0
    st.last_frame_mono = 0.0
    return core


def _fly(core, track, t_end):
    """track(t) -> (x, y) or None for an invalid measurement; one new frame every 40 ms."""
    mid, last_frame = 0, -1.0
    for i in range(int(t_end / CONTROL_PERIOD_S) + 1):
        t = i * CONTROL_PERIOD_S
        if t - last_frame >= 0.04 - 1e-9:
            last_frame, mid = t, mid + 1
            xy = track(t)
            snap = _invalid_snap(t, mid) if xy is None else _abs_snap(xy[0], xy[1], 1.0, t, mid)
            ev = ExternalEvents(new_snap=snap, latest_snap=snap, worker_ok=True, new_frame=True, frame_capture_t=t)
        else:
            ev = ExternalEvents(worker_ok=True)
        d = core.tick(t, ev)
        if d.reason:
            return t, d
    return None, None


class TestJumpLiftoff(unittest.TestCase):
    def test_140304_jump_then_loss_is_climb_not_unconfirmed_abort(self):
        # Shape of 20261216-140304: still, then ~11 px in 0.1 s, then LOST.
        def track(t):
            if t < 1.0:
                return (0.0, 0.0)
            if t < 1.12:
                k = (t - 1.0) / 0.1
                return (8.3 * min(k, 1.0), -6.9 * min(k, 1.0))
            return None

        core = _core()
        t, d = _fly(core, track, 4.0)
        st = core.state
        self.assertTrue(st.jump_liftoff)
        self.assertTrue(st.initial_climb_started)
        self.assertTrue(any(e["event"] == "jump_liftoff" for e in st.flight_events))
        # Absolute loss no longer auto-lands; climb continues without absolute.
        self.assertIsNone(d)
        self.assertIsNone(st.reason)
        self.assertTrue(core._watchdog_expired(st, 1.12 + 1.0))

    def test_jump_liftoff_cuts_climb_throttle(self):
        def track(t):
            if t < 1.0:
                return (0.0, 0.0)
            if t < 1.12:
                return (8.3 * min((t - 1.0) / 0.1, 1.0), 0.0)
            return None

        core = _core()
        cfg = core.cfg
        thr_after = []
        mid, last_frame = 0, -1.0
        for i in range(int(1.6 / CONTROL_PERIOD_S)):
            t = i * CONTROL_PERIOD_S
            if t - last_frame >= 0.04 - 1e-9:
                last_frame, mid = t, mid + 1
                xy = track(t)
                snap = _invalid_snap(t, mid) if xy is None else _abs_snap(xy[0], xy[1], 1.0, t, mid)
                ev = ExternalEvents(new_snap=snap, latest_snap=snap, worker_ok=True, new_frame=True, frame_capture_t=t)
            else:
                ev = ExternalEvents(worker_ok=True)
            d = core.tick(t, ev)
            if core.state.jump_liftoff:
                thr_after.append(d.req_thr)
        self.assertTrue(thr_after)
        self.assertTrue(all(v < cfg.climb_thr for v in thr_after), thr_after[:5])

    def test_slow_drift_then_loss_starts_climb(self):
        # 20261216-140227 drifted ~4 px/s. That is not a jump. Sustained vision
        # loss is still the takeoff signal and enters climb instead of landing.
        def track(t):
            if t < 2.0:
                return (4.0 * t, 0.0)
            return None

        core = _core()
        t, d = _fly(core, track, 4.0)
        self.assertFalse(core.state.jump_liftoff)
        self.assertTrue(core.state.initial_climb_started)
        self.assertTrue(any(e["event"] == "vision_takeoff" for e in core.state.flight_events))
        # Absolute loss no longer auto-lands; climb continues without absolute.
        self.assertIsNone(d)
        self.assertIsNone(core.state.reason)
        self.assertTrue(core._watchdog_expired(core.state, 2.0 + 1.0))

    def test_jump_without_vision_loss_is_not_jump_liftoff(self):
        def track(t):
            return (0.0, 0.0) if t < 1.0 else (8.0, -3.0)

        core = _core()
        t, d = _fly(core, track, 2.0)
        self.assertFalse(core.state.jump_liftoff)
        self.assertIsNone(d)


if __name__ == "__main__":
    unittest.main()
