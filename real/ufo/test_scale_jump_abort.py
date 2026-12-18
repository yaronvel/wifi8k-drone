"""Abort flight when accepted control scale jumps by more than 10%."""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from wall_hover_core import (
    SCALE_JUMP_ABORT_FRAC,
    FlightConfig,
    FlightCore,
    Phase,
)
from wall_hover_vision import PoseMode, TrackingState


class _NullCtrl:
    pitch_bias = 0
    limit = 31

    def reset_motion(self):
        pass

    def step(self, *a, **k):
        return 0, 0, 0, {}


class _Meas:
    def __init__(self, s, conf_s=0.8, x=0.0, y=0.0, n=20, capture_t=1.0):
        self.s = float(s)
        self.conf_s = float(conf_s)
        self.conf_x = 0.8
        self.conf_y = 0.8
        self.x = float(x)
        self.y = float(y)
        self.n = int(n)
        self.capture_t = float(capture_t)
        self.reference_id = 1
        self.match_method = "lk_sim2"
        self.pose_mode = PoseMode.LOCAL
        self.tracking_state = TrackingState.DEGRADED
        self.age_ms = lambda _now: 20.0


class ScaleJumpAbortTests(unittest.TestCase):
    def test_frac_is_ten_percent(self):
        self.assertAlmostEqual(SCALE_JUMP_ABORT_FRAC, 0.10, places=5)

    def test_update_obs_flags_large_jump(self):
        core = FlightCore(_NullCtrl(), FlightConfig(want_fly=True))
        core.begin(0.0)
        st = core.state
        st.armed = True
        st.phase = Phase.HOLD
        st.last_obs_s = 0.891
        st.last_obs_x = 0.0
        st.last_obs_y = 0.0
        st.last_obs_capture_t = 1.0
        core._update_obs(st, _Meas(1.150, conf_s=0.5, capture_t=1.05))
        self.assertTrue(st.scale_jump_abort)
        self.assertIn("0.891", st.scale_jump_abort_detail)
        self.assertIn("1.150", st.scale_jump_abort_detail)

    def test_small_step_ok(self):
        core = FlightCore(_NullCtrl(), FlightConfig(want_fly=True))
        core.begin(0.0)
        st = core.state
        st.last_obs_s = 1.0
        st.last_obs_x = 0.0
        st.last_obs_y = 0.0
        st.last_obs_capture_t = 1.0
        core._update_obs(st, _Meas(1.08, conf_s=0.8, capture_t=1.05))
        self.assertFalse(st.scale_jump_abort)
        self.assertAlmostEqual(st.obs_s, 1.08, places=5)

    def test_conf_s_zero_hold_does_not_abort(self):
        core = FlightCore(_NullCtrl(), FlightConfig(want_fly=True))
        core.begin(0.0)
        st = core.state
        st.last_obs_s = 0.891
        st.last_obs_x = 0.0
        st.last_obs_y = 0.0
        st.last_obs_capture_t = 1.0
        core._update_obs(st, _Meas(1.150, conf_s=0.0, capture_t=1.05))
        self.assertFalse(st.scale_jump_abort)
        self.assertAlmostEqual(st.obs_s, 0.891, places=5)


if __name__ == "__main__":
    unittest.main()
