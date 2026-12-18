"""When final thr < 0, applied roll uses ×1 (no boost) and is clamped to ±75."""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from wall_hover_core import FlightConfig, FlightCore, Phase


class _NullCtrl:
    pitch_bias = 0
    limit = 31

    def reset_motion(self):
        pass


class RollBoostWhenThrCutTests(unittest.TestCase):
    def _hold_core(self, *, roll: int, thr_pd: int, float_thr: int = 0):
        cfg = FlightConfig(
            want_fly=True,
            float_thr=float_thr,
            thr_min_after_takeoff=-80,
            thr_max_after_takeoff=80,
            att_thr_boost_max=0,
        )
        core = FlightCore(_NullCtrl(), cfg)
        core.begin(0.0)
        st = core.state
        st.armed = True
        st.post_arm_ok = True
        st.initial_climb_started = True
        st.alt_locked = True
        st.lifted = True
        st.cmd_fresh = True
        st.hover_thr = float_thr
        st.phase = Phase.HOLD
        st.cmd_roll = int(roll)
        st.cmd_pitch = 0
        st.cmd_thr_pd = int(thr_pd)
        st.cmd_thr_att = 0
        st.cmd_info = {"alt_cut_allow": 1.0, "alt_cut_eligible": 1.0, "roll": float(roll)}
        return core

    def test_no_boost_positive_roll_when_thr_negative(self):
        core = self._hold_core(roll=14, thr_pd=-20, float_thr=0)
        r, _p, t = core._compute_applied(core.state)
        self.assertLess(t, 0)
        self.assertEqual(r, 14)  # ×1

    def test_no_boost_negative_roll_when_thr_negative(self):
        core = self._hold_core(roll=-18, thr_pd=-10, float_thr=0)
        r, _p, t = core._compute_applied(core.state)
        self.assertLess(t, 0)
        self.assertEqual(r, -18)  # ×1

    def test_clamps_to_pm_75(self):
        core = self._hold_core(roll=80, thr_pd=-20, float_thr=0)
        r, _p, t = core._compute_applied(core.state)
        self.assertLess(t, 0)
        self.assertEqual(r, 75)  # 80 ×1 → clamp ±75

    def test_no_boost_when_thr_non_negative(self):
        core = self._hold_core(roll=14, thr_pd=5, float_thr=0)
        r, _p, t = core._compute_applied(core.state)
        self.assertGreaterEqual(t, 0)
        self.assertEqual(r, 14)

    def test_decision_info_roll_is_post_thr_cut_path(self):
        core = self._hold_core(roll=-18, thr_pd=-10, float_thr=0)
        d = core._decision(core.state, 1.0)
        self.assertEqual(d.req_roll, -18)
        self.assertEqual(float(d.info.get("roll")), -18.0)


if __name__ == "__main__":
    unittest.main()
