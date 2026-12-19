"""ROLL_FACTOR and PITCH_FACTOR scale every newly decided roll and pitch."""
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


class RollPitchFactorTests(unittest.TestCase):
    def setUp(self):
        self._old_roll = os.environ.get("ROLL_FACTOR")
        self._old_pitch = os.environ.get("PITCH_FACTOR")

    def tearDown(self):
        if self._old_roll is None:
            os.environ.pop("ROLL_FACTOR", None)
        else:
            os.environ["ROLL_FACTOR"] = self._old_roll
        if self._old_pitch is None:
            os.environ.pop("PITCH_FACTOR", None)
        else:
            os.environ["PITCH_FACTOR"] = self._old_pitch

    def _core(self, *, roll: int, pitch: int):
        cfg = FlightConfig(
            want_fly=True,
            float_thr=0,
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
        st.hover_thr = 0
        st.phase = Phase.HOLD
        st.cmd_roll = int(roll)
        st.cmd_pitch = int(pitch)
        st.cmd_thr_pd = 0
        st.cmd_thr_att = 0
        st.cmd_info = {"alt_cut_allow": 1.0, "roll": float(roll), "pitch": float(pitch)}
        return core

    def test_default_factors_leave_decision_unchanged(self):
        os.environ.pop("ROLL_FACTOR", None)
        os.environ.pop("PITCH_FACTOR", None)
        core = self._core(roll=10, pitch=-20)
        d = core._decision(core.state, 1.0)
        self.assertEqual(d.req_roll, 10)
        self.assertEqual(d.req_pitch, -20)

    def test_factors_scale_roll_and_pitch(self):
        os.environ["ROLL_FACTOR"] = "0.5"
        os.environ["PITCH_FACTOR"] = "1.5"
        core = self._core(roll=10, pitch=-20)
        d = core._decision(core.state, 1.0)
        self.assertEqual(d.req_roll, 5)
        self.assertEqual(d.req_pitch, -30)
        self.assertEqual(d.stick_bytes[0], 128 + 5)
        self.assertEqual(d.stick_bytes[1], 128 - 30)
        self.assertEqual(float(d.info["roll_factor"]), 0.5)
        self.assertEqual(float(d.info["pitch_factor"]), 1.5)

    def test_hold_does_not_scale_twice(self):
        os.environ["ROLL_FACTOR"] = "2"
        os.environ["PITCH_FACTOR"] = "0.5"
        core = self._core(roll=8, pitch=-10)
        first = core._decision(core.state, 1.0)
        self.assertEqual(first.req_roll, 16)
        self.assertEqual(first.req_pitch, -5)
        core.state.sticks_hold_active = True
        core.state.held_roll = first.req_roll
        core.state.held_pitch = first.req_pitch
        core.state.held_thr = first.req_thr
        core.state.cmd_roll = 0
        core.state.cmd_pitch = 0
        held = core._decision(core.state, 1.1)
        self.assertEqual(held.req_roll, 16)
        self.assertEqual(held.req_pitch, -5)

    def test_non_positive_factor_keeps_default(self):
        os.environ["ROLL_FACTOR"] = "0"
        os.environ["PITCH_FACTOR"] = "-1.2"
        core = self._core(roll=12, pitch=8)
        d = core._decision(core.state, 1.0)
        self.assertEqual(d.req_roll, 12)
        self.assertEqual(d.req_pitch, 8)


if __name__ == "__main__":
    unittest.main()
