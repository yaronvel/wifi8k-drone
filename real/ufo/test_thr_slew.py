"""In HOLD, throttle may change by at most MAX_THR_CHANGE per camera frame."""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from wall_hover_core import THR_SLEW_PER_DECISION, FlightConfig, FlightCore, Phase, _max_thr_change


class _NullCtrl:
    pitch_bias = 0
    limit = 30

    def reset_motion(self):
        pass


class ThrSlewTests(unittest.TestCase):
    def setUp(self):
        self._old_max = os.environ.get("MAX_THR_CHANGE")
        os.environ.pop("MAX_THR_CHANGE", None)

    def tearDown(self):
        if self._old_max is None:
            os.environ.pop("MAX_THR_CHANGE", None)
        else:
            os.environ["MAX_THR_CHANGE"] = self._old_max

    def _core(self, *, thr_pd: int = 0):
        cfg = FlightConfig(
            want_fly=True,
            float_thr=12,
            thr_min_after_takeoff=-40,
            thr_max_after_takeoff=40,
            att_thr_boost_max=0,
        )
        core = FlightCore(_NullCtrl(), cfg)
        core.begin(0.0)
        st = core.state
        st.armed = True
        st.post_arm_ok = True
        st.initial_climb_started = True
        st.cmd_fresh = True
        st.local_tracking_active = True
        st.hover_thr = cfg.float_thr
        st.phase = Phase.HOLD
        st.cmd_roll = 0
        st.cmd_pitch = 0
        st.cmd_thr_pd = int(thr_pd)
        st.cmd_thr_att = 0
        st.cmd_info = {"alt_cut_allow": 1.0}
        return core

    def test_first_decision_is_not_slewed(self):
        core = self._core(thr_pd=-40)
        d = core._decision(core.state, 1.0)
        self.assertEqual(d.req_thr, -28)  # 12 - 40
        self.assertEqual(core.state.last_decision_thr, -28)

    def test_later_decision_limits_drop_and_rise(self):
        core = self._core(thr_pd=0)
        first = core._decision(core.state, 1.0)
        self.assertEqual(first.req_thr, 12)

        core.state.cmd_thr_pd = -40
        down = core._decision(core.state, 1.02)
        self.assertEqual(down.req_thr, 12 - THR_SLEW_PER_DECISION)
        self.assertEqual(down.stick_bytes[2], 128 + down.req_thr)
        self.assertEqual(float(down.info["thr_final"]), float(down.req_thr))
        self.assertEqual(core.state.held_thr, down.req_thr)

        core.state.cmd_thr_pd = 40
        up = core._decision(core.state, 1.04)
        self.assertEqual(up.req_thr, down.req_thr + THR_SLEW_PER_DECISION)

    def test_step_of_twenty_is_allowed(self):
        core = self._core(thr_pd=0)
        core._decision(core.state, 1.0)
        core.state.cmd_thr_pd = -THR_SLEW_PER_DECISION
        d = core._decision(core.state, 1.02)
        self.assertEqual(d.req_thr, 12 - THR_SLEW_PER_DECISION)

    def test_arming_sequence_is_not_slewed(self):
        core = self._core()
        st = core.state
        st.phase = Phase.ARMING
        st.arm_i = 0
        st.last_decision_thr = 0
        low = core._decision(st, 0.1)
        self.assertEqual(low.req_thr, -128)
        st.arm_i = 1
        high = core._decision(st, 1.1)
        self.assertEqual(high.req_thr, 127)

    def test_outside_hold_thr_can_jump(self):
        core = self._core(thr_pd=0)
        core.state.phase = Phase.STOP_CLIMB
        first = core._decision(core.state, 1.0)
        self.assertEqual(first.req_thr, 12)
        core.state.cmd_thr_pd = -40
        jumped = core._decision(core.state, 1.02)
        self.assertEqual(jumped.req_thr, -28)

    def test_hold_entry_slews_from_previous_throttle(self):
        core = self._core(thr_pd=0)
        core.state.phase = Phase.STOP_CLIMB
        before = core._decision(core.state, 1.0)
        self.assertEqual(before.req_thr, 12)
        core.state.phase = Phase.HOLD
        core.state.cmd_thr_pd = -40
        entered = core._decision(core.state, 1.02)
        self.assertEqual(entered.req_thr, 12 - THR_SLEW_PER_DECISION)

    def test_env_sets_absolute_frame_limit(self):
        os.environ["MAX_THR_CHANGE"] = "5"
        self.assertEqual(_max_thr_change(), 5)
        core = self._core(thr_pd=0)
        core.state.last_meas_frame_id = 10
        first = core._decision(core.state, 1.0)
        self.assertEqual(first.req_thr, 12)

        core.state.last_meas_frame_id = 11
        core.state.cmd_thr_pd = -40
        down = core._decision(core.state, 1.02)
        self.assertEqual(down.req_thr, 7)

        # Same camera frame: stay inside the window opened from the previous frame.
        core.state.cmd_thr_pd = 40
        same = core._decision(core.state, 1.04)
        self.assertEqual(same.req_thr, 17)

        core.state.last_meas_frame_id = 12
        nxt = core._decision(core.state, 1.06)
        self.assertEqual(nxt.req_thr, 22)

    def test_invalid_env_keeps_default(self):
        os.environ["MAX_THR_CHANGE"] = "nope"
        self.assertEqual(_max_thr_change(), THR_SLEW_PER_DECISION)
        os.environ["MAX_THR_CHANGE"] = "-3"
        self.assertEqual(_max_thr_change(), THR_SLEW_PER_DECISION)


if __name__ == "__main__":
    unittest.main()
