"""Outside takeoff: thr in [-40, 40]; >= float when attitude busy unless alt_cut_allow."""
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
    limit = 30

    def reset_motion(self):
        pass


class PostTakeoffThrGuardTests(unittest.TestCase):
    def _core(self):
        cfg = FlightConfig(
            want_fly=True, float_thr=12, thr_min_after_takeoff=-40, thr_max_after_takeoff=40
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
        st.phase = Phase.DEGRADED_HOVER
        st.cmd_roll = -1
        st.cmd_pitch = -44
        st.cmd_thr_pd = -55
        st.cmd_thr_att = 8
        st.cmd_info = {"alt_cut_allow": 0.0}
        return core

    def test_attitude_blocks_cut_without_allow(self):
        core = self._core()
        _r, _p, thr = core._compute_applied(core.state)
        # base 12 + alt -55 + att 8 = -35, but attitude + no allow → float floor
        self.assertEqual(thr, 12)

    def test_allow_keeps_cut_but_not_below_min(self):
        core = self._core()
        st = core.state
        st.cmd_info = {"alt_cut_allow": 1.0}
        st.cmd_thr_pd = -155
        st.cmd_thr_att = 3
        _r, _p, thr = core._compute_applied(st)
        # 12 - 155 + 3 = -140 → clamp min -40
        self.assertEqual(thr, -40)

    def test_idle_attitude_can_cut_above_min(self):
        core = self._core()
        st = core.state
        st.cmd_roll = 0
        st.cmd_pitch = 0
        st.cmd_thr_pd = -30
        st.cmd_thr_att = 0
        st.cmd_info = {"alt_cut_allow": 0.0}
        _r, _p, thr = core._compute_applied(st)
        self.assertEqual(thr, -18)  # 12 - 30

    def test_stick_hold_blocks_frozen_allow_cut_under_attitude(self):
        """While sticks held, frozen alt_cut_allow=1 must not keep thr below float."""
        core = self._core()
        st = core.state
        st.sticks_hold_active = True
        st.sticks_hold_reason = "no_usable_absolute_or_relative"
        st.held_roll = -1
        st.held_pitch = -44
        st.held_thr = -36  # last allow=1 cut (decisions 197–204 style)
        st.cmd_info = {"alt_cut_allow": 1.0}
        _r, _p, thr = core._compute_applied(st)
        self.assertEqual(thr, 12)  # float floor — attitude priority while held

    def test_current_eq_ref_hold_keeps_altitude_cut(self):
        """Scale-loss rekey holds roll/pitch, but y is unchanged so the cut stays."""
        core = self._core()
        st = core.state
        st.sticks_hold_active = True
        st.sticks_hold_reason = "current_eq_ref"
        st.held_roll = -1
        st.held_pitch = -44
        st.held_thr = -36
        st.cmd_thr_pd = -55
        st.cmd_thr_att = 8
        st.cmd_info = {"alt_cut_allow": 1.0}
        _r, _p, thr = core._compute_applied(st)
        self.assertEqual(thr, -36)
        core._enter_sticks_hold(st, "current_eq_ref")
        self.assertEqual(st.cmd_thr_pd, -55)
        self.assertEqual(st.cmd_thr_att, 8)

    def test_stick_hold_still_clamps_hard_min_when_attitude_idle(self):
        core = self._core()
        st = core.state
        st.sticks_hold_active = True
        st.sticks_hold_reason = "no_usable_absolute_or_relative"
        st.held_roll = 0
        st.held_pitch = 0
        st.held_thr = -127
        st.cmd_info = {"alt_cut_allow": 1.0}
        _r, _p, thr = core._compute_applied(st)
        self.assertEqual(thr, -40)

    def test_positive_thr_capped_at_max(self):
        core = self._core()
        st = core.state
        st.cmd_roll = 0
        st.cmd_pitch = 0
        st.cmd_thr_pd = 80
        st.cmd_thr_att = 18
        st.cmd_info = {"alt_cut_allow": 0.0}
        _r, _p, thr = core._compute_applied(st)
        # base 12 + 80 + 18 = 110 → cap at 40
        self.assertEqual(thr, 40)


if __name__ == "__main__":
    unittest.main()
