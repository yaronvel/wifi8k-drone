"""When conf_s drops to 0, keep last scale-trusted pitch until conf_s recovers."""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from wall_hover import WallHoverControl
from wall_hover_core import FlightConfig, FlightCore, FlightState


def _meas(*, x=0.0, y=0.0, s=1.0, conf_s=1.0, capture_t=1.0, frame_id=1):
    return SimpleNamespace(
        x=float(x),
        y=float(y),
        s=float(s),
        conf_x=1.0,
        conf_y=1.0,
        conf_s=float(conf_s),
        capture_t=float(capture_t),
        frame_id=int(frame_id),
        n=20,
    )


class PitchHoldNoScaleTests(unittest.TestCase):
    def _core(self):
        cfg = FlightConfig(want_fly=True)
        core = FlightCore(WallHoverControl(pitch_bias=0, trim=(0.0, 0.0, 0.0)), cfg)
        core.begin(0.0)
        st = core.state
        st.armed = True
        st.post_arm_ok = True
        st.initial_climb_started = True
        st.lifted = True
        st.ignore_y = False
        st.y_baseline = 0.0
        return core

    def test_holds_pitch_while_conf_s_zero(self):
        core = self._core()
        st = core.state
        # Far / opening → strong positive pitch with trusted scale.
        m0 = _meas(s=0.88, conf_s=0.95, capture_t=1.0, frame_id=10)
        core._update_obs(st, m0)
        core._apply_pd(st, core.cfg, m0, now=1.0)
        pitch_trusted = int(st.cmd_pitch)
        self.assertGreater(pitch_trusted, 20)
        self.assertEqual(st.last_scale_pitch, pitch_trusted)

        # Edge-normal fail: conf_s=0, synthetic s=1 would otherwise flip pitch.
        m1 = _meas(s=1.0, conf_s=0.0, capture_t=1.08, frame_id=11)
        core._update_obs(st, m1)
        core._apply_pd(st, core.cfg, m1, now=1.08)
        self.assertEqual(int(st.cmd_pitch), pitch_trusted)
        self.assertEqual(float(st.cmd_info.get("pitch_held_no_scale", 0)), 1.0)

        # Recovered scale may change pitch again.
        m2 = _meas(s=1.05, conf_s=0.9, capture_t=1.16, frame_id=12)
        core._update_obs(st, m2)
        core._apply_pd(st, core.cfg, m2, now=1.16)
        self.assertEqual(float(st.cmd_info.get("pitch_held_no_scale", 0)), 0.0)
        self.assertLess(int(st.cmd_pitch), pitch_trusted)


if __name__ == "__main__":
    unittest.main()
