"""Eligible alt_cut_allow is always True (no alternate allow/block)."""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from wall_hover import WallHoverControl


class AltCutAllowAlwaysTests(unittest.TestCase):
    def test_always_allows_on_eligible_steps(self):
        ctrl = WallHoverControl(trim=(0, 0, 0), ki=0.0)
        seq = []
        for i in range(8):
            _sticks, info = ctrl.step(
                x=50.0, y=100.0, s=1.2, dt=0.05, learn_trim=False, frame_id=200 + i
            )
            self.assertEqual(info["alt_cut_eligible"], 1.0)
            seq.append(int(info["alt_cut_allow"]))
            # Full cut: thr_alt stays at thr_alt_raw (no attenuation).
            self.assertAlmostEqual(info["thr_alt"], info["thr_alt_raw"], places=5)
        self.assertEqual(seq, [1, 1, 1, 1, 1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
