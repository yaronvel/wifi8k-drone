"""Same-direction competitors keep dx/dy confidence (scale analogue)."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import joint_gradient_match as jgm


class TestSameDirAxisConfidence(unittest.TestCase):
    def _prof_conf(self, prof, idx, axis_vals, origin=0.0, margin_need=0.025):
        excl = max(1, int(jgm.JOINT_SECOND_PEAK_EXCLUSION))
        best = float(prof[idx])
        m = prof.copy()
        a = max(0, idx - excl)
        b = min(prof.size, idx + excl + 1)
        m[a:b] = -np.inf
        sec_idx = int(np.nanargmax(m)) if np.isfinite(m).any() else -1
        sec = float(m[sec_idx]) if sec_idx >= 0 else -1.0
        margin = best - sec
        w = float(axis_vals[idx]) - float(origin)
        c = float(axis_vals[sec_idx]) - float(origin)
        same_dir = (w * c > 0.0) or abs(w) < 2.0 or abs(c) < 2.0
        margin_term = 1.0 if same_dir else min(1.0, margin / max(1e-6, margin_need * 2))
        conf = float(
            np.clip(
                0.5 * margin_term
                + 0.3 * 0.0
                + 0.2 * min(1.0, max(0.0, best) / 0.2),
                0.0,
                1.0,
            )
        )
        sharp_ok = best >= jgm.JOINT_MIN_SCORE * 0.8
        if same_dir:
            return conf, sharp_ok, same_dir, margin
        return conf, (margin >= margin_need and sharp_ok), same_dir, margin

    def test_same_direction_keeps_high_confidence(self):
        # Wide grid so JOINT_SECOND_PEAK_EXCLUSION=4 leaves a same-side runner-up.
        axis = np.linspace(-40.0, 40.0, 41)
        prof = np.full(axis.shape, 0.05, dtype=np.float64)
        wi = int(np.argmin(np.abs(axis - 12.0)))
        ci = int(np.argmin(np.abs(axis - 36.0)))
        prof[wi] = 0.22
        prof[ci] = 0.205
        conf, ok, same_dir, margin = self._prof_conf(prof, wi, axis)
        self.assertTrue(same_dir)
        self.assertLess(margin, 0.025)
        self.assertTrue(ok)
        self.assertGreaterEqual(conf, 0.5)

    def test_opposing_direction_lowers_confidence(self):
        axis = np.linspace(-40.0, 40.0, 41)
        prof = np.full(axis.shape, 0.05, dtype=np.float64)
        wi = int(np.argmin(np.abs(axis - 12.0)))
        ci = int(np.argmin(np.abs(axis - (-36.0))))
        prof[wi] = 0.22
        prof[ci] = 0.205
        conf, ok, same_dir, margin = self._prof_conf(prof, wi, axis)
        self.assertFalse(same_dir)
        self.assertLess(margin, 0.025)
        self.assertFalse(ok)
        self.assertLess(conf, 0.5)


if __name__ == "__main__":
    unittest.main()
