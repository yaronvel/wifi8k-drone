"""Competitive-interval quality classification + exclusive edge-normal scale."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import joint_gradient_match as jgm
from edge_normal_scale import EdgeNormalScaleResult, complement_joint_hit_with_edge_normal


class TestClassifySignedInterval(unittest.TestCase):
    def test_bounded_positive(self):
        out = jgm._classify_signed_interval(
            lo=14.0,
            hi=20.0,
            width=6.0,
            precise=False,
            truncated=False,
            global_ok=True,
            dir_margin=0.02,
            deadband=3.0,
            max_bounded_width=10.0,
            search_lo=-24.0,
            search_hi=24.0,
            pos_score=0.43,
            neg_score=0.20,
            sta_score=0.22,
            unknown_prefix="dy",
        )
        self.assertEqual(out["quality"], jgm.QUALITY_BOUNDED)
        self.assertEqual(out["direction"], "positive")
        self.assertEqual(out["conservative"], 14.0)

    def test_bounded_negative(self):
        out = jgm._classify_signed_interval(
            lo=-20.0,
            hi=-12.0,
            width=8.0,
            precise=False,
            truncated=False,
            global_ok=True,
            dir_margin=0.02,
            deadband=3.0,
            max_bounded_width=10.0,
            search_lo=-24.0,
            search_hi=24.0,
            pos_score=0.10,
            neg_score=0.40,
            sta_score=0.15,
            unknown_prefix="dy",
        )
        self.assertEqual(out["quality"], jgm.QUALITY_BOUNDED)
        self.assertEqual(out["direction"], "negative")
        self.assertEqual(out["conservative"], -12.0)

    def test_bounded_stationary(self):
        out = jgm._classify_signed_interval(
            lo=-2.0,
            hi=3.0,
            width=5.0,
            precise=False,
            truncated=False,
            global_ok=True,
            dir_margin=0.02,
            deadband=3.0,
            max_bounded_width=10.0,
            search_lo=-24.0,
            search_hi=24.0,
            pos_score=0.20,
            neg_score=0.20,
            sta_score=0.45,
            unknown_prefix="dx",
        )
        self.assertEqual(out["quality"], jgm.QUALITY_BOUNDED)
        self.assertEqual(out["direction"], "stationary")
        self.assertEqual(out["conservative"], 0.0)

    def test_direction_only_wide(self):
        out = jgm._classify_signed_interval(
            lo=5.0,
            hi=23.0,
            width=18.0,
            precise=False,
            truncated=False,
            global_ok=True,
            dir_margin=0.02,
            deadband=3.0,
            max_bounded_width=10.0,
            search_lo=-24.0,
            search_hi=24.0,
            pos_score=0.43,
            neg_score=0.20,
            sta_score=0.22,
            unknown_prefix="dy",
        )
        self.assertEqual(out["quality"], jgm.QUALITY_DIRECTION_ONLY)
        self.assertEqual(out["direction"], "positive")

    def test_unknown_crosses_deadband(self):
        out = jgm._classify_signed_interval(
            lo=-15.0,
            hi=12.0,
            width=27.0,
            precise=False,
            truncated=False,
            global_ok=True,
            dir_margin=0.02,
            deadband=3.0,
            max_bounded_width=10.0,
            search_lo=-24.0,
            search_hi=24.0,
            pos_score=0.40,
            neg_score=0.39,
            sta_score=0.38,
            unknown_prefix="dy",
        )
        self.assertEqual(out["quality"], jgm.QUALITY_UNKNOWN)
        self.assertIn("overlaps_deadband", out["unknown_reason"])

    def test_truncated_not_bounded(self):
        out = jgm._classify_signed_interval(
            lo=14.0,
            hi=24.0,
            width=10.0,
            precise=False,
            truncated=True,
            global_ok=True,
            dir_margin=0.02,
            deadband=3.0,
            max_bounded_width=10.0,
            search_lo=10.0,
            search_hi=24.0,
            pos_score=0.43,
            neg_score=float("-inf"),
            sta_score=float("-inf"),
            unknown_prefix="dy",
        )
        # Warm-start window excludes stationary → no artificial direction / not BOUNDED.
        self.assertEqual(out["quality"], jgm.QUALITY_UNKNOWN)
        self.assertIn("truncated", out["unknown_reason"])

    def test_precise_preserved(self):
        out = jgm._classify_signed_interval(
            lo=14.0,
            hi=20.0,
            width=6.0,
            precise=True,
            truncated=False,
            global_ok=True,
            dir_margin=0.02,
            deadband=3.0,
            max_bounded_width=10.0,
            search_lo=-24.0,
            search_hi=24.0,
            pos_score=0.5,
            neg_score=0.1,
            sta_score=0.1,
            unknown_prefix="dy",
        )
        self.assertEqual(out["quality"], jgm.QUALITY_PRECISE)

    def test_global_fail_blocks(self):
        out = jgm._classify_signed_interval(
            lo=14.0,
            hi=20.0,
            width=6.0,
            precise=False,
            truncated=False,
            global_ok=False,
            dir_margin=0.02,
            deadband=3.0,
            max_bounded_width=10.0,
            search_lo=-24.0,
            search_hi=24.0,
            pos_score=0.43,
            neg_score=0.1,
            sta_score=0.1,
            unknown_prefix="dy",
        )
        self.assertEqual(out["quality"], jgm.QUALITY_UNKNOWN)
        self.assertIn("global_failed", out["unknown_reason"])


class TestCompetitiveVolume(unittest.TestCase):
    def test_interval_from_two_peaks(self):
        # Shape: (n_rot, n_sc, Ny, Nx)
        dx = np.array([-2.0, 0.0, 3.0, 6.0])
        dy = np.array([0.0, 14.0, 19.0, 24.0])
        scales = [0.97, 1.00, 1.03]
        rots = [0.0]
        vol = np.full((1, 3, 4, 4), np.nan, dtype=np.float64)
        # Best: dx=0.0 idx1? use dx≈0 at idx1=0.0? winner at dx=0 (idx1), dy=19 (idx2), s=1.03
        # Actually example: dx=0.21≈0, dy=18.93≈19, s=1.03
        vol[0, 2, 2, 1] = 0.4293
        # Competitor: dx=3, dy=14, s=1.00
        vol[0, 1, 1, 2] = 0.4253
        # Fill a few lower scores
        vol[0, 1, 0, 1] = 0.30
        out = jgm._estimate_competitive_intervals(
            vol,
            dx_vals=dx,
            dy_vals=dy,
            scales=scales,
            rots_deg=rots,
            best_score=0.4293,
            dx_precise=False,
            dy_precise=False,
            scale_precise=False,
            global_ok=True,
            winner_dx=0.0,
            winner_dy=19.0,
            winner_scale=1.03,
        )
        self.assertGreaterEqual(int(out["joint_competitive_count"]), 2)
        self.assertEqual(out["joint_dy_quality"], jgm.QUALITY_BOUNDED)
        self.assertEqual(out["joint_dy_direction"], "positive")
        self.assertAlmostEqual(float(out["joint_dy_conservative"]), 14.0, places=3)
        # Scale spans 1.00..1.03 → width 0.03 ≤ 0.04 and entirely expanding side of deadband?
        # [1.00, 1.03] overlaps stationary deadband [0.99,1.01] → UNKNOWN for scale.
        self.assertIn(out["joint_scale_quality"], (jgm.QUALITY_UNKNOWN, jgm.QUALITY_BOUNDED))


class TestExclusiveEdgeScale(unittest.TestCase):
    def test_no_joint_scale_fallback(self):
        hit = {
            "x": 1.0,
            "y": 2.0,
            "s": 1.05,
            "raw_s": 1.05,
            "scale_valid": True,
            "scale_available": True,
            "conf_s": 0.8,
            "method": "joint_gradient_scale",
            "pose": type("P", (), {"s": 1.05})(),
        }
        est = EdgeNormalScaleResult(
            scale=1.02,
            scale_valid=False,
            scale_observable=True,
            scale_rejection_reason="too_noisy",
        )
        out = complement_joint_hit_with_edge_normal(hit, est, enable_complement=True)
        self.assertFalse(out["scale_valid"])
        self.assertEqual(out["conf_s"], 0.0)
        self.assertEqual(out["s"], 1.0)
        self.assertEqual(out["edge_normal_diag"]["scale_source"], "none")

    def test_edge_wins_when_valid(self):
        hit = {
            "x": 1.0,
            "y": 2.0,
            "s": 1.0,
            "raw_s": 1.0,
            "scale_valid": False,
            "scale_available": False,
            "conf_s": 0.0,
            "method": "joint_gradient_translation",
            "pose": type("P", (), {"s": 1.0})(),
        }
        est = EdgeNormalScaleResult(
            scale=1.04,
            scale_valid=True,
            scale_observable=True,
            scale_sigma=0.005,
            n_inliers=40,
            effective_n=30.0,
            median_abs_residual=0.5,
        )
        out = complement_joint_hit_with_edge_normal(hit, est, enable_complement=True)
        self.assertTrue(out["scale_valid"])
        self.assertAlmostEqual(out["s"], 1.04)
        self.assertGreater(out["conf_s"], 0.0)
        self.assertEqual(out["edge_normal_diag"]["scale_source"], "edge_normal")
        self.assertIn("edge_normal", out["method"])


class TestConservativeHelper(unittest.TestCase):
    def test_values(self):
        self.assertEqual(jgm._conservative_from_interval(14, 20, 0), 14)
        self.assertEqual(jgm._conservative_from_interval(-20, -12, 0), -12)
        self.assertEqual(jgm._conservative_from_interval(-2, 3, 0), 0)
        self.assertAlmostEqual(jgm._conservative_from_interval(0.03, 0.06, 0), 0.03)


if __name__ == "__main__":
    unittest.main()
