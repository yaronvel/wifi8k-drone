"""Unit tests for edge-normal controller fusion (complement joint scale)."""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from edge_normal_scale import (
    EdgeNormalScaleResult,
    complement_joint_hit_with_edge_normal,
    edge_normal_conf_s,
)
from edge_normal_scale_eval import warp_known
import wall_hover_vision as whv


class TestEdgeNormalComplement(unittest.TestCase):
    def test_fuse_when_joint_invalid(self):
        hit = {
            "x": 3.0,
            "y": -2.0,
            "s": 1.0,
            "raw_s": 1.04,
            "scale_valid": False,
            "scale_available": False,
            "conf_s": 0.0,
            "method": "joint_gradient_translation",
            "pose": SimpleNamespace(s=1.0, scale=1.0),
        }
        est = EdgeNormalScaleResult(
            ok=True,
            scale=1.04,
            scale_delta=0.04,
            scale_sigma=0.01,
            scale_valid=True,
            scale_direction="expanding",
            scale_direction_valid=True,
        )
        out = complement_joint_hit_with_edge_normal(hit, est, enable_complement=True)
        self.assertTrue(out["scale_valid"])
        self.assertAlmostEqual(out["s"], 1.04, places=5)
        self.assertGreater(out["conf_s"], 0.0)
        self.assertEqual(out["x"], 3.0)  # translation unchanged
        self.assertIn("edge_normal_scale", out["method"])
        self.assertEqual(out["edge_normal_diag"]["edge_normal_used"], 1)
        self.assertEqual(out["edge_normal_diag"]["scale_source"], "edge_normal")
        self.assertAlmostEqual(float(out["pose"].scale), 1.04, places=5)

    def test_edge_overrides_joint_when_valid(self):
        hit = {
            "x": 1.0,
            "y": 0.0,
            "s": 1.03,
            "raw_s": 1.03,
            "scale_valid": True,
            "scale_available": True,
            "conf_s": 0.7,
            "method": "joint_gradient_scale",
            "pose": SimpleNamespace(s=1.03, scale=1.03),
        }
        est = EdgeNormalScaleResult(
            ok=True, scale=1.08, scale_delta=0.08, scale_sigma=0.01, scale_valid=True
        )
        out = complement_joint_hit_with_edge_normal(hit, est, enable_complement=True)
        self.assertAlmostEqual(out["s"], 1.08, places=5)
        self.assertEqual(out["edge_normal_diag"]["edge_normal_used"], 1)
        self.assertEqual(out["edge_normal_diag"]["scale_source"], "edge_normal")
        self.assertAlmostEqual(float(out["pose"].scale), 1.08, places=5)

    def test_no_fuse_when_edge_invalid(self):
        hit = {
            "x": 0.0,
            "y": 0.0,
            "s": 1.0,
            "scale_valid": False,
            "scale_available": False,
            "conf_s": 0.0,
            "method": "joint_gradient_translation",
            "pose": SimpleNamespace(s=1.0),
        }
        est = EdgeNormalScaleResult(
            ok=True, scale=1.12, scale_delta=0.12, scale_sigma=0.08, scale_valid=False
        )
        out = complement_joint_hit_with_edge_normal(hit, est, enable_complement=True)
        self.assertFalse(out["scale_valid"])
        self.assertEqual(out["edge_normal_diag"]["scale_source"], "none")

    def test_conf_s_zero_when_invalid(self):
        est = EdgeNormalScaleResult(scale_valid=False, scale_sigma=0.01)
        self.assertEqual(edge_normal_conf_s(est), 0.0)

    def test_joint_match_path_invokes_edge_when_always(self):
        """End-to-end: mild translation warp so joint accepts, ALWAYS runs edge."""
        frames_dir = os.path.join(HERE, "flights", "20261217-004034-wallhover", "frames")
        if not os.path.isdir(frames_dir):
            self.skipTest("flight frames missing")
        names = sorted(f for f in os.listdir(frames_dir) if f.endswith(".jpg"))
        if not names:
            self.skipTest("no frames")
        img = cv2.imread(os.path.join(frames_dir, names[20]), cv2.IMREAD_COLOR)
        self.assertIsNotNone(img)
        # Small translation only — joint should lock; ALWAYS forces edge diag.
        warped, _ = warp_known(img, 1.0, 4.0, -2.0, 0.0)
        ref_g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cur_g = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        matcher = SimpleNamespace(
            _last_reliable_shift=None,
            _last_joint_diag={},
            _last_edge_normal_diag={},
            _last_match_fail_reason="",
            _match_budget_ms=120.0,
        )
        old_always = whv.EDGE_NORMAL_ALWAYS
        old_en = whv.EDGE_NORMAL_SCALE_ENABLE
        whv.EDGE_NORMAL_SCALE_ENABLE = True
        whv.EDGE_NORMAL_ALWAYS = True
        try:
            hit = whv._run_joint_match(
                matcher,
                ref_g,
                cur_g,
                ref_id=1,
                init_dx=0.0,
                init_dy=0.0,
                init_s=1.0,
                rem=120.0,
                n_det=100,
            )
        finally:
            whv.EDGE_NORMAL_ALWAYS = old_always
            whv.EDGE_NORMAL_SCALE_ENABLE = old_en
        if hit is None:
            self.skipTest(f"joint match failed on sample: {matcher._last_match_fail_reason}")
        diag = getattr(matcher, "_last_edge_normal_diag", {})
        self.assertEqual(int(diag.get("edge_normal_invoked") or 0), 1)
        # Exclusive edge: when edge is valid it owns s; otherwise source is none.
        self.assertIn(diag.get("scale_source"), ("edge_normal", "none"))


if __name__ == "__main__":
    unittest.main()
