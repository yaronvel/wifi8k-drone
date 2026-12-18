"""Joint matcher in-plane rotation search (nuisance parameter)."""
from __future__ import annotations

import importlib
import unittest

import cv2
import numpy as np

import joint_gradient_match as jm


def _textured(h: int = 240, w: int = 320, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = (np.sin(xx / 7.0) + np.cos(yy / 9.0)) * 40.0 + 128.0
    noise = rng.randn(h, w) * 3.0
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def _warp(img: np.ndarray, *, dx: float = 0.0, dy: float = 0.0, rot_deg: float = 0.0, scale: float = 1.0) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D(((w - 1) * 0.5, (h - 1) * 0.5), float(rot_deg), float(scale))
    M[0, 2] += float(dx)
    M[1, 2] += float(dy)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class TestJointRotationSearch(unittest.TestCase):
    def setUp(self) -> None:
        importlib.reload(jm)
        jm._CACHE = jm.JointMatcherCache()

    def test_zero_candidate_restores_single_rotation_grid(self):
        jm.JOINT_ROTATION_CANDIDATES_DEG = (0.0,)
        ref = _textured()
        cur = _warp(ref, dx=5.0, dy=-4.0)
        r = jm.match_joint_gradients(ref, cur, ref_id=1, budget_ms=80.0)
        self.assertTrue(r.ok, r.rejection_reason)
        self.assertEqual(r.diag.get("joint_rotation_deg"), "0.000")
        self.assertEqual(r.diag.get("joint_rotation_score_gain"), "0.0000")
        self.assertAlmostEqual(float(r.x), 5.0, delta=1.5)
        self.assertAlmostEqual(float(r.y), -4.0, delta=1.5)

    def test_rotation_search_improves_score_on_rotated_frame(self):
        jm.JOINT_ROTATION_CANDIDATES_DEG = (-3.0, -1.5, 0.0, 1.5, 3.0)
        ref = _textured()
        cur = _warp(ref, dx=4.0, dy=-3.0, rot_deg=2.0)
        # Warm caches so the 40 ms live budget is representative.
        jm.match_joint_gradients(ref, cur, ref_id=7, budget_ms=200.0)
        r = jm.match_joint_gradients(ref, cur, ref_id=7, budget_ms=40.0)
        self.assertTrue(r.ok, r.rejection_reason)
        gain = float(r.diag.get("joint_rotation_score_gain") or 0.0)
        self.assertGreater(gain, 0.0)
        self.assertNotEqual(r.diag.get("joint_rotation_deg"), "0.000")
        # Zero-rotation comparison always recorded.
        self.assertTrue(r.diag.get("joint_zero_rotation_score"))
        self.assertTrue(r.diag.get("joint_zero_rotation_dx"))
        self.assertIn("joint_rotation_profile", r.diag)
        # Rotation never drives commands.
        self.assertFalse(r.rotation_valid)
        hit = jm.joint_result_to_hit(r, pose_cls=lambda x, y, s, th: (x, y, s, th))
        self.assertIsNotNone(hit)
        self.assertFalse(hit["rotation_valid"])

    def test_uncertain_rotation_does_not_invalidate_translation(self):
        jm.JOINT_ROTATION_CANDIDATES_DEG = (-3.0, -1.5, 0.0, 1.5, 3.0)
        ref = _textured()
        cur = _warp(ref, dx=6.0, dy=2.0)  # pure translation
        r = jm.match_joint_gradients(ref, cur, ref_id=3, budget_ms=80.0)
        self.assertTrue(r.ok, r.rejection_reason)
        self.assertTrue(r.translation_valid)
        self.assertEqual(r.diag.get("joint_rotation_deg"), "0.000")

    def test_incomplete_search_rejected(self):
        jm.JOINT_ROTATION_CANDIDATES_DEG = (-3.0, -1.5, 0.0, 1.5, 3.0)
        ref = _textured()
        cur = _warp(ref, dx=3.0, dy=1.0, rot_deg=-2.0)
        r = jm.match_joint_gradients(ref, cur, ref_id=9, budget_ms=1.0)
        self.assertFalse(r.ok)
        self.assertIn("timeout", r.rejection_reason)


if __name__ == "__main__":
    unittest.main()
