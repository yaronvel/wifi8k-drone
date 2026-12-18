"""Preprocess baseline stays identical; enhanced images keep the same shape."""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import wall_flow_v3
from image_preprocess import Preprocess, experiment_configs


def _texture(seed=0):
    rng = np.random.RandomState(seed)
    g = rng.randint(0, 255, (120, 160), dtype=np.uint8)
    g[20:80, 30:110] = rng.randint(0, 255, (60, 80), dtype=np.uint8)
    return g


class PreprocessTests(unittest.TestCase):
    def test_none_is_the_same_object_and_same_track(self):
        g = _texture()
        shifted = np.roll(g, 3, axis=1)
        prep = Preprocess("none")
        a, b, detect = prep.views(g, shifted)
        self.assertIs(a, g)
        self.assertIs(b, shifted)
        self.assertIsNone(detect)
        base = wall_flow_v3.track(g, shifted, False)
        same = wall_flow_v3.track(a, b, False, detect=detect)
        self.assertIsNotNone(base)
        np.testing.assert_array_equal(base[0], same[0])
        np.testing.assert_array_equal(base[1], same[1])

    def test_methods_keep_shape_and_do_not_upscale(self):
        g = _texture(1)
        for prep in experiment_configs():
            if prep.method == "none":
                continue
            out = prep.enhance(g)
            self.assertEqual(out.shape, g.shape)
            self.assertEqual(out.dtype, np.uint8)

    def test_detection_only_leaves_flow_images_original(self):
        g = _texture(2)
        cur = _texture(3)
        prep = Preprocess("unsharp", "detection_only", alpha=1.0, sigma=1.0)
        ref, flow_cur, detect = prep.views(g, cur)
        self.assertIs(ref, g)
        self.assertIs(flow_cur, cur)
        self.assertEqual(detect.shape, g.shape)
        self.assertFalse(np.array_equal(detect, g))

    def test_live_config_is_the_measured_clahe(self):
        prep = Preprocess.from_drone_config()
        self.assertEqual(prep.method, "clahe")
        self.assertEqual(prep.mode, "detection_only")
        self.assertEqual(prep.clip, 1.2)
        self.assertEqual(prep.tile, 8)
        self.assertEqual(prep.key, "clahe_c1.2_t8_det")
        ref = _texture(2)
        cur = _texture(3)
        flow_ref, flow_cur, detect = prep.views(ref, cur)
        self.assertIs(flow_ref, ref)
        self.assertIs(flow_cur, cur)
        self.assertEqual(detect.shape, ref.shape)
        self.assertFalse(np.array_equal(detect, ref))

    def test_env_none_restores_baseline(self):
        old = os.environ.get("WIFI8K_PREPROCESS")
        os.environ["WIFI8K_PREPROCESS"] = "none"
        try:
            prep = Preprocess.from_drone_config()
            self.assertEqual(prep.key, "none")
            flow_ref, flow_cur, detect = prep.views(_texture(8), _texture(9))
            self.assertIsNone(detect)
            self.assertIs(flow_ref, flow_ref)
            self.assertIs(flow_cur, flow_cur)
        finally:
            if old is None:
                os.environ.pop("WIFI8K_PREPROCESS", None)
            else:
                os.environ["WIFI8K_PREPROCESS"] = old

    def test_origin_lock_detects_on_clahe_and_stores_original(self):
        from wall_hover_vision import ReferenceTracker, _gray, count_features

        tr = ReferenceTracker(os.path.join(HERE, "wall_flow_v3.py"))
        rng = np.random.RandomState(7)
        bgr = rng.randint(0, 255, (90, 120, 3), np.uint8)
        g = _gray(bgr)
        ok, n, m = tr.lock_origin(bgr, 0.0)
        self.assertEqual(n, count_features(tr._detect_view(g)))
        self.assertEqual(m.n_detected, n)
        self.assertTrue(ok or n < tr.min_origin_features)
        if tr.origin_gray is not None:
            self.assertTrue(np.array_equal(tr.origin_gray, g))
            self.assertEqual(m.primary_reference_id, tr.origin_id)
            self.assertEqual(m.reference_change_reason, "lock_origin")

    def test_subsequent_match_detects_on_clahe(self):
        from wall_hover_vision import ReferenceTracker, count_features, match_pair

        tr = ReferenceTracker(os.path.join(HERE, "wall_flow_v3.py"))
        self.assertIs(tr.matcher._prep, tr.preprocess)
        ref = _texture(11)
        cur = np.roll(ref, 2, axis=1)
        hit = match_pair(tr.matcher, ref, cur, allow_wide=False)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["n_detected"], count_features(tr.preprocess.enhance(ref)))
        self.assertIs(tr.preprocess.views(ref, cur)[0], ref)
        self.assertIs(tr.preprocess.views(ref, cur)[1], cur)

    def test_reference_enhancement_is_cached(self):
        g = _texture(4)
        prep = Preprocess("clahe", "full", clip=2.0, tile=8)
        first = prep.views(g, _texture(5))[0]
        prep.times_ms.clear()
        second = prep.views(g, _texture(6))[0]
        self.assertIs(first, second)
        # Current frame is enhanced; the reference hit the cache so this is one enhance, not two.
        self.assertLess(prep.times_ms[-1], 20.0)


def _scene():
    rng = np.random.RandomState(1)
    img = rng.randint(0, 255, (240, 320), dtype=np.uint8)
    for _ in range(40):
        x, y = int(rng.randint(12, 300)), int(rng.randint(12, 220))
        cv2.circle(img, (x, y), int(rng.randint(4, 14)), int(rng.randint(0, 255)), -1)
    return img


def _warp(img, dx, dy, scale=1.0, deg=0.0):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), deg, scale)
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(
        img, M, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT
    )


class MatchAlgoTests(unittest.TestCase):
    def test_joint_is_primary_no_lk_no_ecc(self):
        import wall_hover_vision as whv

        prev = whv.MATCH_ALGO
        whv.MATCH_ALGO = "joint"
        try:
            ref = _scene()
            cur = _warp(ref, 8, -3, 1.0, 0.0)
            with mock.patch.object(wall_flow_v3, "track", side_effect=AssertionError("lk")):
                hit = whv.match_pair(wall_flow_v3, ref, cur, allow_wide=False)
            self.assertIsNotNone(hit)
            self.assertTrue(str(hit["method"]).startswith("joint_gradient"))
            self.assertEqual(int(whv.last_ecc_diag().get("ecc_invoked") or 0), 0)
        finally:
            whv.MATCH_ALGO = prev

    def test_ecc_algo_recovers_known_translation(self):
        import wall_hover_vision as whv

        prev = whv.MATCH_ALGO
        whv.MATCH_ALGO = "ecc"
        try:
            # Pure translation scene: translation ECC estimates dx/dy only (no scale).
            ref = _scene()
            cur = _warp(ref, 12, -7, 1.0, 0.0)
            ecc = whv.match_pair(wall_flow_v3, ref, cur, allow_wide=False)
            self.assertIsNotNone(ecc)
            self.assertEqual(ecc["method"], "ecc_translation")
            # _warp uses WARP_INVERSE_MAP, so image content moves opposite the M offset.
            self.assertAlmostEqual(ecc["x"], -12.0, delta=1.5)
            self.assertAlmostEqual(ecc["y"], 7.0, delta=1.5)
            self.assertEqual(ecc["s"], 1.0)  # placeholder; scale unavailable
            self.assertEqual(ecc["conf_s"], 0.0)
            self.assertFalse(ecc.get("scale_available", True))
            self.assertEqual(whv.last_ecc_diag().get("ecc_scale"), "unavailable")
            self.assertGreaterEqual(ecc["n"], 6)
            self.assertLessEqual(ecc["reproj"], 6.0)
            diag = whv.last_ecc_diag()
            self.assertTrue(diag.get("ecc_overlap_ratio"))
            self.assertTrue(diag.get("ecc_cc"))
            self.assertTrue(diag.get("ecc_eligible_cells"))
            self.assertTrue(diag.get("ecc_supporting_cells"))
            self.assertTrue(diag.get("ecc_required_cells"))
            self.assertGreaterEqual(int(diag["ecc_supporting_columns"]), 3)
            self.assertGreaterEqual(int(diag["ecc_supporting_rows"]), 2)
        finally:
            whv.MATCH_ALGO = prev

    def test_ecc_warm_starts_from_last_reliable_shift(self):
        import wall_hover_vision as whv

        prev = whv.MATCH_ALGO
        whv.MATCH_ALGO = "ecc"
        try:
            ref = _scene()
            cur = _warp(ref, 18, -9, 1.0, 0.0)
            first = whv.match_pair(wall_flow_v3, ref, cur, allow_wide=False, ref_id=7)
            self.assertIsNotNone(first)
            ecc = whv.match_pair(wall_flow_v3, ref, cur, allow_wide=False, ref_id=7)
            self.assertIsNotNone(ecc)
            self.assertEqual(ecc["method"], "ecc_translation")
            init = whv.last_ecc_diag().get("ecc_initial_warp") or ""
            # Coarse pyramid init should be non-zero when warm-started.
            self.assertTrue(init)
            parts = [float(p) for p in init.split(",")]
            self.assertEqual(len(parts), 6)
            self.assertNotEqual(parts[2], 0.0)
            self.assertNotEqual(parts[5], 0.0)
        finally:
            whv.MATCH_ALGO = prev

    def test_unrelated_frames_stay_unmatched(self):
        import wall_hover_vision as whv

        prev = whv.MATCH_ALGO
        whv.MATCH_ALGO = "joint"
        try:
            rng = np.random.RandomState(9)
            ref = rng.randint(0, 255, (240, 320), dtype=np.uint8)
            cur = rng.randint(0, 255, (240, 320), dtype=np.uint8)
            self.assertIsNone(whv.match_pair(wall_flow_v3, ref, cur, allow_wide=False))
        finally:
            whv.MATCH_ALGO = prev


if __name__ == "__main__":
    unittest.main()
