"""Photometric normalization and the no-op baseline."""
import os
import unittest

import numpy as np

from photometric import PhotoNorm
from recovery_match import Recovery, _accept
from wall_hover_vision import ReferenceTracker

HERE = os.path.dirname(os.path.abspath(__file__))
MATCHER = os.path.join(HERE, "wall_flow_v3.py")


class PhotometricTests(unittest.TestCase):
    def test_mean_shift_matches_reference_mean(self):
        ref = np.full((20, 20), 100, np.uint8)
        cur = np.full((20, 20), 140, np.uint8)
        out_ref, out_cur = PhotoNorm("mean_shift").correct(ref, cur)
        self.assertIs(out_ref, ref)
        self.assertEqual(int(out_cur.mean()), 100)
        self.assertIsNot(out_cur, cur)

    def test_low_contrast_does_not_stretch(self):
        ref = np.full((20, 20), 80, np.uint8)
        cur = np.full((20, 20), 40, np.uint8)
        _, out = PhotoNorm("mean_std").correct(ref, cur)
        self.assertLess(float(out.std()), 1.0)
        self.assertGreater(int(out.mean()), 70)

    def test_percentile_clamps_and_keeps_shape(self):
        rng = np.random.RandomState(0)
        ref = rng.randint(40, 180, (30, 40), np.uint8)
        cur = np.clip(ref.astype(np.int16) * 2 - 20, 0, 255).astype(np.uint8)
        _, out = PhotoNorm("robust_percentile", plo=10, phi=90).correct(ref, cur)
        self.assertEqual(out.shape, cur.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_flat_affine_falls_back(self):
        ref = np.full((24, 24), 90, np.uint8)
        cur = np.full((24, 24), 30, np.uint8)
        _, out = PhotoNorm("robust_affine").correct(ref, cur)
        self.assertTrue(np.array_equal(out, cur))
        self.assertTrue(PhotoNorm("robust_affine").correct(ref, cur)[1] is not None)

    def test_local_does_not_resize(self):
        rng = np.random.RandomState(1)
        ref = rng.randint(0, 255, (48, 64), np.uint8)
        cur = rng.randint(0, 255, (48, 64), np.uint8)
        a, b = PhotoNorm("local_mean", sigma=8).correct(ref, cur)
        self.assertEqual(a.shape, ref.shape)
        self.assertEqual(b.shape, cur.shape)
        self.assertFalse(np.shares_memory(a, ref))

    def test_default_tracker_has_no_photo_or_recovery(self):
        tr = ReferenceTracker(MATCHER, offline_ignore_match_budget=True)
        self.assertIsNone(tr.photo)
        self.assertIsNone(tr.recovery)
        self.assertIsNone(tr.matcher._photo)
        self.assertEqual(tr.preprocess.key, "clahe_c1.2_t8_det")
        self.assertEqual(tr.preprocess.mode, "detection_only")
        live = ReferenceTracker(MATCHER)
        self.assertFalse(live.offline_ignore_match_budget)
        self.assertFalse(live._wide_match_allowed())
        self.assertIsNone(live.photo)
        self.assertIsNone(live.recovery)

    def test_accept_keeps_a_strong_baseline(self):
        class T:
            degraded_conf = 0.45
            min_ok = 8

            def _hit_usable(self, hit, min_n=None, min_conf=0.2):
                return hit is not None and hit["n"] >= 8 and hit["conf_track"] >= min_conf

        base = {"n": 30, "conf_track": 0.8, "reproj": 0.2}
        alt = {"n": 80, "conf_track": 0.9, "reproj": 0.2}
        self.assertFalse(_accept(T(), base, alt, True))
        weak = {"n": 10, "conf_track": 0.5, "reproj": 0.4}
        better = {"n": 22, "conf_track": 0.7, "reproj": 0.5}
        self.assertTrue(_accept(T(), weak, better, True))
        self.assertIsNotNone(Recovery("fail_only", use_clahe=True))


if __name__ == "__main__":
    unittest.main()
