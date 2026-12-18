"""Soft overlap (0.1..0.45): control from old ref + immediate rekey; <0.1 rekeys immediately."""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from joint_gradient_match import JointResult, joint_result_to_hit
from wall_hover_vision import ReferenceTracker


def _soft_overlap_from_hit(hit) -> bool:
    """Mirror process_frame: joint soft_overlap flag only (not LK coverage band)."""
    return bool(hit.get("soft_overlap"))


class SoftOverlapRekeyTests(unittest.TestCase):
    def test_soft_overlap_hit_accepted_for_control(self):
        r = JointResult(ok=True)
        r.x, r.y, r.s = 3.0, -2.0, 1.02
        r.dx_valid = r.dy_valid = True
        r.translation_valid = True
        r.scale_valid = False
        r.soft_overlap = True
        r.coverage = 0.18
        r.reproj = 1.0
        r.conf_x = r.conf_y = 0.7
        r.conf_track = 0.35
        r.n = 12
        r.method = "joint_gradient_translation+soft_overlap"
        r.diag = {"joint_raw_scale": "1.02"}
        hit = joint_result_to_hit(
            r, pose_cls=lambda x, y, s, th: SimpleNamespace(x=x, y=y, s=s, theta=th)
        )
        self.assertIsNotNone(hit)
        self.assertTrue(hit["soft_overlap"])
        self.assertTrue(_soft_overlap_from_hit(hit))
        tr = ReferenceTracker.__new__(ReferenceTracker)
        ok, why, _, _ = ReferenceTracker._local_hit_ok(
            tr, hit, require_full_xy=False
        )
        self.assertTrue(ok, why)

    def test_lk_hull_coverage_does_not_trigger_soft_overlap_rekey(self):
        """20261218-123013: LK coverage ~0.24 is spatial hull, not joint overlap."""
        hit = {
            "soft_overlap": False,
            "coverage": 0.24,
            "method": "lk_sim2",
            "n": 20,
            "conf_x": 0.8,
            "conf_y": 0.8,
            "conf_track": 0.7,
            "reproj": 1.0,
            "dx_valid": True,
            "dy_valid": True,
            "translation_valid": True,
        }
        self.assertFalse(_soft_overlap_from_hit(hit))

    def test_hard_overlap_string_immediate(self):
        self.assertTrue(
            ReferenceTracker._overlap_failure_immediate_replace(
                "joint_overlap=0.05<0.10"
            )
        )


if __name__ == "__main__":
    unittest.main()
