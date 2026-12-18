"""Real scale loss mints a current-frame ref; pending async conf_s=0 does not."""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from wall_hover_vision import (
    ReferenceTracker,
    SimilarityPose,
    TrackingState,
    hit_needs_scale_rekey,
)


def _hit(**kwargs):
    base = dict(
        n=40,
        coverage=0.25,
        reproj=1.5,
        conf_track=0.9,
        conf_x=0.8,
        conf_y=0.8,
        conf_s=0.0,
        scale_available=False,
        scale_valid=False,
        wide=False,
        method="lk_sim2",
        edge_normal_diag={
            "scale_source": "held_pending_edge_normal_async",
            "edge_normal_rejection_reason": "median_residual=4.2",
        },
    )
    base.update(kwargs)
    return base


class ScaleLossSoftRekeyTests(unittest.TestCase):
    def test_helper_rejects_async_pending_only(self):
        self.assertFalse(
            hit_needs_scale_rekey(
                _hit(
                    edge_normal_diag={
                        "scale_source": "pending_edge_normal_async",
                        "edge_normal_rejection_reason": "async_pending",
                    }
                )
            )
        )
        self.assertFalse(
            hit_needs_scale_rekey(
                _hit(
                    edge_normal_diag={
                        "scale_source": "held_pending_edge_normal_async",
                        "edge_normal_rejection_reason": "async_pending",
                    }
                )
            )
        )

    def test_helper_true_on_edge_rejection(self):
        self.assertTrue(hit_needs_scale_rekey(_hit()))

    def test_helper_true_on_stripped_scale(self):
        self.assertTrue(
            hit_needs_scale_rekey(
                _hit(
                    edge_normal_diag={
                        "scale_source": "none",
                        "edge_normal_rejection_reason": "",
                    }
                )
            )
        )

    def test_helper_false_when_conf_s_positive(self):
        self.assertFalse(
            hit_needs_scale_rekey(
                _hit(
                    conf_s=0.7,
                    scale_available=True,
                    scale_valid=True,
                    edge_normal_diag={
                        "scale_source": "edge_normal_async",
                        "edge_normal_rejection_reason": "",
                    },
                )
            )
        )

    def test_tracking_struggle_includes_scale_loss(self):
        tr = ReferenceTracker.__new__(ReferenceTracker)
        tr.state = TrackingState.TRACKING
        tr.consecutive_failures = 0
        tr.linked_to_origin = True
        tr.soft_rekey_below = 12
        tr._method_min_inliers = lambda hit, floor: floor
        self.assertTrue(tr._tracking_struggle(_hit()))
        self.assertFalse(
            tr._tracking_struggle(
                _hit(
                    conf_s=0.8,
                    scale_available=True,
                    edge_normal_diag={
                        "scale_source": "edge_normal_async",
                        "edge_normal_rejection_reason": "",
                    },
                )
            )
        )

    def test_pending_async_does_not_trigger_scale_rekey_gate(self):
        """Pending async conf_s=0 must not mint a new ref."""
        hit = _hit(
            edge_normal_diag={
                "scale_source": "pending_edge_normal_async",
                "edge_normal_rejection_reason": "async_pending",
            }
        )
        self.assertFalse(hit_needs_scale_rekey(hit))
        # Gate used by absolute path after rematch miss.
        should_mint = bool(hit_needs_scale_rekey(hit))
        self.assertFalse(should_mint)

    def test_soft_nominate_disabled(self):
        tr = ReferenceTracker.__new__(ReferenceTracker)
        ok = tr._nominate_soft_candidate(
            fid=644,
            capture_t=1.0,
            gray=np.zeros((8, 8), dtype=np.uint8),
            composed=SimilarityPose(),
            hit=_hit(),
            reason="soft_rekey_large_motion",
        )
        self.assertFalse(ok)

    def test_real_scale_loss_mints_current_frame_ref(self):
        matcher = os.path.join(HERE, "wall_flow_v3.py")
        tr = ReferenceTracker(matcher, offline_ignore_match_budget=True)
        gray = np.zeros((64, 64), dtype=np.uint8)
        gray[8:56:4, 8:56:4] = 180
        tr.origin_ok = True
        tr.origin_id = 1
        tr.current_ref_gray = gray.copy()
        tr.current_ref_id = 100
        tr.current_ref_t = 1.0
        tr.allow_ref_archive = True
        tr.last_valid = mock.Mock(valid=True, x=2.0, y=-1.0, s=1.12, pose_mode=None)
        hit = _hit()
        self.assertTrue(hit_needs_scale_rekey(hit))
        cx, cy, cs = tr._mint_current_frame_as_ref(
            gray=gray,
            frame_id=650,
            capture_t=2.0,
            pose_to_origin=SimilarityPose(2.0, -1.0, 1.0, 0.0),
            reason="current_frame_ref_scale_loss_650",
            as_absolute=True,
        )
        self.assertEqual(tr.current_ref_id, 650)
        self.assertTrue(any(a.frame_id == 100 for a in tr.archived_refs))
        self.assertAlmostEqual(cs, 1.12, places=5)
        self.assertAlmostEqual(tr.absolute_scale_seed, 1.12, places=5)
        self.assertAlmostEqual(cx, 2.0, places=5)


if __name__ == "__main__":
    unittest.main()
