"""Partial-axis joint hits are usable for control; reference validation stays strict."""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from joint_gradient_match import JointResult, joint_result_to_hit
from wall_hover import WallHoverControl
from wall_hover_core import FlightConfig, FlightCore, FlightState
from wall_hover_vision import ReferenceTracker


class TestPartialAxesControl(unittest.TestCase):
    def test_dx_only_hit_accepted(self):
        r = JointResult(ok=True)
        r.x, r.y, r.s = -21.2, 0.0, 1.0
        r.dx_valid, r.dy_valid, r.scale_valid = True, False, False
        r.translation_valid = False
        r.conf_x, r.conf_y, r.conf_s = 0.75, 0.0, 0.0
        r.conf_track = 0.75
        r.method = "joint_gradient_partial_dx"
        r.n = 12
        r.coverage = 0.7
        r.reproj = 1.0
        r.diag = {"n_detected": 20, "joint_raw_scale": "1.0000"}
        hit = joint_result_to_hit(r, pose_cls=lambda x, y, s, th: SimpleNamespace(x=x, y=y, s=s, theta=th))
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit["x"], -21.2, places=2)
        self.assertEqual(hit["y"], 0.0)
        self.assertGreater(hit["conf_x"], 0.0)
        self.assertEqual(hit["conf_y"], 0.0)
        self.assertFalse(hit["translation_valid"])
        self.assertTrue(hit["dx_valid"])

    def test_local_ref_rejects_partial(self):
        hit = {
            "n": 20,
            "coverage": 0.5,
            "reproj": 1.0,
            "pose": SimpleNamespace(theta=0.0),
            "conf_track": 0.8,
            "s": 1.0,
            "scale_available": False,
            "scale_valid": False,
            "dx_valid": True,
            "dy_valid": False,
            "method": "joint_gradient_partial_dx",
        }
        tr = ReferenceTracker.__new__(ReferenceTracker)
        ok, why, _, _ = ReferenceTracker._local_hit_ok(tr, hit)
        self.assertFalse(ok)
        self.assertEqual(why, "partial_axes_only")
        self.assertFalse(ReferenceTracker._hit_full_xy(hit))

    def test_local_tracking_accepts_partial(self):
        hit = {
            "n": 20,
            "coverage": 0.5,
            "reproj": 1.0,
            "pose": SimpleNamespace(theta=0.0),
            "conf_track": 0.8,
            "s": 1.0,
            "scale_available": False,
            "scale_valid": False,
            "dx_valid": True,
            "dy_valid": False,
            "method": "joint_gradient_partial_dx",
        }
        tr = ReferenceTracker.__new__(ReferenceTracker)
        ok, why, _, _ = ReferenceTracker._local_hit_ok(
            tr, hit, require_full_xy=False
        )
        self.assertTrue(ok, why)

    def test_soft_failures_do_not_replace_local_ref(self):
        self.assertFalse(
            ReferenceTracker._local_failure_counts_toward_replace("partial_axes_only")
        )
        self.assertFalse(
            ReferenceTracker._local_failure_counts_toward_replace("dy_profile_ambiguous")
        )
        self.assertFalse(
            ReferenceTracker._local_failure_counts_toward_replace("dx_margin=0.01<0.025")
        )
        self.assertTrue(
            ReferenceTracker._local_failure_counts_toward_replace(
                "joint_overlap=0.08<0.10"
            )
        )
        self.assertTrue(
            ReferenceTracker._overlap_failure_immediate_replace(
                "joint_overlap=0.08<0.10"
            )
        )
        self.assertTrue(
            ReferenceTracker._local_failure_counts_toward_replace("dx_opposing_competitor")
        )
        self.assertTrue(
            ReferenceTracker._local_failure_counts_toward_replace("insufficient_inliers")
        )

    def test_local_ref_accepts_full_translation(self):
        hit = {
            "n": 20,
            "coverage": 0.5,
            "reproj": 1.0,
            "pose": SimpleNamespace(theta=0.0),
            "conf_track": 0.8,
            "s": 1.0,
            "scale_available": True,
            "scale_valid": True,
            "dx_valid": True,
            "dy_valid": True,
            "translation_valid": True,
            "method": "joint_gradient_scale",
        }
        tr = ReferenceTracker.__new__(ReferenceTracker)
        ok, why, _, _ = ReferenceTracker._local_hit_ok(tr, hit)
        self.assertTrue(ok, why)
        self.assertTrue(ReferenceTracker._hit_full_xy(hit))

    def test_pd_commands_clear_x_only(self):
        """Decision-138 style: clear dx with ambiguous dy still produces roll."""
        cfg = FlightConfig()
        fc = FlightCore(WallHoverControl(), cfg)
        st = FlightState()
        st.armed = True
        st.lifted = True
        st.alt_locked = True
        st.confirmed_hover = True
        st.ignore_y = False
        st.y_baseline = 0.0
        meas = SimpleNamespace(
            x=-21.2,
            y=40.0,  # would command altitude if conf_y were trusted
            s=1.0,
            conf_x=0.75,
            conf_y=0.0,
            conf_s=0.0,
            capture_t=1.0,
            frame_id=274,
            n=12,
        )
        fc._update_obs(st, meas)
        fc._apply_pd(st, cfg, meas, now=1.0)
        self.assertNotEqual(st.cmd_roll, 0)
        # Ambiguous y must not drive throttle PD from the bogus dy.
        self.assertEqual(int(getattr(st, "cmd_thr_pd", 0) or 0), 0)


if __name__ == "__main__":
    unittest.main()
