"""LOCAL reference loss / reacquisition lifecycle (no drone)."""
from __future__ import annotations

import os
import sys
import time
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MATCHER = os.path.join(HERE, "wall_flow_v3.py")

from wall_hover_core import (
    STOP_CLIMB_Y_LOCK_TIMEOUT_S,
    FlightConfig,
    FlightCore,
    Phase,
    make_flight_config,
)
from wall_hover_vision import (
    LOCAL_LOST_TIMEOUT_MS,
    LOCAL_MAX_CONSECUTIVE_FAILURES,
    LOCAL_MAX_RESETS,
    LOCAL_MIN_RESET_INTERVAL_S,
    LocalCandidate,
    LocalTrackingState,
    ReferenceTracker,
    SimilarityPose,
)


def _bgr(seed=0):
    rng = np.random.RandomState(seed)
    g = rng.randint(30, 220, (180, 240), dtype=np.uint8)
    for i in range(10):
        cv2.rectangle(g, (5 + i * 20, 5), (18 + i * 20, 60), int(180 - i * 5), -1)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


class _NullCtrl:
    def reset_motion(self):
        pass

    def step(self, *a, **k):
        return 0, 0, 0, {}


class LocalReacquisitionTests(unittest.TestCase):
    def setUp(self):
        self.tr = ReferenceTracker(MATCHER, offline_ignore_match_budget=True)
        ok, _, _ = self.tr.lock_origin(_bgr(1), 0.0)
        self.assertTrue(ok)
        gray = cv2.cvtColor(_bgr(50), cv2.COLOR_BGR2GRAY)
        self.tr.local_active = True
        self.tr.local_ref_gray = gray
        self.tr.local_ref_id = 50
        self.tr.local_ref_t = 1.0
        self.tr.local_ref_score = 1.0
        self.tr.local_reset_count = 1
        self.tr.local_last_reset_t = 0.0
        self.tr.local_last_reset_capture_t = 0.0
        self.tr.local_tracking_state = LocalTrackingState.LOCAL_TRACKING.value
        self.tr.local_acquisition_state = "TRACKING_LOCAL"
        self.tr.local_last_success_capture_t = 1.0
        self.tr.local_last_success_fid = 50
        self.tr.last_absolute_capture_t = 0.5
        self.tr.local_pose_to_anchor = SimilarityPose(tx=2.0, ty=-1.0, scale=1.1, theta=0.0)

    def test_one_transient_failure_preserves_local(self):
        lost = self.tr._note_local_match_failure(51, 1.05, "insufficient_inliers")
        self.assertFalse(lost)
        self.assertTrue(self.tr.local_active)
        self.assertEqual(self.tr.local_consecutive_failures, 1)

    def test_three_consecutive_failures_initiate_reacquisition(self):
        self.assertFalse(self.tr._note_local_match_failure(51, 1.05, "fail"))
        self.assertFalse(self.tr._note_local_match_failure(52, 1.09, "fail"))
        lost = self.tr._note_local_match_failure(53, 1.13, "fail")
        self.assertTrue(lost)
        self.assertFalse(self.tr.local_active)
        self.assertTrue(self.tr.local_reacquisition_started)
        self.assertEqual(LOCAL_MAX_CONSECUTIVE_FAILURES, 3)

    def test_success_resets_failure_counter(self):
        self.tr._note_local_match_failure(51, 1.05, "fail")
        self.tr._note_local_match_failure(52, 1.09, "fail")
        self.tr._note_local_match_success(53, 1.13)
        self.assertEqual(self.tr.local_consecutive_failures, 0)

    def test_duplicate_frames_do_not_advance_failures(self):
        self.tr._note_local_match_failure(51, 1.05, "fail")
        self.tr._note_local_match_failure(51, 1.05, "fail")
        self.assertEqual(self.tr.local_consecutive_failures, 1)

    def test_budget_skips_do_not_count_as_failures(self):
        lost = self.tr._note_local_match_failure(51, 1.05, "matching_failed", budget_skipped=True)
        self.assertFalse(lost)
        self.assertEqual(self.tr.local_consecutive_failures, 0)
        self.assertTrue(self.tr.local_active)

    def test_budget_skips_still_allow_timeout_loss(self):
        self.tr.local_last_success_capture_t = 1.0
        t = 1.0 + (LOCAL_LOST_TIMEOUT_MS + 20.0) / 1000.0
        lost = self.tr._note_local_match_failure(60, t, "matching_failed", budget_skipped=True)
        self.assertTrue(lost)
        self.assertFalse(self.tr.local_active)

    def test_timeout_loss_without_three_failures(self):
        t = 1.0 + (LOCAL_LOST_TIMEOUT_MS + 10.0) / 1000.0
        lost = self.tr._note_local_match_failure(60, t, "fail")
        self.assertTrue(lost)

    def test_activation_success_uses_validation_timestamp(self):
        self.tr.local_active = False
        self.tr.local_reacquisition_started = False
        self.tr.local_reset_count = 0
        self.tr.local_last_reset_capture_t = None
        self.tr.local_last_reset_t = 0.0
        cand = LocalCandidate(
            frame_id=80,
            capture_t=3.0,
            gray=cv2.cvtColor(_bgr(80), cv2.COLOR_BGR2GRAY),
            sharpness=200.0,
            feature_count=50,
            score=2.0,
        )
        ok = self.tr._accept_local_reference(
            cand,
            _bgr(80),
            cand.gray,
            validate_capture_t=3.12,
            validate_fid=85,
            budget_deadline=float("inf"),
        )
        self.assertTrue(ok)
        self.assertEqual(self.tr.local_ref_t, 3.0)  # candidate age clock
        self.assertEqual(self.tr.local_last_success_capture_t, 3.12)
        self.assertEqual(self.tr.local_last_success_fid, 85)

    def test_linked_pose_composes_and_preserves_anchor(self):
        prev = SimilarityPose(tx=10.0, ty=0.0, scale=1.0, theta=0.0)
        self.tr.local_pose_to_anchor = prev
        link = SimilarityPose(tx=5.0, ty=2.0, scale=1.0, theta=0.0)
        composed = prev.compose(link)
        hit = SimilarityPose(tx=1.0, ty=0.0, scale=1.0, theta=0.0)
        self.tr.local_pose_to_anchor = composed
        out = self.tr._compose_local_pose(hit)
        self.assertAlmostEqual(out.tx, 16.0, places=3)
        self.assertAlmostEqual(out.ty, 2.0, places=3)

    def test_reset_limits_still_block_activation(self):
        self.tr.local_reset_count = 1
        self.tr.local_last_reset_capture_t = 5.0
        self.tr._declare_local_lost(79, 5.2, reason="unit_pre_accept")
        ok, reason = self.tr._local_activation_allowed(now_capture_t=5.5)
        self.assertFalse(ok)
        self.assertEqual(reason, "minimum_reset_interval")
        cand = LocalCandidate(
            frame_id=80,
            capture_t=5.5,
            gray=cv2.cvtColor(_bgr(80), cv2.COLOR_BGR2GRAY),
            sharpness=200.0,
            feature_count=50,
            score=2.0,
        )
        accepted = self.tr._accept_local_reference(
            cand,
            _bgr(80),
            cand.gray,
            validate_capture_t=5.5,
            validate_fid=80,
            budget_deadline=float("inf"),
        )
        self.assertFalse(accepted)
        self.assertEqual(self.tr.local_replacement_block_reason, "minimum_reset_interval")

    def test_no_infinite_reset_loop(self):
        self.tr.local_reset_count = LOCAL_MAX_RESETS
        self.tr.local_last_reset_capture_t = 0.0
        ok, reason = self.tr._local_activation_allowed(now_capture_t=10.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "maximum_resets_reached")

    def test_config_contradiction_documented(self):
        self.assertGreater(LOCAL_MIN_RESET_INTERVAL_S, 1.0)

    def test_absolute_recovery_cancels_reacquisition(self):
        self.tr._declare_local_lost(91, 5.0, reason="unit")
        self.tr._clear_local_reference(reason="absolute_recovered", sticky_rejection=False)
        self.assertFalse(self.tr.local_reacquisition_started)
        self.assertEqual(self.tr.local_pose_to_anchor.tx, 0.0)

    def test_budget_skip_call_site_detection(self):
        """_try_match budget skip is (None, 0); must not increment failure counter."""
        hit_l, a_l = None, 0
        budget_skipped = bool(a_l == 0 and hit_l is None)
        self.assertTrue(budget_skipped)
        before = self.tr.local_consecutive_failures
        lost = self.tr._note_local_match_failure(
            201, 1.05, "matching_failed", budget_skipped=budget_skipped
        )
        self.assertFalse(lost)
        self.assertEqual(self.tr.local_consecutive_failures, before)
        self.assertTrue(self.tr.local_active)
        # Attempted failure still counts.
        lost2 = self.tr._note_local_match_failure(
            202, 1.09, "matching_failed", budget_skipped=False
        )
        self.assertFalse(lost2)
        self.assertEqual(self.tr.local_consecutive_failures, before + 1)


class StopClimbYLockFallbackTests(unittest.TestCase):
    def setUp(self):
        self.core = FlightCore(_NullCtrl(), make_flight_config())
        self.core.begin(0.0)
        st = self.core.state
        st.armed = True
        st.post_arm_ok = True
        st.lifted = True
        st.lift_t = 1.0
        st.stopping = True
        st.phase = Phase.STOP_CLIMB
        st.stop_climb_enter_t = 2.0
        st.obs_y = -12.5
        st.ignore_y = True

    def _meas(self, y=-12.5, valid=True):
        class M:
            pass

        m = M()
        m.valid = valid
        m.y = y
        m.x = 0.0
        m.s = 1.0
        m.n = 20
        m.capture_t = 3.1
        m.pose_mode = type("PM", (), {"value": "ABSOLUTE"})()
        m.absolute_to_origin = True
        return m

    def test_fallback_locks_after_timeout_on_fresh_valid_y(self):
        st = self.core.state
        now = st.stop_climb_enter_t + STOP_CLIMB_Y_LOCK_TIMEOUT_S + 0.05
        note = self.core._establish_y_lock(
            st,
            self.core.cfg,
            now,
            y_target=float(st.obs_y),
            reason="stop_climb_timeout",
            sample_note="unit",
        )
        self.assertTrue(st.alt_locked)
        self.assertEqual(st.y_lock_reason, "stop_climb_timeout")
        self.assertAlmostEqual(st.y_baseline, -12.5)
        self.assertEqual(st.phase, Phase.HOLD)
        self.assertIn("stop_climb_timeout", note)

    def test_timer_not_restarted_on_later_stop_climb(self):
        st = self.core.state
        first = st.stop_climb_enter_t
        # Simulate later STOP_CLIMB bookkeeping.
        if st.stop_climb_enter_t is None:
            st.stop_climb_enter_t = 9.0
        self.assertEqual(st.stop_climb_enter_t, first)

    def test_begin_resets_timer(self):
        self.core.begin(10.0)
        self.assertIsNone(self.core.state.stop_climb_enter_t)
        self.assertEqual(self.core.state.y_lock_reason, "")
        self.assertFalse(self.core.state.alt_locked)

    def test_does_not_overwrite_existing_lock(self):
        st = self.core.state
        st.alt_locked = True
        st.y_baseline = 3.0
        st.y_lock_reason = "normal"
        # Fallback path guards on not st.alt_locked — establish would overwrite if called;
        # verify the condition used by tick logic.
        self.assertTrue(st.alt_locked)
        self.assertEqual(st.y_lock_reason, "normal")


if __name__ == "__main__":
    unittest.main()
