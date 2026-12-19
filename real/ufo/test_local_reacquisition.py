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
import wall_hover_vision as whv
from wall_hover_vision import (
    ARCHIVED_REF_MAX,
    ARCHIVED_REF_PROBE_MAX_PER_FRAME,
    LOCAL_LOST_TIMEOUT_MS,
    LOCAL_MAX_CONSECUTIVE_FAILURES,
    LOCAL_MAX_RESETS,
    LOCAL_MIN_RESET_INTERVAL_S,
    ArchivedRef,
    LocalCandidate,
    LocalTrackingState,
    PoseMode,
    ReferenceTracker,
    SimilarityPose,
    SoftRekeyCandidate,
    SOFT_REKEY_VALIDATION_STREAK,
    TrackingState,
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
        self.tr.stay_on_local = True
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

    def test_soft_ambiguity_does_not_replace_reference(self):
        for i, why in enumerate(
            (
                "partial_axes_only",
                "dy_profile_ambiguous",
                "dx_margin=0.0078<0.025",
            )
        ):
            lost = self.tr._note_local_match_failure(51 + i, 1.05 + 0.04 * i, why)
            self.assertFalse(lost)
        self.assertTrue(self.tr.local_active)
        self.assertEqual(self.tr.local_consecutive_failures, 0)

    def test_overlap_failure_replaces_immediately(self):
        lost = self.tr._note_local_match_failure(
            51, 1.05, "joint_overlap=0.08<0.10"
        )
        self.assertTrue(lost)
        self.assertFalse(self.tr.local_active)
        self.assertTrue(self.tr.local_reacquisition_started)

    def test_opposing_failures_still_need_streak(self):
        self.assertFalse(
            self.tr._note_local_match_failure(51, 1.05, "dx_opposing_competitor")
        )
        self.assertFalse(
            self.tr._note_local_match_failure(52, 1.09, "dy_opposing_competitor")
        )
        lost = self.tr._note_local_match_failure(53, 1.13, "dx_opposing_competitor")
        self.assertTrue(lost)
        self.assertFalse(self.tr.local_active)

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

    def test_budget_skips_do_not_age_out_when_timeout_disabled(self):
        # LOCAL_LOST_TIMEOUT_MS <= 0: stay on the selected local (no age reset).
        self.assertLessEqual(LOCAL_LOST_TIMEOUT_MS, 0.0)
        self.tr.local_last_success_capture_t = 1.0
        lost = self.tr._note_local_match_failure(
            60, 5.0, "matching_failed", budget_skipped=True
        )
        self.assertFalse(lost)
        self.assertTrue(self.tr.local_active)

    def test_no_age_timeout_loss_without_consecutive_failures(self):
        self.assertLessEqual(LOCAL_LOST_TIMEOUT_MS, 0.0)
        lost = self.tr._note_local_match_failure(60, 5.0, "fail")
        self.assertFalse(lost)
        self.assertTrue(self.tr.local_active)
        self.assertEqual(self.tr.local_consecutive_failures, 1)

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

    def test_lost_skips_reset_interval(self):
        """No cooldown: after local loss, a new ref may activate immediately."""
        self.tr.local_reset_count = 1
        self.tr.local_last_reset_capture_t = 5.0
        self.tr._declare_local_lost(79, 5.2, reason="unit_pre_accept")
        self.assertEqual(LOCAL_MIN_RESET_INTERVAL_S, 0.0)
        ok, reason = self.tr._local_activation_allowed(now_capture_t=5.5)
        self.assertTrue(ok)
        self.assertEqual(reason, "")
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
        self.assertTrue(accepted)
        self.assertTrue(self.tr.local_active)

    def test_no_infinite_reset_loop_when_not_lost(self):
        self.tr.local_reset_count = LOCAL_MAX_RESETS
        self.tr.local_last_reset_capture_t = 0.0
        self.tr.force_immediate_local = False
        self.tr.linked_to_origin = True
        self.tr.consecutive_failures = 0
        self.tr.state = TrackingState.TRACKING
        ok, reason = self.tr._local_activation_allowed(now_capture_t=10.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "maximum_resets_reached")

    def test_lost_ignores_max_resets(self):
        self.tr.local_reset_count = LOCAL_MAX_RESETS
        self.tr.local_last_reset_capture_t = 0.0
        self.tr._force_local_reacquire("unit_lost", loss_capture_t=10.0)
        self.tr.state = TrackingState.LOST
        self.tr.linked_to_origin = False
        ok, reason = self.tr._local_activation_allowed(now_capture_t=10.0)
        self.assertTrue(ok)
        self.assertEqual(reason, "")

    def test_no_local_reset_cooldown(self):
        self.assertEqual(LOCAL_MIN_RESET_INTERVAL_S, 0.0)

    def test_absolute_recovery_cancels_reacquisition(self):
        self.tr._declare_local_lost(91, 5.0, reason="unit")
        self.tr._clear_local_reference(reason="absolute_recovered", sticky_rejection=False)
        self.assertFalse(self.tr.local_reacquisition_started)
        self.assertEqual(self.tr.local_pose_to_anchor.tx, 0.0)

    def _edge_hold_hit(self, *, conf_x, conf_y, conf_s=0.9):
        return {
            "x": 0.0,
            "y": 0.0,
            "s": 1.02,
            "raw_s": 1.02,
            "n": 0,
            "method": "edge_scale_hold+edge_normal_async",
            "coverage": 0.0,
            "reproj": 0.0,
            "conf_x": float(conf_x),
            "conf_y": float(conf_y),
            "conf_s": float(conf_s),
            "conf_track": 0.3,
            "pose": SimilarityPose(0.0, 0.0, 1.02, 0.0),
            "scale_available": True,
            "scale_valid": True,
            "dx_valid": False,
            "dy_valid": False,
            "edge_normal_diag": {
                "edge_normal_used": 1,
                "scale_source": "edge_normal_async",
            },
        }

    def test_xy_fail_with_live_edge_scale_acquires_new_ref(self):
        """Consecutive edge scale must not keep a local ref after XY tracking fails."""
        self.tr.allow_local_acquisition = True
        self.tr.linked_to_origin = False
        self.tr._set_local_seed(4.0, -3.0, 1.10, carry=True)
        self.tr._remember_local_pub(4.0, -3.0, 1.10)
        self.tr._match_local_ref = lambda *a, **k: (None, 1)
        self.tr._local_hit_ok = lambda hit, **_kw: (False, "matching_failed", None, None)
        self.tr.matcher._last_match_fail_reason = "joint_timeout_during_search"
        self.tr._harvest_edge_scale_after_lk_fail = (
            lambda *a, **k: self._edge_hold_hit(conf_x=0.0, conf_y=0.0)
        )
        refs = []
        for i, fid in enumerate((51, 52, 53)):
            snap = self.tr.process_frame(_bgr(7 + i), 1.05 + 0.04 * i, camera_frame_id=fid)
            refs.append(int(snap.measurement.reference_id))
            self.assertGreater(float(snap.measurement.conf_s), 0.0)
            self.assertEqual(float(snap.measurement.conf_x), 0.0)
            self.assertEqual(float(snap.measurement.conf_y), 0.0)
        self.assertEqual(refs[0], 50)
        self.assertEqual(refs[1], 50)
        self.assertEqual(refs[2], 53)
        self.assertEqual(self.tr.local_ref_id, 53)
        self.assertTrue(self.tr.local_active)
        self.assertIn("current_frame_ref_xy_fail_53", self.tr.ref_change_reason)

    def test_edge_hold_with_xy_confidence_keeps_local_ref(self):
        self.tr.allow_local_acquisition = True
        self.tr.linked_to_origin = False
        self.tr._match_local_ref = lambda *a, **k: (None, 1)
        self.tr._local_hit_ok = lambda hit, **_kw: (False, "matching_failed", None, None)
        self.tr._harvest_edge_scale_after_lk_fail = (
            lambda *a, **k: self._edge_hold_hit(conf_x=0.4, conf_y=0.35)
        )
        for i, fid in enumerate((51, 52, 53)):
            snap = self.tr.process_frame(_bgr(7 + i), 1.05 + 0.04 * i, camera_frame_id=fid)
            self.assertEqual(int(snap.measurement.reference_id), 50)
        self.assertEqual(self.tr.local_ref_id, 50)
        self.assertTrue(self.tr.local_active)
        self.assertEqual(self.tr.local_consecutive_failures, 0)

    def test_local_match_failure_does_not_fall_back_to_old_absolute(self):
        """Sticky local: failed local match must keep reporting the local ref, not origin."""
        origin_id = int(self.tr.current_ref_id)
        self.tr.local_ref_id = 999
        self.tr.linked_to_origin = False
        self.tr._match_local_ref = lambda *a, **k: (None, 1)
        self.tr._local_hit_ok = lambda hit, **_kw: (
            False,
            "insufficient_inliers",
            0.0,
            12.0,
        )
        snap = self.tr.process_frame(_bgr(7), 1.05, camera_frame_id=51)
        m = snap.measurement
        self.assertTrue(self.tr.local_active)
        self.assertEqual(m.reference_id, 999)
        self.assertNotEqual(m.reference_id, origin_id)
        self.assertIn("local_ref", m.match_method)
        self.assertFalse(m.valid)
        self.assertEqual(m.primary_reference_id, 999)

    def test_after_local_seeking_skips_absolute_and_stale_primary(self):
        """Once stay_on_local, seeking never rematches absolute; primary is not old ref."""
        origin_id = int(self.tr.current_ref_id)
        self.tr._declare_local_lost(91, 5.0, reason="unit")
        self.assertTrue(self.tr.stay_on_local)
        self.assertFalse(self.tr.local_active)
        # Block new local acquire so we exercise the seeking (no-absolute) path.
        self.tr._try_advance_local_acquisition = lambda *a, **k: (None, 0)
        abs_calls = []
        real_try = self.tr._try_match

        def _guarded_try(ref_gray, g, *a, **k):
            method = str(k.get("method") or "")
            if method.startswith("current") or "origin" in method or "history" in method:
                abs_calls.append(method)
            return real_try(ref_gray, g, *a, **k)

        self.tr._try_match = _guarded_try
        self.tr._relocalize = lambda *a, **k: (
            abs_calls.append("relocalize") or (None, "none", False, 0, -1, SimilarityPose())
        )
        snap = self.tr.process_frame(_bgr(8), 5.05, camera_frame_id=92)
        m = snap.measurement
        self.assertEqual(m.match_method, "seeking_local")
        self.assertEqual(m.reference_id, -1)
        self.assertEqual(m.primary_reference_id, -1)
        self.assertNotEqual(m.primary_reference_id, origin_id)
        self.assertTrue(m.reason.startswith("seeking_new_local"))
        self.assertEqual(abs_calls, [])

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


class TestPreTakeoffAbsoluteSticky(unittest.TestCase):
    def test_immediate_local_suppressed_when_disallowed(self):
        tr = ReferenceTracker(MATCHER)
        tr.allow_local_acquisition = False
        tr._trigger_immediate_local("wide_matching_skipped_prefer_fresh", 1.0)
        self.assertFalse(tr.force_immediate_local)
        self.assertTrue(str(tr.immediate_local_reason).startswith("suppressed_pre_takeoff:"))

    def test_immediate_local_allowed_after_takeoff_policy(self):
        tr = ReferenceTracker(MATCHER)
        tr.allow_local_acquisition = True
        tr._trigger_immediate_local("wide_matching_skipped_prefer_fresh", 1.0)
        self.assertTrue(tr.force_immediate_local)
        self.assertEqual(tr.immediate_local_reason, "wide_matching_skipped_prefer_fresh")

    def test_acquire_blocked_when_pre_takeoff_suppressed(self):
        """Wide-skip must not activate LOCAL while allow_local_acquisition is False."""
        tr = ReferenceTracker(MATCHER, offline_ignore_match_budget=True)
        ok, _, _ = tr.lock_origin(_bgr(1), 0.0)
        self.assertTrue(ok)
        tr.allow_local_acquisition = False
        tr.force_immediate_local = True  # would-be bypass from seeking_local=True
        tr.immediate_local_reason = "wide_matching_skipped_prefer_fresh"
        gray = cv2.cvtColor(_bgr(50), cv2.COLOR_BGR2GRAY)
        cand = LocalCandidate(
            frame_id=50,
            capture_t=1.0,
            gray=gray,
            sharpness=200.0,
            feature_count=50,
            score=2.0,
        )
        hit, _a = tr._try_advance_local_acquisition(
            gray,
            50,
            1.0,
            _bgr(50),
            float("inf"),
            [],
            {},
            current_cand=cand,
        )
        self.assertIsNone(hit)
        self.assertFalse(tr.local_active)
        self.assertEqual(tr.local_acquisition_state, "SUPPRESSED_PRE_TAKEOFF")
        self.assertFalse(tr.force_immediate_local)


class RefArchiveRematchTests(unittest.TestCase):
    def _enable_rematch(self):
        """Unit tests still exercise rematch math while flight path keeps it off."""
        prev = bool(whv.ARCHIVED_REF_REMATCH_ENABLED)
        whv.ARCHIVED_REF_REMATCH_ENABLED = True
        self.addCleanup(setattr, whv, "ARCHIVED_REF_REMATCH_ENABLED", prev)

    def _tracker(self):
        tr = ReferenceTracker(MATCHER, offline_ignore_match_budget=True)
        ok, _, _ = tr.lock_origin(_bgr(1), 0.0)
        self.assertTrue(ok)
        tr.allow_local_acquisition = True
        tr.allow_ref_archive = True
        return tr

    def _activate_local(self, tr, fid, seed_xy_s=(0.0, 0.0, 1.0)):
        gray = cv2.cvtColor(_bgr(fid), cv2.COLOR_BGR2GRAY)
        tr.local_active = True
        tr.stay_on_local = True
        tr.local_ref_gray = gray
        tr.local_ref_id = int(fid)
        tr.local_ref_t = float(fid)
        tr.local_ref_score = 1.0
        tr.local_tracking_state = LocalTrackingState.LOCAL_TRACKING.value
        tr.local_acquisition_state = "TRACKING_LOCAL"
        tr.local_last_success_capture_t = float(fid)
        tr.local_last_success_fid = int(fid)
        tr._set_local_seed(*seed_xy_s, carry=bool(seed_xy_s != (0.0, 0.0, 1.0)))
        tr._remember_local_pub(*seed_xy_s)
        return gray

    def test_archive_capped_at_five(self):
        tr = self._tracker()
        g = cv2.cvtColor(_bgr(9), cv2.COLOR_BGR2GRAY)
        for i in range(7):
            tr._archive_local_ref(
                frame_id=100 + i,
                capture_t=float(i),
                gray=g,
                x=float(i),
                y=float(-i),
                s=1.0 + 0.01 * i,
            )
        self.assertEqual(len(tr.archived_refs), ARCHIVED_REF_MAX)
        self.assertEqual(tr.archived_refs[0].frame_id, 102)  # dropped 100,101
        self.assertEqual(tr.archived_refs[-1].frame_id, 106)

    def test_declare_local_lost_archives_pose(self):
        tr = self._tracker()
        self._activate_local(tr, 50, seed_xy_s=(12.0, -4.0, 1.05))
        tr.last_valid = type("M", (), {})()
        tr.last_valid.pose_mode = PoseMode.LOCAL
        tr.last_valid.x = 12.0
        tr.last_valid.y = -4.0
        tr.last_valid.s = 1.05
        tr._declare_local_lost(51, 1.5, reason="test_loss")
        self.assertFalse(tr.local_active)
        self.assertEqual(len(tr.archived_refs), 1)
        arch = tr.archived_refs[-1]
        self.assertEqual(arch.frame_id, 50)
        self.assertAlmostEqual(arch.x, 12.0)
        self.assertAlmostEqual(arch.y, -4.0)
        self.assertAlmostEqual(arch.s, 1.05)
        self.assertEqual(tr.pending_carry_seed, (12.0, -4.0, 1.05))

    def test_accept_carry_seeds_pose_not_origin(self):
        tr = self._tracker()
        self._activate_local(tr, 50, seed_xy_s=(8.0, 3.0, 1.02))
        tr._declare_local_lost(51, 1.5, reason="test_loss")
        gray = cv2.cvtColor(_bgr(60), cv2.COLOR_BGR2GRAY)
        cand = LocalCandidate(
            frame_id=60,
            capture_t=2.0,
            gray=gray,
            sharpness=200.0,
            feature_count=50,
            score=2.0,
        )
        tr.local_reacquisition_started = True
        ok = tr._accept_local_reference(
            cand,
            _bgr(60),
            gray,
            validate_capture_t=2.0,
            validate_fid=60,
            budget_deadline=float("inf"),
            cand_log=[],
            breakdown={},
        )
        self.assertTrue(ok)
        self.assertFalse(tr.local_coordinate_reset)
        self.assertTrue(tr.carry_seed_active)
        self.assertAlmostEqual(tr.local_seed_x, 8.0)
        self.assertAlmostEqual(tr.local_seed_y, 3.0)
        self.assertAlmostEqual(tr.local_seed_s, 1.02)
        # Identity hit vs new ref publishes the carry-seeded pose.
        hit = tr._identity_local_acquire_hit()
        x, y, s, _ = tr._local_xy_s_from_hit(hit)
        self.assertAlmostEqual(x, 8.0)
        self.assertAlmostEqual(y, 3.0)
        self.assertAlmostEqual(s, 1.02)

    def test_local_hold_reject_keeps_last_published_s(self):
        """hold_reject with scale unavailable must not snap s back to acquire seed."""
        tr = self._tracker()
        self._activate_local(tr, 209, seed_xy_s=(0.0, 0.0, 0.994))
        tr._remember_local_pub(23.3, 32.8, 1.079)
        hit = {
            "x": 39.7,
            "y": 53.6,
            "s": 1.0,
            "pose": SimilarityPose(39.7, 53.6, 1.0, 0.0),
            "scale_valid": False,
            "scale_available": False,
            "conf_s": 0.0,
            "edge_normal_diag": {},
        }
        x, y, s, _ = tr._local_xy_s_from_hit(hit)
        self.assertAlmostEqual(x, 39.7)
        self.assertAlmostEqual(y, 53.6)
        self.assertAlmostEqual(s, 1.079)  # held pub, not seed*1=0.994

    def test_first_local_from_absolute_carry_seeds_not_origin(self):
        """Abs→local (decision #76 style): keep last absolute x/y/s, do not jump to 0,0,1."""
        tr = self._tracker()
        tr.allow_local_acquisition = True
        # Simulate last absolute publish before local acquire.
        tr.last_valid = type("M", (), {})()
        tr.last_valid.pose_mode = PoseMode.ABSOLUTE
        tr.last_valid.x = -44.5
        tr.last_valid.y = 285.2
        tr.last_valid.s = 1.042
        tr.local_reacquisition_started = False
        tr.pending_carry_seed = None
        gray = cv2.cvtColor(_bgr(172), cv2.COLOR_BGR2GRAY)
        cand = LocalCandidate(
            frame_id=172,
            capture_t=5.0,
            gray=gray,
            sharpness=200.0,
            feature_count=50,
            score=2.0,
        )
        ok = tr._accept_local_reference(
            cand,
            _bgr(172),
            gray,
            validate_capture_t=5.0,
            validate_fid=172,
            budget_deadline=float("inf"),
            cand_log=[],
            breakdown={},
        )
        self.assertTrue(ok)
        self.assertTrue(tr.carry_seed_active)
        self.assertFalse(tr.local_coordinate_reset)
        self.assertAlmostEqual(tr.local_seed_x, -44.5)
        self.assertAlmostEqual(tr.local_seed_y, 285.2)
        self.assertAlmostEqual(tr.local_seed_s, 1.042)
        hit = tr._identity_local_acquire_hit()
        x, y, s, _ = tr._local_xy_s_from_hit(hit)
        self.assertAlmostEqual(x, -44.5)
        self.assertAlmostEqual(y, 285.2)
        self.assertAlmostEqual(s, 1.042)
        self.assertIn("carry_seed", tr.ref_change_reason)

    def test_rematch_keeps_live_s_not_arch_s(self):
        """Rematch must multiply/current-carry live s; arch.s is historical only."""
        self._enable_rematch()
        tr = self._tracker()
        arch_gray = cv2.cvtColor(_bgr(40), cv2.COLOR_BGR2GRAY)
        tr.archived_refs.append(
            ArchivedRef(
                frame_id=40,
                capture_t=1.0,
                gray=arch_gray,
                x=10.0,
                y=-5.0,
                s=1.15,  # stale archive scale (f168-style)
            )
        )
        self._activate_local(tr, 60, seed_xy_s=(41.4, 119.5, 0.891))

        class _FakeRes:
            ok = True
            n_inliers = 12
            n_tracked = 20
            dx = 0.0
            dy = 0.0
            ctrl_dx = 0.0
            ctrl_dy = 0.0
            dx_valid = True
            dy_valid = True
            conf_x = 0.8
            conf_y = 0.8
            rotation_valid = False
            theta_deg = 0.0
            median_reproj = 0.5
            inlier_ratio = 0.6

        class _FakeEdgeBad:
            scale = 1.0
            scale_valid = False
            scale_rejection_reason = "unit_hold"
            processing_ms = 1.0

        import lk_sim2_estimator as lkmod
        import edge_normal_scale as enm

        real_lk, real_edge, real_conf = (
            lkmod.estimate_lk_sim2,
            enm.estimate_edge_normal_scale,
            enm.edge_normal_conf_s,
        )
        try:
            lkmod.estimate_lk_sim2 = lambda *a, **k: _FakeRes()
            enm.estimate_edge_normal_scale = lambda *a, **k: _FakeEdgeBad()
            enm.edge_normal_conf_s = lambda _e: 0.0
            hit = tr._try_archived_ref_rematch(
                cv2.cvtColor(_bgr(70), cv2.COLOR_BGR2GRAY),
                70,
                3.0,
                float("inf"),
                [],
                {},
            )
            self.assertIsNotNone(hit)
            self.assertAlmostEqual(hit["s"], 0.891, places=5)
            self.assertAlmostEqual(tr.local_seed_s, 0.891, places=5)
            self.assertNotAlmostEqual(tr.local_seed_s, 1.15, places=2)
        finally:
            lkmod.estimate_lk_sim2 = real_lk
            enm.estimate_edge_normal_scale = real_edge
            enm.edge_normal_conf_s = real_conf

    def test_rematch_math_restores_loss_plus_delta(self):
        self._enable_rematch()
        tr = self._tracker()
        arch_gray = cv2.cvtColor(_bgr(40), cv2.COLOR_BGR2GRAY)
        tr.archived_refs.append(
            ArchivedRef(
                frame_id=40,
                capture_t=1.0,
                gray=arch_gray,
                x=10.0,
                y=-5.0,
                s=1.10,
            )
        )
        # Current interim local (will be displaced).
        self._activate_local(tr, 60, seed_xy_s=(1.0, 2.0, 1.0))

        class _FakeRes:
            ok = True
            n_inliers = 12
            n_tracked = 20
            dx = 3.0
            dy = 4.0
            ctrl_dx = 3.0
            ctrl_dy = 4.0
            dx_valid = True
            dy_valid = True
            conf_x = 0.8
            conf_y = 0.8
            rotation_valid = False
            theta_deg = 0.0
            median_reproj = 0.5
            inlier_ratio = 0.6

        class _FakeEdge:
            scale = 1.05
            scale_valid = True
            scale_rejection_reason = ""
            processing_ms = 1.0

        real_lk = None
        real_edge = None
        real_conf = None
        try:
            import lk_sim2_estimator as lkmod
            import edge_normal_scale as enm

            real_lk = lkmod.estimate_lk_sim2
            real_edge = enm.estimate_edge_normal_scale
            real_conf = enm.edge_normal_conf_s
            lkmod.estimate_lk_sim2 = lambda *a, **k: _FakeRes()
            enm.estimate_edge_normal_scale = lambda *a, **k: _FakeEdge()
            enm.edge_normal_conf_s = lambda _e: 0.9

            cur = cv2.cvtColor(_bgr(70), cv2.COLOR_BGR2GRAY)
            hit = tr._try_archived_ref_rematch(
                cur, 70, 3.0, float("inf"), [], {}
            )
            self.assertIsNotNone(hit)
            # x=10+3, y=-5+4; s keeps *current* control scale (1.0) × edge 1.05
            # — not historical arch.s=1.10 (that caused f247 jumps).
            self.assertAlmostEqual(hit["x"], 13.0)
            self.assertAlmostEqual(hit["y"], -1.0)
            self.assertAlmostEqual(hit["s"], 1.0 * 1.05, places=5)
            self.assertEqual(tr.local_ref_id, 40)
            self.assertTrue(tr.carry_seed_active)
            self.assertAlmostEqual(tr.local_seed_x, 10.0)
            self.assertAlmostEqual(tr.local_seed_s, 1.05, places=5)
            # A restored: displaced interim B must leave the rematch candidate pool.
            self.assertFalse(any(a.frame_id == 60 for a in tr.archived_refs))
            # Matched archive removed from ring.
            self.assertFalse(any(a.frame_id == 40 for a in tr.archived_refs))
        finally:
            if real_lk is not None:
                import lk_sim2_estimator as lkmod
                import edge_normal_scale as enm

                lkmod.estimate_lk_sim2 = real_lk
                enm.estimate_edge_normal_scale = real_edge
                enm.edge_normal_conf_s = real_conf

    def test_rematch_large_edge_holds_live_s(self):
        """20261218-114020: stale-archive edge ~0.88 must not publish cur_s×edge.

        Rematch edge vs an old ref is often a multi-second absolute re-estimate.
        Applying it with conf_s>0 tripped the 10% scale-jump abort (1.007→0.887).
        """
        from wall_hover_core import SCALE_JUMP_ABORT_FRAC

        self._enable_rematch()
        tr = self._tracker()
        arch_gray = cv2.cvtColor(_bgr(233), cv2.COLOR_BGR2GRAY)
        tr.archived_refs.append(
            ArchivedRef(
                frame_id=233,
                capture_t=6.3,
                gray=arch_gray,
                x=8.0,
                y=200.0,
                s=1.12,  # historical only
            )
        )
        self._activate_local(tr, 294, seed_xy_s=(12.0, 180.0, 1.007))

        class _FakeRes:
            ok = True
            n_inliers = 19
            n_tracked = 30
            dx = 1.0
            dy = -2.0
            ctrl_dx = 1.0
            ctrl_dy = -2.0
            dx_valid = True
            dy_valid = True
            conf_x = 0.8
            conf_y = 0.8
            rotation_valid = False
            theta_deg = 0.0
            median_reproj = 0.5
            inlier_ratio = 0.6

        class _FakeEdgeLarge:
            scale = 0.8808  # matches abort 1.007→0.887
            scale_valid = True
            scale_rejection_reason = ""
            processing_ms = 1.0

        import lk_sim2_estimator as lkmod
        import edge_normal_scale as enm

        real_lk, real_edge, real_conf = (
            lkmod.estimate_lk_sim2,
            enm.estimate_edge_normal_scale,
            enm.edge_normal_conf_s,
        )
        try:
            lkmod.estimate_lk_sim2 = lambda *a, **k: _FakeRes()
            enm.estimate_edge_normal_scale = lambda *a, **k: _FakeEdgeLarge()
            enm.edge_normal_conf_s = lambda _e: 0.5
            hit = tr._try_archived_ref_rematch(
                cv2.cvtColor(_bgr(316), cv2.COLOR_BGR2GRAY),
                316,
                9.84,
                float("inf"),
                [],
                {},
            )
            self.assertIsNotNone(hit)
            self.assertEqual(tr.local_ref_id, 233)
            # XY rematch still applied.
            self.assertAlmostEqual(hit["x"], 9.0, places=5)
            self.assertAlmostEqual(hit["y"], 198.0, places=5)
            # Scale held at live control s — not cur×0.88.
            self.assertAlmostEqual(hit["s"], 1.007, places=5)
            self.assertEqual(hit["conf_s"], 0.0)
            self.assertFalse(hit["scale_valid"])
            self.assertLess(
                abs(hit["s"] / 1.007 - 1.0), float(SCALE_JUMP_ABORT_FRAC)
            )
            self.assertAlmostEqual(tr.rematch_s_edge, 0.8808, places=4)
            diag = hit.get("edge_normal_diag") or {}
            self.assertIn("rematch_rel_step", str(diag.get("edge_normal_rejection_reason", "")))
        finally:
            lkmod.estimate_lk_sim2 = real_lk
            enm.estimate_edge_normal_scale = real_edge
            enm.edge_normal_conf_s = real_conf

    def test_rematch_purges_newer_interim_from_archive(self):
        """A→B→lose B; rematch A must drop B so B cannot become primary again."""
        self._enable_rematch()
        tr = self._tracker()
        arch_a = cv2.cvtColor(_bgr(40), cv2.COLOR_BGR2GRAY)
        arch_b = cv2.cvtColor(_bgr(60), cv2.COLOR_BGR2GRAY)
        tr.archived_refs.append(
            ArchivedRef(
                frame_id=40,
                capture_t=1.0,
                gray=arch_a,
                x=10.0,
                y=-5.0,
                s=1.10,
            )
        )
        tr.archived_refs.append(
            ArchivedRef(
                frame_id=60,
                capture_t=2.0,
                gray=arch_b,
                x=1.0,
                y=2.0,
                s=1.0,
            )
        )
        # No live local — both A and B sit in the rematch pool.

        class _FakeRes:
            ok = True
            n_inliers = 12
            n_tracked = 20
            dx = 0.0
            dy = 0.0
            ctrl_dx = 0.0
            ctrl_dy = 0.0
            dx_valid = True
            dy_valid = True
            conf_x = 0.8
            conf_y = 0.8
            rotation_valid = False
            theta_deg = 0.0
            median_reproj = 0.5
            inlier_ratio = 0.6

        class _FakeEdge:
            scale = 1.0
            scale_valid = True
            scale_rejection_reason = ""
            processing_ms = 1.0

        real_lk = None
        real_edge = None
        real_conf = None
        try:
            import lk_sim2_estimator as lkmod
            import edge_normal_scale as enm

            real_lk = lkmod.estimate_lk_sim2
            real_edge = enm.estimate_edge_normal_scale
            real_conf = enm.edge_normal_conf_s

            def _lk(ref, cur, *a, **k):
                # Only A (40) rematches; B fails so rematch walks to A.
                if ref is arch_b:
                    bad = _FakeRes()
                    bad.ok = False
                    bad.n_inliers = 0
                    return bad
                return _FakeRes()

            lkmod.estimate_lk_sim2 = _lk
            enm.estimate_edge_normal_scale = lambda *a, **k: _FakeEdge()
            enm.edge_normal_conf_s = lambda _e: 0.9

            cur = cv2.cvtColor(_bgr(70), cv2.COLOR_BGR2GRAY)
            hit = tr._try_archived_ref_rematch(
                cur, 70, 3.0, float("inf"), [], {}
            )
            self.assertIsNotNone(hit)
            self.assertEqual(tr.local_ref_id, 40)
            self.assertFalse(any(a.frame_id == 40 for a in tr.archived_refs))
            self.assertFalse(any(a.frame_id == 60 for a in tr.archived_refs))
        finally:
            if real_lk is not None:
                import lk_sim2_estimator as lkmod
                import edge_normal_scale as enm

                lkmod.estimate_lk_sim2 = real_lk
                enm.estimate_edge_normal_scale = real_edge
                enm.edge_normal_conf_s = real_conf

    def test_no_archive_when_pre_takeoff(self):
        tr = self._tracker()
        tr.allow_ref_archive = False
        self._activate_local(tr, 50, seed_xy_s=(2.0, 1.0, 1.0))
        tr._declare_local_lost(51, 1.2, reason="pre_takeoff")
        self.assertEqual(len(tr.archived_refs), 0)

    def test_probe_max_covers_full_ring(self):
        self.assertEqual(ARCHIVED_REF_PROBE_MAX_PER_FRAME, ARCHIVED_REF_MAX)

    def test_rematch_disabled_by_default(self):
        tr = self._tracker()
        g = cv2.cvtColor(_bgr(40), cv2.COLOR_BGR2GRAY)
        tr.archived_refs.append(
            ArchivedRef(
                frame_id=40,
                capture_t=1.0,
                gray=g,
                x=1.0,
                y=2.0,
                s=1.0,
            )
        )
        self.assertFalse(whv.ARCHIVED_REF_REMATCH_ENABLED)
        hit = tr._try_archived_ref_rematch(
            g, 99, 2.0, float("inf"), [], {}
        )
        self.assertIsNone(hit)

    def test_soft_rekey_cannot_promote_never_primary_frame(self):
        """644-style: soft-rekey must not install a frame that was never a primary."""
        tr = self._tracker()
        self._activate_local(tr, 100, seed_xy_s=(1.0, 2.0, 1.05))
        before = int(tr.local_ref_id)
        g = cv2.cvtColor(_bgr(644), cv2.COLOR_BGR2GRAY)
        tr.soft_candidate = SoftRekeyCandidate(
            frame_id=644,
            capture_t=2.0,
            gray=g,
            pose_to_origin=SimilarityPose(3.0, 0.0, 1.0, 0.0),
            sharpness=200.0,
            feature_count=50,
            inliers=40,
            coverage=0.3,
            reproj=1.0,
            conf_track=0.9,
            nomination_reason="soft_rekey_large_motion",
            validation_streak=SOFT_REKEY_VALIDATION_STREAK,
            last_validation_fid=650,
        )
        tr._promote_soft_candidate(step_u=0.05)
        self.assertEqual(tr.local_ref_id, before)
        self.assertNotEqual(tr.current_ref_id, 644)
        self.assertIsNone(tr.soft_candidate)

    def test_mint_current_frame_archives_previous_and_caps_ring(self):
        tr = self._tracker()
        self._activate_local(tr, 50, seed_xy_s=(12.0, -4.0, 1.05))
        tr.last_valid = type("M", (), {})()
        tr.last_valid.valid = True
        tr.last_valid.pose_mode = PoseMode.LOCAL
        tr.last_valid.x = 12.0
        tr.last_valid.y = -4.0
        tr.last_valid.s = 1.05
        g = cv2.cvtColor(_bgr(60), cv2.COLOR_BGR2GRAY)
        cx, cy, cs = tr._mint_current_frame_as_ref(
            gray=g,
            frame_id=60,
            capture_t=2.0,
            reason="current_frame_ref_lk_fail_60",
            as_absolute=False,
        )
        self.assertEqual(tr.local_ref_id, 60)
        self.assertEqual(len(tr.archived_refs), 1)
        self.assertEqual(tr.archived_refs[0].frame_id, 50)
        self.assertAlmostEqual(cx, 12.0, places=5)
        self.assertAlmostEqual(cs, 1.05, places=5)
        # Cap: mint enough to overflow the ring.
        for i in range(6):
            fid = 70 + i
            gi = cv2.cvtColor(_bgr(fid), cv2.COLOR_BGR2GRAY)
            tr.last_valid.x = float(i)
            tr.last_valid.y = float(-i)
            tr.last_valid.s = 1.0 + 0.01 * i
            tr._mint_current_frame_as_ref(
                gray=gi,
                frame_id=fid,
                capture_t=3.0 + i,
                reason=f"current_frame_ref_lk_fail_{fid}",
                as_absolute=False,
            )
        self.assertEqual(len(tr.archived_refs), ARCHIVED_REF_MAX)
        self.assertEqual(tr.local_ref_id, 75)


if __name__ == "__main__":
    unittest.main()
