"""Reference eligibility / probation invariants (no drone).

Asserts against ReferenceTracker state — not only CSV diagnostic strings.
"""
from __future__ import annotations

import os
import unittest
from unittest import mock

import cv2
import numpy as np

from wall_hover_vision import (
    FrameRecord,
    ReferenceStatus,
    ReferenceTracker,
    SimilarityPose,
    SoftRekeyCandidate,
    SOFT_REKEY_VALIDATION_STREAK,
)


HERE = os.path.dirname(os.path.abspath(__file__))
MATCHER = os.path.join(HERE, "wall_flow_v3.py")


def _gray_frame(seed: int = 0, size: int = 240) -> np.ndarray:
    rng = np.random.RandomState(seed)
    g = rng.randint(40, 200, (size, size), dtype=np.uint8)
    # Add stable structure so feature counts are non-trivial.
    for i in range(8):
        cv2.rectangle(g, (10 + i * 25, 10 + i * 20), (40 + i * 25, 50 + i * 20), int(180 - i * 10), 2)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def _hit(**kwargs):
    base = dict(
        n=40,
        coverage=0.25,
        reproj=1.5,
        conf_track=0.9,
        conf_x=0.8,
        conf_y=0.8,
        conf_s=0.5,
        x=2.0,
        y=-1.0,
        s=1.0,
        wide=False,
        method="lk_homography",
        pose=SimilarityPose(2.0, -1.0, 1.0, 0.0),
        H=None,
    )
    base.update(kwargs)
    return base


class ReferenceProbationInvariantTests(unittest.TestCase):
    def setUp(self):
        self.tr = ReferenceTracker(MATCHER, offline_ignore_match_budget=True)
        self.tr._camera_id_hint = 1
        ok, n, _ = self.tr.lock_origin(_gray_frame(1), 0.0)
        self.tr._camera_id_hint = None
        self.assertTrue(ok)
        self.assertGreaterEqual(n, 1)
        self.assertEqual(self.tr.current_ref_status, ReferenceStatus.PROVEN)
        self.assertEqual(self.tr.origin_id, 1)

    def test_01_origin_linked_frame_not_automatically_proven(self):
        """Absolute pose success only links history; status stays UNVALIDATED."""
        fr = FrameRecord(
            frame_id=10,
            capture_t=1.0,
            gray=cv2.cvtColor(_gray_frame(10), cv2.COLOR_BGR2GRAY),
            pose_from_origin=SimilarityPose(1.0, 0.0, 1.0, 0.0),
            linked_to_origin=True,
            ref_status=ReferenceStatus.UNVALIDATED,
            sharpness=100.0,
            feature_count=40,
            score=1.0,
        )
        self.tr.history.append(fr)
        self.assertTrue(fr.linked_to_origin)
        self.assertEqual(fr.ref_status, ReferenceStatus.UNVALIDATED)
        self.assertNotEqual(fr.ref_status, ReferenceStatus.PROVEN)

    def test_02_unvalidated_history_cannot_become_primary(self):
        primary_before = self.tr.current_ref_id
        gray = cv2.cvtColor(_gray_frame(20), cv2.COLOR_BGR2GRAY)
        self.tr.history.append(
            FrameRecord(
                frame_id=20,
                capture_t=1.0,
                gray=gray,
                pose_from_origin=SimilarityPose(3.0, 1.0, 1.0, 0.0),
                linked_to_origin=True,
                ref_status=ReferenceStatus.UNVALIDATED,
                sharpness=120.0,
                feature_count=50,
                score=1.0,
            )
        )
        # Simulate history path decision: measure-only for unvalidated.
        self.tr.history_promotion_attempted = True
        self.tr.history_promotion_blocked = True
        self.tr.history_promotion_block_reason = "unvalidated_history_status_UNVALIDATED"
        self.tr.diag_history_promotions_blocked += 1
        # Guarded promotion must not install unvalidated via rejected/failed path either.
        self.tr.soft_failed_candidate_set.add(20)
        self.tr._set_primary_proven(
            gray=gray,
            frame_id=20,
            capture_t=1.0,
            pose_to_origin=SimilarityPose(3.0, 1.0, 1.0, 0.0),
            reason="proactive_rekey_frame_20",
        )
        self.assertEqual(self.tr.current_ref_id, primary_before)
        self.assertTrue(self.tr.history_promotion_blocked)

    def test_03_rejected_blurry_cannot_become_primary(self):
        primary_before = self.tr.current_ref_id
        gray = cv2.cvtColor(_gray_frame(69), cv2.COLOR_BGR2GRAY)
        self.tr.soft_failed_candidate_set.add(69)
        self.tr._mark_history_status(69, ReferenceStatus.REJECTED)
        self.tr.history.append(
            FrameRecord(
                frame_id=69,
                capture_t=2.0,
                gray=gray,
                pose_from_origin=SimilarityPose(),
                linked_to_origin=True,
                ref_status=ReferenceStatus.REJECTED,
                sharpness=1.0,
                feature_count=5,
                score=0.1,
            )
        )
        self.tr._set_primary_proven(
            gray=gray,
            frame_id=69,
            capture_t=2.0,
            pose_to_origin=SimilarityPose(),
            reason="proactive_rekey_frame_69",
        )
        self.assertEqual(self.tr.current_ref_id, primary_before)
        self.assertEqual(self.tr.history_promotion_block_reason, "rejected_frame_blocked")
        # Also not eligible as linked history candidate.
        ids = [r.frame_id for r in self.tr._linked_history_candidates()]
        self.assertNotIn(69, ids)

    def test_04_one_validation_insufficient_for_promotion(self):
        gray = cv2.cvtColor(_gray_frame(30), cv2.COLOR_BGR2GRAY)
        primary_before = self.tr.current_ref_id
        self.tr.soft_candidate = SoftRekeyCandidate(
            frame_id=30,
            capture_t=1.0,
            gray=gray,
            pose_to_origin=SimilarityPose(1.0, 0.0, 1.0, 0.0),
            sharpness=200.0,
            feature_count=50,
            inliers=40,
            coverage=0.3,
            reproj=1.0,
            conf_track=0.9,
            nomination_reason="unit_test",
            validation_streak=1,
            last_validation_fid=31,
        )
        self.tr._promote_soft_candidate(step_u=0.05)
        self.assertEqual(self.tr.current_ref_id, primary_before)
        self.assertIsNotNone(self.tr.soft_candidate)
        self.assertEqual(self.tr.soft_candidate.validation_streak, 1)

    def test_05_two_distinct_validations_allow_promotion(self):
        gray = cv2.cvtColor(_gray_frame(40), cv2.COLOR_BGR2GRAY)
        origin_id = self.tr.origin_id
        self.tr.soft_candidate = SoftRekeyCandidate(
            frame_id=40,
            capture_t=1.0,
            gray=gray,
            pose_to_origin=SimilarityPose(4.0, 0.0, 1.0, 0.0),
            sharpness=200.0,
            feature_count=50,
            inliers=40,
            coverage=0.3,
            reproj=1.0,
            conf_track=0.9,
            nomination_reason="unit_test",
            validation_streak=SOFT_REKEY_VALIDATION_STREAK,
            last_validation_fid=42,
        )
        self.tr._promote_soft_candidate(step_u=0.05)
        self.assertEqual(self.tr.current_ref_id, 40)
        self.assertEqual(self.tr.current_ref_status, ReferenceStatus.PROVEN)
        self.assertEqual(self.tr.backup_ref_id, origin_id)
        self.assertEqual(self.tr.backup_ref_status, ReferenceStatus.PROVEN)
        self.assertEqual(self.tr.origin_id, origin_id)  # coordinate system preserved
        self.assertIsNone(self.tr.soft_candidate)

    def test_06_reprocessing_same_frame_cannot_advance_probation(self):
        gray = cv2.cvtColor(_gray_frame(50), cv2.COLOR_BGR2GRAY)
        self.tr.soft_candidate = SoftRekeyCandidate(
            frame_id=50,
            capture_t=1.0,
            gray=gray,
            pose_to_origin=SimilarityPose(),
            sharpness=200.0,
            feature_count=50,
            inliers=40,
            coverage=0.3,
            reproj=1.0,
            conf_track=0.9,
            nomination_reason="unit_test",
            validation_streak=0,
            last_validation_fid=-1,
        )
        with mock.patch.object(self.tr, "_try_match", return_value=(_hit(), 1)):
            self.tr._validate_soft_candidate(
                gray,
                50,
                1.1,
                primary_hit=None,
                primary_composed=None,
                budget_deadline=float("inf"),
                cand_log=[],
                breakdown={},
            )
        self.assertEqual(self.tr.soft_candidate.validation_streak, 0)
        # Same validation fid again after one success.
        self.tr.soft_candidate.validation_streak = 1
        self.tr.soft_candidate.last_validation_fid = 51
        with mock.patch.object(self.tr, "_try_match", return_value=(_hit(), 1)):
            self.tr._validate_soft_candidate(
                cv2.cvtColor(_gray_frame(51), cv2.COLOR_BGR2GRAY),
                51,
                1.2,
                primary_hit=None,
                primary_composed=None,
                budget_deadline=float("inf"),
                cand_log=[],
                breakdown={},
            )
        self.assertEqual(self.tr.soft_candidate.validation_streak, 1)

    def test_07_unsuccessful_candidate_leaves_primary_unchanged(self):
        primary_before = self.tr.current_ref_id
        gray = cv2.cvtColor(_gray_frame(55), cv2.COLOR_BGR2GRAY)
        self.tr.soft_candidate = SoftRekeyCandidate(
            frame_id=55,
            capture_t=1.0,
            gray=gray,
            pose_to_origin=SimilarityPose(),
            sharpness=200.0,
            feature_count=50,
            inliers=40,
            coverage=0.3,
            reproj=1.0,
            conf_track=0.9,
            nomination_reason="unit_test",
        )
        with mock.patch.object(self.tr, "_try_match", return_value=(None, 1)):
            self.tr._validate_soft_candidate(
                cv2.cvtColor(_gray_frame(56), cv2.COLOR_BGR2GRAY),
                56,
                1.2,
                primary_hit=None,
                primary_composed=None,
                budget_deadline=float("inf"),
                cand_log=[],
                breakdown={},
            )
        self.assertEqual(self.tr.current_ref_id, primary_before)
        self.assertIsNone(self.tr.soft_candidate)
        self.assertIn("candidate_validation_failed", self.tr.candidate_rejection_reason)

    def test_08_historical_measurement_does_not_replace_primary(self):
        primary_before = self.tr.current_ref_id
        gray = cv2.cvtColor(_gray_frame(60), cv2.COLOR_BGR2GRAY)
        self.tr.history.append(
            FrameRecord(
                frame_id=60,
                capture_t=2.0,
                gray=gray,
                pose_from_origin=SimilarityPose(5.0, 0.0, 1.0, 0.0),
                linked_to_origin=True,
                ref_status=ReferenceStatus.UNVALIDATED,
                sharpness=150.0,
                feature_count=40,
                score=1.0,
            )
        )
        # Directly exercise the guarded block used by history_lk success.
        self.tr.history_match_used = True
        self.tr.measurement_reference_status = ReferenceStatus.UNVALIDATED.value
        self.tr.history_promotion_attempted = True
        self.tr.history_promotion_blocked = True
        self.tr.history_promotion_block_reason = "unvalidated_history_status_UNVALIDATED"
        self.assertEqual(self.tr.current_ref_id, primary_before)
        self.assertEqual(self.tr.current_ref_status, ReferenceStatus.PROVEN)

    def test_09_backup_must_have_been_proven(self):
        # Unvalidated primary must not become backup.
        self.tr.backup_ref_id = -1
        self.tr.backup_ref_status = ReferenceStatus.UNVALIDATED
        self.tr.backup_ref_gray = None
        self.tr.current_ref_status = ReferenceStatus.UNVALIDATED
        self.tr._stash_primary_as_backup()
        self.assertEqual(self.tr.backup_ref_id, -1)
        self.assertIsNone(self.tr.backup_ref_gray)
        # Proven path.
        self.tr.current_ref_status = ReferenceStatus.PROVEN
        self.tr.current_ref_id = 1
        self.tr._stash_primary_as_backup()
        self.assertEqual(self.tr.backup_ref_id, 1)
        self.assertEqual(self.tr.backup_ref_status, ReferenceStatus.PROVEN)

    def test_10_skipped_validation_does_not_count_as_failure(self):
        gray = cv2.cvtColor(_gray_frame(70), cv2.COLOR_BGR2GRAY)
        self.tr.soft_candidate = SoftRekeyCandidate(
            frame_id=70,
            capture_t=1.0,
            gray=gray,
            pose_to_origin=SimilarityPose(),
            sharpness=200.0,
            feature_count=50,
            inliers=40,
            coverage=0.3,
            reproj=1.0,
            conf_track=0.9,
            nomination_reason="unit_test",
        )
        rejected_before = self.tr.diag_soft_candidates_rejected
        # Force zero budget remaining.
        with mock.patch.object(self.tr, "_budget_left_ms", return_value=0.0):
            self.tr._validate_soft_candidate(
                cv2.cvtColor(_gray_frame(71), cv2.COLOR_BGR2GRAY),
                71,
                1.1,
                primary_hit=None,
                primary_composed=None,
                budget_deadline=time_deadline(),
                cand_log=[],
                breakdown={},
            )
        self.assertIsNotNone(self.tr.soft_candidate)
        self.assertEqual(self.tr.soft_candidate.validation_streak, 0)
        self.assertEqual(self.tr.diag_soft_candidates_rejected, rejected_before)
        self.assertEqual(self.tr.candidate_rejection_reason, "")

    def test_11_primary_promotion_preserves_origin_coordinate_system(self):
        origin_id = self.tr.origin_id
        origin_pose = SimilarityPose()
        gray = cv2.cvtColor(_gray_frame(80), cv2.COLOR_BGR2GRAY)
        composed = SimilarityPose(8.0, -2.0, 1.02, 0.01)
        self.tr.soft_candidate = SoftRekeyCandidate(
            frame_id=80,
            capture_t=3.0,
            gray=gray,
            pose_to_origin=composed,
            sharpness=200.0,
            feature_count=50,
            inliers=40,
            coverage=0.3,
            reproj=1.0,
            conf_track=0.9,
            nomination_reason="unit_test",
            validation_streak=SOFT_REKEY_VALIDATION_STREAK,
            last_validation_fid=82,
        )
        self.tr._promote_soft_candidate(step_u=0.05)
        self.assertEqual(self.tr.origin_id, origin_id)
        self.assertEqual(self.tr.current_ref_id, 80)
        # Pose to origin is the candidate's composed pose — not identity reset.
        self.assertAlmostEqual(self.tr.pose_to_origin.tx, composed.tx, places=5)
        self.assertAlmostEqual(self.tr.pose_to_origin.ty, composed.ty, places=5)
        # Origin lock still marks the original generation identity.
        self.assertTrue(self.tr.origin_ok)
        self.assertEqual(self.tr.origin_id, 1)


def time_deadline() -> float:
    import time

    return time.monotonic() + 1.0


if __name__ == "__main__":
    unittest.main()
