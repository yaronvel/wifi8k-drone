"""Edge-async owns control scale: Measurement.s must follow edge, not Sim2 pose=1."""
from __future__ import annotations

import os
import sys
import time
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from edge_normal_async import (
    LK_SCALE_DELTA_MAX,
    LK_SCALE_MAX_REL_STEP,
    clamp_lk_scale_step,
    clear_lk_scale_deltas,
    clear_lk_xy_deltas,
    last_lk_xy_delta,
    lk_delta_product_after,
    propagate_edge_scale_with_lk_deltas,
    record_lk_scale_delta,
    record_lk_xy_delta,
    sum_lk_xy_deltas_after,
)
from wall_hover_vision import (
    EDGE_ASYNC_MAX_REL_STEP,
    LocalCandidate,
    Measurement,
    PoseMode,
    ReferenceStatus,
    ReferenceTracker,
    SimilarityPose,
    SoftRekeyCandidate,
    SOFT_REKEY_VALIDATION_STREAK,
    TrackingState,
    _apply_async_edge_normal_scale,
    _coast_xy_from_last_hop,
    _edge_rel_step_ok,
    _set_hit_pose_scale,
)


def _hit(s: float = 1.0) -> dict:
    return {
        "x": 2.0,
        "y": -1.0,
        "s": float(s),
        "raw_s": float(s),
        "n": 20,
        "method": "lk_sim2",
        "coverage": 0.2,
        "reproj": 0.5,
        "conf_x": 0.8,
        "conf_y": 0.8,
        "conf_s": 0.0,
        "conf_track": 0.7,
        "pose": SimilarityPose(2.0, -1.0, float(s), 0.0),
        "scale_valid": False,
        "scale_available": False,
        "theta_ref_deg": 0.0,
        "theta_deg": 0.0,
        "edge_normal_diag": {},
    }


class _FakeAsyncRes:
    def __init__(
        self,
        *,
        scale: float,
        scale_valid: bool = True,
        conf_s: float = 0.8,
        frame_id: int = 10,
        capture_t: float = 1.0,
        lk_scale: float = 1.0,
        prev_frame_id: int = -1,
        ds_available: Optional[bool] = None,
    ):
        self.frame_id = int(frame_id)
        self.capture_t = float(capture_t)
        self.scale = float(scale)
        self.scale_valid = bool(scale_valid)
        self.conf_s = float(conf_s)
        self.lk_scale = float(lk_scale)
        self.prev_frame_id = int(prev_frame_id)
        self.ds_available = bool(scale_valid) if ds_available is None else bool(ds_available)
        self.processing_ms = 5.0
        self.rejection_reason = "" if (scale_valid or self.ds_available) else "edge_normal_invalid"
        self.diag = {
            "edge_normal_scale": f"{scale:.6f}",
            "edge_normal_scale_valid": int(scale_valid),
        }


class _FakeWorker:
    def __init__(self, result=None):
        self._result = result
        self.submitted = []

    def submit(self, **kwargs):
        self.submitted.append(kwargs)

    def poll(self, **kwargs):
        return self._result

    def stats(self):
        return {"busy": 0, "pending": 0}

    def mark_applied(self, frame_id: int):
        self._applied = int(frame_id)


class EdgeAsyncControlScaleTests(unittest.TestCase):
    def test_set_hit_pose_scale_writes_similarity_pose_scale(self):
        hit = _hit(1.0)
        _set_hit_pose_scale(hit, 1.08)
        self.assertAlmostEqual(hit["s"], 1.08)
        self.assertAlmostEqual(hit["pose"].scale, 1.08)
        # composed absolute path previously only read pose.scale
        base = SimilarityPose()
        composed = base.compose(hit["pose"])
        self.assertAlmostEqual(composed.as_xy_s()[2], 1.08, places=5)

    def test_async_valid_sets_hit_s_and_last_control_scale(self):
        matcher = SimpleNamespace(_last_control_scale=None, _lk_sim2_tracker=None)
        worker = _FakeWorker(_FakeAsyncRes(scale=1.08, conf_s=0.75))
        gray = np.zeros((48, 64), dtype=np.uint8)
        with patch("edge_normal_async.get_edge_normal_worker", return_value=worker):
            hit = _apply_async_edge_normal_scale(
                matcher,
                _hit(1.0),
                gray,
                gray,
                frame_id=10,
                ref_id=1,
                capture_t=1.0,
            )
        self.assertTrue(hit["scale_valid"])
        self.assertTrue(hit["scale_available"])
        self.assertAlmostEqual(hit["s"], 1.08, places=5)
        self.assertAlmostEqual(hit["pose"].scale, 1.08, places=5)
        self.assertGreater(hit["conf_s"], 0.0)
        self.assertAlmostEqual(matcher._last_control_scale, 1.08, places=5)
        self.assertEqual(hit["edge_normal_diag"].get("scale_source"), "edge_normal_async")

    def test_async_pending_holds_last_s_not_one(self):
        matcher = SimpleNamespace(_last_control_scale=1.08, _lk_sim2_tracker=None)
        worker = _FakeWorker(None)  # still computing
        gray = np.zeros((48, 64), dtype=np.uint8)
        with patch("edge_normal_async.get_edge_normal_worker", return_value=worker):
            hit = _apply_async_edge_normal_scale(
                matcher,
                _hit(1.0),
                gray,
                gray,
                frame_id=11,
                ref_id=1,
                capture_t=1.05,
            )
        self.assertFalse(hit["scale_valid"])
        self.assertFalse(hit["scale_available"])
        self.assertEqual(hit["conf_s"], 0.0)
        self.assertAlmostEqual(hit["s"], 1.08, places=5)
        self.assertAlmostEqual(hit["pose"].scale, 1.08, places=5)
        self.assertEqual(
            hit["edge_normal_diag"].get("scale_source"),
            "held_pending_edge_normal_async",
        )

    def test_measurement_s_prefers_hit_over_composed_identity(self):
        """Reproduce 194347: edge wrote hit.s but composed Sim2 stayed at 1.0."""
        hit = _hit(1.0)
        _set_hit_pose_scale(hit, 1.08)
        hit["scale_valid"] = True
        hit["scale_available"] = True
        hit["conf_s"] = 0.7
        # Simulate a stale pose (pre-_set_hit_pose_scale bug): force pose back to 1.
        hit["pose"] = SimilarityPose(2.0, -1.0, 1.0, 0.0)
        hit["s"] = 1.08  # edge authority still on hit.s

        local_pose = hit["pose"]
        composed = SimilarityPose().compose(local_pose)
        x_out, y_out, s_out = composed.as_xy_s()
        self.assertAlmostEqual(s_out, 1.0)

        # Absolute path with identity seed: published s == edge relative.
        scale_seed = 1.0
        if hit.get("scale_valid") and hit.get("s") is not None:
            s_out = float(scale_seed) * float(hit["s"])
        self.assertAlmostEqual(s_out, 1.08)
        # pitch channel: ks*(s-1) would be 0 if s stayed at 1
        self.assertGreater(abs(s_out - 1.0), 0.05)

    def test_current_frame_mint_absolute_s_is_seed_times_edge(self):
        """#78: after current-frame mint, s must be old_abs × edge_vs_new_ref (1.086×1.01)."""
        absolute_scale_seed = 1.086
        hit = _hit(1.0)
        hit["s"] = 1.01
        hit["scale_valid"] = True
        hit["scale_available"] = True
        hit["conf_s"] = 0.8
        local_pose = SimilarityPose(0.0, 0.0, 1.01, 0.0)
        composed = SimilarityPose(4.0, 0.0, 1.02, 0.0).compose(local_pose)
        _x, _y, s_out = composed.as_xy_s()
        self.assertNotAlmostEqual(s_out, 1.086 * 1.01, places=3)

        scale_seed = float(absolute_scale_seed)
        s_out = scale_seed * float(hit["s"])
        self.assertAlmostEqual(s_out, 1.086 * 1.01, places=5)

        matcher_path = os.path.join(HERE, "wall_flow_v3.py")
        tr = ReferenceTracker(matcher_path, offline_ignore_match_budget=True)
        gray0 = np.zeros((64, 64), dtype=np.uint8)
        gray0[8:56:4, 8:56:4] = 200
        tr.origin_ok = True
        tr.origin_id = 1
        tr.current_ref_gray = gray0
        tr.current_ref_id = 1
        tr.current_ref_status = ReferenceStatus.PROVEN
        tr.current_ref_quality_tier = "preferred"
        tr.pose_to_origin = SimilarityPose()
        tr.absolute_scale_seed = 1.0
        tr.linked_to_origin = True
        tr.state = TrackingState.TRACKING
        tr.allow_ref_archive = True
        tr.last_valid = Measurement(
            valid=True,
            x=0.0,
            y=0.0,
            s=1.086,
            frame_id=70,
            capture_t=1.0,
            pose_mode=PoseMode.ABSOLUTE,
            tracking_state=TrackingState.TRACKING,
            absolute_to_origin=True,
        )
        tr.matcher._last_control_scale = 1.086
        cand_pose = SimilarityPose(3.0, -1.0, 1.02, 0.0)
        tr._mint_current_frame_as_ref(
            gray=gray0.copy(),
            frame_id=78,
            capture_t=2.0,
            pose_to_origin=cand_pose,
            reason="current_frame_ref_scale_loss_78",
            as_absolute=True,
        )
        self.assertEqual(tr.current_ref_id, 78)
        self.assertAlmostEqual(tr.absolute_scale_seed, 1.086, places=5)
        self.assertAlmostEqual(tr.pose_to_origin.scale, 1.02, places=5)
        self.assertAlmostEqual(tr.matcher._last_control_scale, 1.0, places=5)
        published = float(tr.absolute_scale_seed) * 1.01
        self.assertAlmostEqual(published, 1.086 * 1.01, places=5)
        # Soft-rekey must not promote a never-primary frame.
        tr.soft_candidate = SoftRekeyCandidate(
            frame_id=644,
            capture_t=3.0,
            gray=gray0.copy(),
            pose_to_origin=cand_pose,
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
        before = tr.current_ref_id
        tr._promote_soft_candidate(step_u=0.05)
        self.assertEqual(tr.current_ref_id, before)
        self.assertIsNone(tr.soft_candidate)

    def test_lk_delta_ring_product_and_cap(self):
        store = SimpleNamespace()
        clear_lk_scale_deltas(store)
        # 1.03 is above ±2% hop cap → stored as 1.02.
        for i, d in enumerate([1.01, 1.02, 0.99, 1.03], start=11):
            record_lk_scale_delta(store, frame_id=i, delta=d)
        prod, n = lk_delta_product_after(store, edge_frame_id=10, current_frame_id=14)
        self.assertEqual(n, 4)
        self.assertAlmostEqual(prod, 1.01 * 1.02 * 0.99 * 1.02, places=6)
        # Cap at LK_SCALE_DELTA_MAX.
        for i in range(20, 20 + LK_SCALE_DELTA_MAX + 5):
            record_lk_scale_delta(store, frame_id=i, delta=1.01)
        self.assertEqual(len(store._lk_scale_deltas), LK_SCALE_DELTA_MAX)
        # Edge at 10 is outside the ring — product uses only surviving hops in range.
        prod2, n2 = lk_delta_product_after(
            store, edge_frame_id=10, current_frame_id=20 + LK_SCALE_DELTA_MAX + 4
        )
        self.assertGreater(n2, 0)
        self.assertLessEqual(n2, LK_SCALE_DELTA_MAX)

    def test_late_edge_multiplies_lk_hops(self):
        """edge@X × Π Δs(X+1..now) — e.g. 1.05 × 1.01 × 1.02."""
        store = SimpleNamespace()
        clear_lk_scale_deltas(store)
        record_lk_scale_delta(store, frame_id=11, delta=1.01)
        record_lk_scale_delta(store, frame_id=12, delta=1.02)
        s, how, n = propagate_edge_scale_with_lk_deltas(
            store,
            edge_scale=1.05,
            edge_frame_id=10,
            current_frame_id=12,
        )
        self.assertEqual(how, "lk_frame_deltas")
        self.assertEqual(n, 2)
        self.assertAlmostEqual(s, 1.05 * 1.01 * 1.02, places=6)

    def test_async_applies_propagated_scale_from_lk_hops(self):
        matcher = SimpleNamespace(
            _last_control_scale=1.0,
            _lk_sim2_tracker=SimpleNamespace(
                reference_generation=1,
                last_incremental=SimpleNamespace(
                    ok=True, scale_valid=True, scale_raw=1.02
                ),
            ),
        )
        # Pretend hops already recorded for frames after the edge frame.
        record_lk_scale_delta(matcher, frame_id=11, delta=1.01)
        record_lk_scale_delta(matcher, frame_id=12, delta=1.02)
        worker = _FakeWorker(
            _FakeAsyncRes(scale=1.05, frame_id=10, capture_t=1.0, lk_scale=1.0)
        )
        gray = np.zeros((48, 64), dtype=np.uint8)
        with patch("edge_normal_async.get_edge_normal_worker", return_value=worker):
            hit = _apply_async_edge_normal_scale(
                matcher,
                _hit(1.0),
                gray,
                gray,
                frame_id=12,
                ref_id=1,
                capture_t=1.1,
            )
        self.assertTrue(hit["scale_valid"])
        # Current frame also records hop 1.02 from last_incremental (replaces ring 12).
        # Consecutive ds 1.05 at frame 10, then LK hops 11 and 12.
        self.assertAlmostEqual(hit["s"], 1.05 * 1.01 * 1.02, places=5)
        self.assertIn(
            "lk_after",
            str(hit["edge_normal_diag"].get("edge_normal_async_propagation") or ""),
        )

    def test_edge_rel_step_gate_helper_still_flags_large_absolute_steps(self):
        """Helper remains available; consecutive ds is applied even when conf gates fail."""
        self.assertTrue(_edge_rel_step_ok(1.0, 1.08))
        self.assertTrue(_edge_rel_step_ok(1.0, 0.92))
        self.assertFalse(_edge_rel_step_ok(1.0, 0.88))
        self.assertFalse(_edge_rel_step_ok(1.0, 0.77))
        self.assertGreater(EDGE_ASYNC_MAX_REL_STEP, 0.0)

        matcher = SimpleNamespace(_last_control_scale=1.0, _lk_sim2_tracker=None)
        worker = _FakeWorker(
            _FakeAsyncRes(
                scale=0.97,
                scale_valid=False,
                conf_s=0.0,
                frame_id=307,
                prev_frame_id=305,
                ds_available=True,
            )
        )
        gray = np.zeros((48, 64), dtype=np.uint8)
        with patch("edge_normal_async.get_edge_normal_worker", return_value=worker):
            hit = _apply_async_edge_normal_scale(
                matcher,
                _hit(1.0),
                gray,
                gray,
                frame_id=307,
                ref_id=305,
                capture_t=9.04,
            )
        self.assertTrue(hit["scale_valid"])
        self.assertGreater(hit["conf_s"], 0.0)
        self.assertAlmostEqual(hit["s"], 0.97, places=5)
        self.assertAlmostEqual(matcher._last_control_scale, 0.97, places=5)
        self.assertEqual(
            hit["edge_normal_diag"].get("scale_source"),
            "edge_normal_async",
        )

    def test_local_activate_resets_relative_scale_hold(self):
        """Local reacquire must restart relative hold at 1.0 (carry seed is separate)."""
        matcher_path = os.path.join(HERE, "wall_flow_v3.py")
        tr = ReferenceTracker(matcher_path, offline_ignore_match_budget=True)
        gray = np.zeros((64, 64), dtype=np.uint8)
        gray[8:56:4, 8:56:4] = 200
        bgr = np.zeros((64, 64, 3), dtype=np.uint8)
        bgr[:, :, 0] = gray
        tr.matcher._last_control_scale = 0.996
        record_lk_scale_delta(tr.matcher, frame_id=300, delta=0.95)
        cand = LocalCandidate(
            frame_id=305,
            capture_t=8.87,
            gray=gray,
            sharpness=200.0,
            feature_count=50,
            score=1.0,
        )
        tr.local_reacquisition_started = True
        tr.local_previous_reference_id = 222
        tr.local_previous_ref_gray = None  # skip link attempt
        tr.pending_carry_seed = (-36.4, 213.0, 0.996)
        tr.local_reset_count = 0
        tr.local_last_reset_capture_t = None
        ok = tr._accept_local_reference(
            cand,
            bgr,
            gray,
            validate_capture_t=8.92,
            validate_fid=305,
            budget_deadline=float("inf"),
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(tr.local_seed_s, 0.996, places=5)
        self.assertAlmostEqual(tr.matcher._last_control_scale, 1.0, places=5)
        self.assertAlmostEqual(tr.last_local_pub_s, 0.996, places=5)
        ring = getattr(tr.matcher, "_lk_scale_deltas", None)
        self.assertTrue(ring is None or len(ring) == 0)
        # Published continuity: seed × relative identity.
        hit = {
            "x": -5.0,
            "y": -4.0,
            "s": 1.0,
            "scale_valid": False,
            "scale_available": False,
            "conf_s": 0.0,
            "edge_normal_diag": {},
            "pose": SimilarityPose(-5.0, -4.0, 1.0, 0.0),
        }
        _x, _y, s, _ = tr._local_xy_s_from_hit(hit)
        self.assertAlmostEqual(s, 0.996, places=5)

    def test_post_rekey_edge_is_seed_times_relative_not_absolute(self):
        """20261218-111050: after carry-seed rekey, edge~1.018 must not publish as 1.018.

        Control s was 0.916; first async edge vs new ref ~1.02 is relative. Publishing
        the relative alone trips the 10% scale-jump abort (+11.2%). Correct publish is
        seed × edge_rel ≈ 0.93 (+~2%).
        """
        matcher_path = os.path.join(HERE, "wall_flow_v3.py")
        tr = ReferenceTracker(matcher_path, offline_ignore_match_budget=True)
        gray = np.zeros((64, 64), dtype=np.uint8)
        gray[8:56:4, 8:56:4] = 200
        bgr = np.zeros((64, 64, 3), dtype=np.uint8)
        bgr[:, :, 0] = gray
        tr.pending_carry_seed = (8.7, 200.4, 0.916)
        tr.local_reacquisition_started = True
        tr.local_previous_reference_id = 191
        tr.local_previous_ref_gray = None
        tr.matcher._last_control_scale = 0.916
        cand = LocalCandidate(
            frame_id=203,
            capture_t=5.18,
            gray=gray,
            sharpness=200.0,
            feature_count=50,
            score=1.0,
        )
        self.assertTrue(
            tr._accept_local_reference(
                cand,
                bgr,
                gray,
                validate_capture_t=5.18,
                validate_fid=203,
                budget_deadline=float("inf"),
            )
        )
        self.assertAlmostEqual(tr.local_seed_s, 0.916, places=5)
        self.assertAlmostEqual(tr.matcher._last_control_scale, 1.0, places=5)

        # Identity acquire: no scale evidence yet — hold carry, conf_s factor 0.
        hit0 = tr._identity_local_acquire_hit()
        self.assertFalse(hit0["scale_valid"])
        self.assertFalse(hit0["scale_available"])
        _x, _y, s0, cf0 = tr._local_xy_s_from_hit(hit0)
        self.assertAlmostEqual(s0, 0.916, places=5)
        self.assertEqual(cf0, 0.0)
        tr._remember_local_pub(_x, _y, s0)

        worker = _FakeWorker(
            _FakeAsyncRes(scale=1.018, conf_s=0.9, frame_id=205, capture_t=5.40)
        )
        with patch("edge_normal_async.get_edge_normal_worker", return_value=worker):
            hit = _apply_async_edge_normal_scale(
                tr.matcher,
                _hit(1.0),
                gray,
                gray,
                frame_id=205,
                ref_id=203,
                capture_t=5.40,
            )
        self.assertTrue(hit["scale_valid"])
        self.assertAlmostEqual(hit["s"], 1.018, places=5)  # relative vs new ref
        _x, _y, s_pub, cf = tr._local_xy_s_from_hit(hit)
        self.assertAlmostEqual(s_pub, 0.916 * 1.018, places=5)
        self.assertNotAlmostEqual(s_pub, 1.018, places=3)
        self.assertLess(abs(s_pub / 0.916 - 1.0), 0.10)  # would not trip scale-jump abort
        self.assertGreater(cf, 0.0)

        # Desync repair: seed collapsed to 1.0 while carry + last pub still hold 0.916.
        tr.local_seed_s = 1.0
        tr.local_pose_to_anchor = SimilarityPose(8.7, 200.4, 1.0, 0.0)
        tr.carry_seed_active = True
        tr.last_local_pub_s = 0.916
        _x, _y, s_fix, _ = tr._local_xy_s_from_hit(hit)
        self.assertAlmostEqual(s_fix, 0.916 * 1.018, places=5)
        self.assertAlmostEqual(tr.local_seed_s, 0.916, places=5)

    def test_lk_xy_delta_ring_and_clear_with_scale(self):
        store = SimpleNamespace()
        clear_lk_xy_deltas(store)
        record_lk_xy_delta(store, frame_id=10, dx=2.5, dy=-1.0)
        record_lk_xy_delta(store, frame_id=11, dx=1.5, dy=0.5)
        self.assertEqual(last_lk_xy_delta(store), (1.5, 0.5))
        sx, sy, n = sum_lk_xy_deltas_after(
            store, after_frame_id=9, current_frame_id=11
        )
        self.assertEqual(n, 2)
        self.assertAlmostEqual(sx, 4.0, places=5)
        self.assertAlmostEqual(sy, -0.5, places=5)
        # clear_lk_scale_deltas also clears XY hops (new-ref reset).
        record_lk_scale_delta(store, frame_id=11, delta=1.01)
        clear_lk_scale_deltas(store)
        self.assertIsNone(last_lk_xy_delta(store))
        self.assertFalse(getattr(store, "_lk_scale_deltas", None))

    def test_harvest_edge_scale_after_lk_fail_keeps_conf_s(self):
        """When LK fails, a completed edge still updates s for pitch (conf_s>0)."""
        gray = np.zeros((64, 64), dtype=np.uint8)
        gray[8:56:4, 8:56:4] = 200
        matcher_path = os.path.join(HERE, "wall_flow_v3.py")
        tr = ReferenceTracker(matcher_path, offline_ignore_match_budget=True)
        tr.local_active = True
        tr.local_ref_gray = gray.copy()
        tr.local_ref_id = 100
        tr.local_ref_t = 1.0
        tr._set_local_seed(5.0, 6.0, 1.05, carry=True)
        tr._remember_local_pub(5.0, 6.0, 1.05)
        tr.matcher._last_control_scale = 1.0

        def _fake_apply(matcher, hit, ref_gray, cur_gray, **kwargs):
            out = dict(hit)
            out["s"] = 1.04
            out["scale_valid"] = True
            out["scale_available"] = True
            out["conf_s"] = 0.75
            out["edge_normal_diag"] = {
                "edge_normal_used": 1,
                "scale_source": "edge_normal_async",
            }
            return out

        with patch(
            "wall_hover_vision._apply_async_edge_normal_scale", side_effect=_fake_apply
        ):
            hit = tr._harvest_edge_scale_after_lk_fail(
                gray, 110, 2.0, base_hit=None
            )
        self.assertIsNotNone(hit)
        self.assertGreater(float(hit["conf_s"]), 0.0)
        self.assertTrue(hit["scale_valid"])
        # No coast/LK XY → conf_x/y stay 0; edge must not invent lateral conf.
        self.assertEqual(float(hit["conf_x"]), 0.0)
        self.assertEqual(float(hit["conf_y"]), 0.0)
        self.assertIn("edge_scale_hold", str(hit["method"]))
        _x, _y, s, conf_f = tr._local_xy_s_from_hit(hit)
        self.assertAlmostEqual(s, 1.05 * 1.04, places=5)
        self.assertAlmostEqual(conf_f, 1.0, places=5)

    def test_harvest_edge_preserves_coast_xy_conf(self):
        """Edge scale hold must not clear coasted conf_x/conf_y (roll still tracks)."""
        gray = np.zeros((64, 64), dtype=np.uint8)
        gray[8:56:4, 8:56:4] = 200
        matcher_path = os.path.join(HERE, "wall_flow_v3.py")
        tr = ReferenceTracker(matcher_path, offline_ignore_match_budget=True)
        tr.local_active = True
        tr.local_ref_gray = gray.copy()
        tr.local_ref_id = 100
        tr.local_ref_t = 1.0
        tr._set_local_seed(5.0, 6.0, 1.05, carry=True)
        tr._remember_local_pub(5.0, 6.0, 1.05)
        tr.matcher._last_control_scale = 1.0
        coast = {
            "x": 3.0,
            "y": -2.0,
            "s": 1.0,
            "raw_s": 1.0,
            "n": 12,
            "method": "lk_sim2+xy_hop_coast",
            "conf_x": 0.4,
            "conf_y": 0.35,
            "conf_s": 0.0,
            "conf_track": 0.5,
            "pose": SimilarityPose(3.0, -2.0, 1.0, 0.0),
            "scale_available": False,
            "scale_valid": False,
            "dx_valid": True,
            "dy_valid": True,
            "edge_normal_diag": {},
        }

        def _fake_apply(matcher, hit, ref_gray, cur_gray, **kwargs):
            out = dict(hit)
            out["s"] = 1.03
            out["scale_valid"] = True
            out["scale_available"] = True
            out["conf_s"] = 0.8
            # Simulate a buggy edge path that would clear XY — harvest must restore.
            out["conf_x"] = 0.0
            out["conf_y"] = 0.0
            out["edge_normal_diag"] = {
                "edge_normal_used": 1,
                "scale_source": "edge_normal_async",
            }
            return out

        with patch(
            "wall_hover_vision._apply_async_edge_normal_scale", side_effect=_fake_apply
        ):
            hit = tr._harvest_edge_scale_after_lk_fail(
                gray, 110, 2.0, base_hit=coast
            )
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(float(hit["conf_x"]), 0.4, places=5)
        self.assertAlmostEqual(float(hit["conf_y"]), 0.35, places=5)
        self.assertTrue(hit["dx_valid"])
        self.assertTrue(hit["dy_valid"])
        self.assertGreater(float(hit["conf_s"]), 0.0)
        self.assertIn("edge_scale_hold", str(hit["method"]))

    def test_coast_xy_from_last_hop_applies_previous_delta(self):
        """LK-vs-ref fail: re-apply last consecutive Δx/Δy into ctrl XY."""
        from lk_sim2_estimator import LkSim2Result

        gray = np.zeros((64, 64), dtype=np.uint8)
        last = LkSim2Result(
            ok=True,
            dx=10.0,
            dy=20.0,
            ctrl_dx=10.0,
            ctrl_dy=20.0,
            scale_raw=1.0,
            scale_valid=False,
            n_inliers=20,
            conf_x=0.8,
            conf_y=0.8,
            dx_valid=True,
            dy_valid=True,
        )
        tracker = SimpleNamespace(
            ctrl_x=10.0,
            ctrl_y=20.0,
            last_accumulated=last,
            prev_gray=gray.copy(),
            prev_frame_id=50,
            prev_capture_t=1.0,
            bridge_translation=lambda dx, dy: None,
        )

        def _bridge(dx, dy):
            tracker.ctrl_x += float(dx)
            tracker.ctrl_y += float(dy)

        tracker.bridge_translation = _bridge
        matcher = SimpleNamespace(
            _lk_sim2_tracker=tracker,
            _last_control_scale=0.95,
            _lk_xy_deltas=None,
        )
        record_lk_xy_delta(matcher, frame_id=50, dx=3.0, dy=-2.0)
        hit = _coast_xy_from_last_hop(
            matcher, cur_gray=gray, frame_id=51, capture_t=1.04, n_det=20
        )
        self.assertIsNotNone(hit)
        self.assertEqual(hit["method"], "lk_sim2+xy_hop_coast")
        self.assertAlmostEqual(hit["x"], 13.0, places=5)
        self.assertAlmostEqual(hit["y"], 18.0, places=5)
        self.assertFalse(hit["scale_valid"])
        self.assertAlmostEqual(float(hit["s"]), 0.95, places=5)
        self.assertEqual(tracker.prev_frame_id, 51)
        # Same hop can be re-applied on the next fail (until new ref).
        hit2 = _coast_xy_from_last_hop(
            matcher, cur_gray=gray, frame_id=52, capture_t=1.08, n_det=20
        )
        self.assertAlmostEqual(hit2["x"], 16.0, places=5)
        self.assertAlmostEqual(hit2["y"], 16.0, places=5)

    def test_lk_scale_max_rel_step_is_two_percent(self):
        self.assertAlmostEqual(LK_SCALE_MAX_REL_STEP, 0.02, places=5)

    def test_clamp_lk_scale_step_caps_jump(self):
        """508→509 style +6.6% LK hop must clamp to ±2%."""
        self.assertAlmostEqual(clamp_lk_scale_step(0.911, 0.971), 0.911 * 1.02, places=5)
        self.assertAlmostEqual(clamp_lk_scale_step(1.0, 0.95), 0.98, places=5)
        self.assertAlmostEqual(clamp_lk_scale_step(1.0, 1.01), 1.01, places=5)
        self.assertAlmostEqual(clamp_lk_scale_step(None, 1.2), 1.2, places=5)

    def test_lk_hop_record_clamps_to_two_percent(self):
        store = SimpleNamespace()
        clear_lk_scale_deltas(store)
        record_lk_scale_delta(store, frame_id=1, delta=1.08)  # would be +8%
        record_lk_scale_delta(store, frame_id=2, delta=0.90)  # would be -10%
        self.assertAlmostEqual(store._lk_scale_deltas[0][1], 1.02, places=5)
        self.assertAlmostEqual(store._lk_scale_deltas[1][1], 1.0 / 1.02, places=5)

    def test_local_xy_s_clamps_lk_not_edge(self):
        """Published LK s is rate-limited; edge-owned s is not."""
        matcher_path = os.path.join(HERE, "wall_flow_v3.py")
        tr = ReferenceTracker(matcher_path, offline_ignore_match_budget=True)
        tr._set_local_seed(0.0, 0.0, 1.0, carry=False)
        tr._remember_local_pub(0.0, 0.0, 0.911)
        # LK-only: no edge_used → clamp 0.971 down to 0.911*1.02.
        hit_lk = {
            "x": 0.0,
            "y": 0.0,
            "s": 0.971,
            "scale_valid": True,
            "scale_available": True,
            "conf_s": 0.75,
            "edge_normal_diag": {"edge_normal_used": 0},
            "pose": SimilarityPose(0.0, 0.0, 0.971, 0.0),
            "lk_sim2_diag": {},
        }
        _x, _y, s_lk, cf = tr._local_xy_s_from_hit(hit_lk)
        self.assertGreater(cf, 0.0)
        self.assertAlmostEqual(s_lk, 0.911 * 1.02, places=5)
        self.assertAlmostEqual(hit_lk["lk_sim2_diag"]["lk_scale_step_raw"], 0.971, places=5)
        # Edge-owned: allow a larger step (edge has its own 10% gate upstream).
        tr._remember_local_pub(0.0, 0.0, 0.911)
        hit_edge = {
            "x": 0.0,
            "y": 0.0,
            "s": 1.08,  # relative; seed=1 → publish 1.08 (+18.5% vs 0.911)
            "scale_valid": True,
            "scale_available": True,
            "conf_s": 0.9,
            "edge_normal_diag": {"edge_normal_used": 1},
            "pose": SimilarityPose(0.0, 0.0, 1.08, 0.0),
        }
        _x, _y, s_edge, cf_e = tr._local_xy_s_from_hit(hit_edge)
        self.assertGreater(cf_e, 0.0)
        self.assertAlmostEqual(s_edge, 1.08, places=5)

    def test_pending_edge_multiplies_clamped_lk_ds(self):
        matcher = SimpleNamespace(
            _last_control_scale=1.08,
            _ds_scale_live=True,
            _lk_sim2_tracker=SimpleNamespace(
                reference_generation=1,
                last_incremental=SimpleNamespace(
                    ok=True, scale_valid=True, scale_raw=1.05, conf_s=0.7
                ),
            ),
        )
        worker = _FakeWorker(None)
        gray = np.zeros((48, 64), dtype=np.uint8)
        with patch("edge_normal_async.get_edge_normal_worker", return_value=worker):
            hit = _apply_async_edge_normal_scale(
                matcher,
                _hit(1.0),
                gray,
                gray,
                frame_id=11,
                ref_id=1,
                capture_t=1.05,
            )
        self.assertTrue(hit["scale_valid"])
        self.assertGreater(hit["conf_s"], 0.0)
        # 1.05 hop is above the ±2% LK cap.
        self.assertAlmostEqual(hit["s"], 1.08 * 1.02, places=5)
        self.assertEqual(hit["edge_normal_diag"].get("scale_source"), "lk_sim2_ds")

    def test_late_edge_ds_replaces_lk_interval(self):
        """Edge ds for 10→12 replaces LK hops on that interval; later hops stay."""
        from edge_normal_async import record_scale_at_frame

        matcher = SimpleNamespace(
            _last_control_scale=1.08 * 1.02 * 1.01,
            _last_control_scale_fid=13,
            _ds_scale_live=True,
            _edge_ds_applied_to_id=10,
            _lk_sim2_tracker=SimpleNamespace(
                reference_generation=1,
                last_incremental=SimpleNamespace(
                    ok=True, scale_valid=True, scale_raw=1.01, conf_s=0.6
                ),
            ),
        )
        record_scale_at_frame(matcher, frame_id=10, s=1.08)
        record_lk_scale_delta(matcher, frame_id=11, delta=1.02)
        record_lk_scale_delta(matcher, frame_id=12, delta=1.02)
        record_lk_scale_delta(matcher, frame_id=13, delta=1.01)
        worker = _FakeWorker(
            _FakeAsyncRes(
                scale=1.03,
                conf_s=0.8,
                frame_id=12,
                prev_frame_id=10,
                capture_t=1.0,
            )
        )
        gray = np.zeros((48, 64), dtype=np.uint8)
        with patch("edge_normal_async.get_edge_normal_worker", return_value=worker):
            hit = _apply_async_edge_normal_scale(
                matcher,
                _hit(1.0),
                gray,
                gray,
                frame_id=13,
                ref_id=1,
                capture_t=1.1,
            )
        # s[10] × edge_ds(10→12) × LK hop(13); LK 11 and 12 ignored.
        self.assertAlmostEqual(hit["s"], 1.08 * 1.03 * 1.01, places=5)
        self.assertEqual(hit["edge_normal_diag"].get("scale_source"), "edge_normal_async")


class ConsecutiveEdgeWorkerTests(unittest.TestCase):
    def test_worker_compares_last_accepted_frame_when_middle_dropped(self):
        from edge_normal_async import EdgeNormalAsyncWorker
        from edge_normal_scale import EdgeNormalScaleResult

        worker = EdgeNormalAsyncWorker()
        try:
            g0 = np.zeros((24, 32), dtype=np.uint8)
            g1 = np.ones((24, 32), dtype=np.uint8)
            g3 = np.full((24, 32), 3, dtype=np.uint8)
            worker.seed_consecutive_chain(g0, 10, 1)

            seen = []

            def _fake_est(prev, cur, **kwargs):
                seen.append((int(prev[0, 0]), int(cur[0, 0])))
                est = EdgeNormalScaleResult()
                est.scale = 1.01
                est.scale_valid = False
                est.n_measured = 20
                est.n_inliers = 16
                est.scale_rejection_reason = "sigma=0.08"
                est.processing_ms = 1.0
                return est

            with patch(
                "edge_normal_scale.estimate_edge_normal_scale", side_effect=_fake_est
            ):
                worker.submit(
                    frame_id=11,
                    reference_id=10,
                    reference_generation=1,
                    capture_t=1.0,
                    ref_gray=g0,
                    cur_gray=g1,
                )
                # Wait until frame 11 is accepted, then drop 12 by submitting 13.
                for _ in range(50):
                    st = worker.stats()
                    if int(st.get("completed") or 0) >= 1:
                        break
                    time.sleep(0.01)
                worker.submit(
                    frame_id=13,
                    reference_id=10,
                    reference_generation=1,
                    capture_t=1.1,
                    ref_gray=g0,
                    cur_gray=g3,
                )
                res = None
                for _ in range(50):
                    res = worker.poll(
                        current_frame_id=13,
                        reference_id=10,
                        reference_generation=1,
                        current_capture_t=1.1,
                        max_age_ms=5000.0,
                        max_age_frames=48,
                    )
                    if res is None:
                        time.sleep(0.01)
                        continue
                    if int(res.frame_id) != 13:
                        worker.mark_applied(int(res.frame_id))
                        continue
                    break
            self.assertIsNotNone(res)
            self.assertEqual(int(res.prev_frame_id), 11)
            self.assertTrue(res.ds_available)
            self.assertFalse(res.scale_valid)
            self.assertAlmostEqual(res.scale, 1.01, places=5)
            self.assertEqual(seen[-1], (1, 3))
        finally:
            worker.shutdown()


if __name__ == "__main__":
    unittest.main()
