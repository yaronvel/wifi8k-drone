"""Wall-hover vision: valid tracking only, bounded fallback, absolute vs relative pose.

Monocular (x,y,s) is image motion, not physical state. Scale may latch onto distant scenery.
Never invents ok measurements. Origin lock requires enough features.
"""
from __future__ import annotations

import importlib.util
import math
import os
import queue
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np


class TrackingState(str, Enum):
    WAITING_FOR_REFERENCE = "WAITING_FOR_REFERENCE"
    TRACKING = "TRACKING"
    DEGRADED = "DEGRADED"
    LOST = "LOST"
    RELOCALIZING = "RELOCALIZING"


class PoseMode(str, Enum):
    ABSOLUTE = "ABSOLUTE"  # vs original reference chain
    RELATIVE = "RELATIVE"  # vs recent frame only; not for absolute PD
    LOCAL = "LOCAL"  # vs new independent reference; unknown original pose
    UNKNOWN = "UNKNOWN"


class ReferenceStatus(str, Enum):
    """Eligibility to become / remain a primary absolute reference.

    Independent of linked_to_origin: a frame may be origin-linked yet still UNVALIDATED.
    """

    UNVALIDATED = "UNVALIDATED"
    CANDIDATE = "CANDIDATE"
    PROVEN = "PROVEN"
    REJECTED = "REJECTED"


class LocalTrackingState(str, Enum):
    """Lifecycle of an independent LOCAL reference (orthogonal to absolute chain)."""

    INACTIVE = "INACTIVE"
    LOCAL_TRACKING = "LOCAL_TRACKING"
    LOCAL_DEGRADED = "LOCAL_DEGRADED"
    LOCAL_LOST = "LOCAL_LOST"
    LOCAL_REACQUIRING = "LOCAL_REACQUIRING"
    LOCAL_VALIDATING = "LOCAL_VALIDATING"


# Timing / quality knobs (do not weaken by raising stale threshold elsewhere).
MIN_ORIGIN_FEATURES = 15
MATCH_BUDGET_MS = 80.0
HISTORY_FALLBACK_MAX = 4
HISTORY_ALLOW_WIDE = False
# Absolute chain quality — inlier floor is aligned with ECC_MIN_SUPPORT_CELLS (see below).
MIN_ABS_INLIERS = 6
MIN_ABS_COVERAGE = 0.08
MAX_ABS_REPROJ_PX = 6.0
MAX_CHAIN_UNCERTAINTY = 3.5
DETERIORATE_INLIERS = 20  # below this, try linked history before expensive wide

# Bounded-latency vision: prefer fresh frames over expensive recovery on stale images.
VISION_TARGET_PROCESSING_MS = 35.0
VISION_HARD_DEADLINE_MS = 150.0
# Live realtime path never starts wide matching (unbounded OpenCV). Offline replay may.
LIVE_ALLOW_WIDE_MATCH = False
CAMERA_BUFFER_DURATION_MS = 500.0
CAMERA_BUFFER_MAX_FRAMES = 20

# Independent local-reference recovery (not soft-rekey / not origin-linked).
# Delay / reset-interval defaults are 0 (no waiting); overridable via drone_config.
LOCAL_ACQUIRE_DELAY_S = 0.0
LOCAL_VALIDATE_FRAMES = 3
LOCAL_VALIDATE_FRAMES_WHEN_LOST = 1
# When True: new LOCAL refs are taken immediately (current/newest frame) with no
# sharpness/feature/match validation gates.
LOCAL_UNGATED_ACQUIRE = True
LOCAL_MIN_FEATURES = 18
LOCAL_MIN_INLIERS = 12
LOCAL_MIN_COVERAGE = 0.08
LOCAL_MAX_REPROJ_PX = 5.0
LOCAL_MAX_ABS_THETA_DEG = 12.0
LOCAL_MAX_SCALE_DEV = 0.25
LOCAL_CANDIDATE_BUFFER = 8
LOCAL_MAX_RESETS = 3
LOCAL_MIN_RESET_INTERVAL_S = 0.0
LOCAL_IGNORE_MAX_RESETS_WHEN_LOST = True
# Declare an active LOCAL reference lost after N distinct failed match frames
# or after this many ms without a successful LOCAL measurement (fresh frames arriving).
LOCAL_MAX_CONSECUTIVE_FAILURES = 3
# Age-based local loss disabled (0): once a local ref is selected, keep matching it
# until consecutive match failures force a *new* local — never fall back to an older abs ref.
LOCAL_LOST_TIMEOUT_MS = 0.0
# Absolute recovery while LOCAL is active is disabled: do not clear a new local to
# rematch an older origin/current absolute reference.
LOCAL_ABS_RECOVERY_INTERVAL_S = 0.40
LOCAL_ABS_RELOC_BUDGET_MS = 25.0
LOCAL_MATCH_BUDGET_MS = 45.0
LOCAL_ABS_RECOVERY_STREAK = 2
LOCAL_ALLOW_ABSOLUTE_RECOVERY = False
# Candidate lifecycle: no age expiry (0 = keep candidates); failed-ID exclusion remains.
LOCAL_MAX_CANDIDATE_AGE_MS = 0.0
LOCAL_MAX_PENDING_AGE_MS = 0.0
LOCAL_RECENCY_DECAY_MS = 150.0
LOCAL_FAILED_CANDIDATE_MAX = 32
LOCAL_MAX_VALIDATE_TRIES_PER_FRAME = 2  # primary + one optional retry after failure
# Recovery-mode budgets: LOCAL reserved first; unused LOCAL may feed absolute recovery.
RECOVERY_TOTAL_BUDGET_MS = 45.0
LOCAL_RESERVED_BUDGET_MS = 25.0
ABSOLUTE_RECOVERY_BUDGET_MS = 20.0
# Do not start an expensive match when remaining budget is clearly too small.
MIN_LK_BUDGET_MS = 5.0
MIN_WIDE_BUDGET_MS = 12.0
MIN_RELOC_BUDGET_MS = 8.0

# Probationary soft-rekey: never promote an unproven current frame immediately.
SOFT_REKEY_VALIDATION_STREAK = 2
SOFT_REKEY_MAX_CANDIDATE_AGE_MS = 250.0
SOFT_REKEY_CONSISTENCY_PX = 28.0
SOFT_REKEY_MIN_FEATURES = LOCAL_MIN_FEATURES


def _cfg_float(name: str, default: float) -> float:
    try:
        import drone_config as _dc

        if hasattr(_dc, name):
            return float(getattr(_dc, name))
    except Exception:
        pass
    env = os.environ.get(f"WIFI8K_{name}", "").strip()
    if env:
        try:
            return float(env)
        except ValueError:
            pass
    return float(default)


def _cfg_int(name: str, default: int) -> int:
    try:
        import drone_config as _dc

        if hasattr(_dc, name):
            return int(getattr(_dc, name))
    except Exception:
        pass
    env = os.environ.get(f"WIFI8K_{name}", "").strip()
    if env:
        try:
            return int(float(env))
        except ValueError:
            pass
    return int(default)


# Two-tier reference sharpness (overridable via drone_config / WIFI8K_* env).
REF_SHARP_PREFERRED = _cfg_float("REF_SHARP_PREFERRED", 35.0)
REF_SHARP_SECONDARY = _cfg_float("REF_SHARP_SECONDARY", 8.0)
# Backward-compatible alias: preferred floor for "sharp" references.
LOCAL_MIN_SHARPNESS = REF_SHARP_PREFERRED
SOFT_REKEY_MIN_SHARPNESS = REF_SHARP_PREFERRED


def sharpness_tier(sharpness: float) -> str:
    """preferred | secondary | reject."""
    s = float(sharpness)
    if s >= float(REF_SHARP_PREFERRED):
        return "preferred"
    if s >= float(REF_SHARP_SECONDARY):
        return "secondary"
    return "reject"


@dataclass
class SimilarityPose:
    """Similarity in image coords: p' = s * R(theta) * p + t. Identity = (1,0,0,0)."""

    tx: float = 0.0
    ty: float = 0.0
    scale: float = 1.0
    theta: float = 0.0  # radians, image plane

    def compose(self, other: "SimilarityPose") -> "SimilarityPose":
        # Apply self then other: p2 = other(self(p))
        c, s = np.cos(self.theta), np.sin(self.theta)
        R = np.array([[c, -s], [s, c]]) * self.scale
        t1 = np.array([self.tx, self.ty])
        t2 = np.array([other.tx, other.ty])
        c2, s2 = np.cos(other.theta), np.sin(other.theta)
        R2 = np.array([[c2, -s2], [s2, c2]]) * other.scale
        R3 = R2 @ R
        t3 = R2 @ t1 + t2
        scale = float(np.linalg.norm(R3[:, 0]))
        theta = float(np.arctan2(R3[1, 0], R3[0, 0]))
        return SimilarityPose(float(t3[0]), float(t3[1]), scale, theta)

    def inverse(self) -> "SimilarityPose":
        c, s = np.cos(self.theta), np.sin(self.theta)
        R = np.array([[c, -s], [s, c]]) * self.scale
        Rinv = np.linalg.inv(R)
        t = -Rinv @ np.array([self.tx, self.ty])
        return SimilarityPose(float(t[0]), float(t[1]), 1.0 / max(1e-9, self.scale), -self.theta)

    def as_xy_s(self) -> Tuple[float, float, float]:
        return self.tx, self.ty, self.scale


@dataclass
class Measurement:
    valid: bool
    x: float = 0.0
    y: float = 0.0
    s: float = 1.0
    n: int = 0
    capture_t: float = 0.0
    process_start: float = 0.0
    process_end: float = 0.0
    frame_id: int = 0
    measurement_id: int = 0
    reference_id: int = -1
    reference_age_ms: float = 0.0
    match_method: str = "none"
    inlier_count: int = 0
    n_detected: int = 0
    spatial_coverage: float = 0.0
    reprojection_error: float = float("nan")
    # Default 1.0 = fully observed axis (legacy callers). Vision sets 0 for ambiguous axes.
    conf_x: float = 1.0
    conf_y: float = 1.0
    conf_s: float = 0.0
    conf_track: float = 0.0
    absolute_to_origin: bool = False
    pose_mode: PoseMode = PoseMode.UNKNOWN
    reason: str = ""
    tracking_state: TrackingState = TrackingState.LOST
    match_attempts: int = 0
    latency_breakdown_ms: Dict[str, float] = field(default_factory=dict)
    # Image-plane rotation diagnostics (radians / degrees). Not a pitch command.
    theta_rad: float = 0.0
    theta_deg: float = 0.0
    dtheta_deg: float = 0.0
    chain_depth: int = 0
    chain_uncertainty: float = 0.0
    candidate_log: List[Dict[str, Any]] = field(default_factory=list)
    budget_exhausted: bool = False
    selected_ref_id: int = -1
    suppress_reasons: str = ""
    # Local-reference diagnostics (never imply absolute_to_origin).
    local_reference_id: int = -1
    local_reference_active: bool = False
    local_reference_age_ms: float = 0.0
    local_candidate_score: Optional[float] = None
    local_validation_streak: int = 0
    local_rejection_reason: str = ""
    local_rejection_value: Optional[float] = None
    local_rejection_threshold: Optional[float] = None
    local_reset_count: int = 0
    time_since_absolute_ms: float = float("inf")
    time_since_usable_visual_ms: float = float("inf")
    absolute_recovery_attempts: int = 0
    absolute_recovery_success: bool = False
    local_x: float = 0.0
    local_y: float = 0.0
    local_scale: float = 1.0
    # Extended LOCAL acquisition diagnostics (None / "" = not evaluated).
    local_acquisition_attempted: bool = False
    local_acquisition_state: str = "NOT_NEEDED"
    local_candidate_count: int = 0
    local_candidate_frame_id: int = -1
    local_candidate_age_ms: Optional[float] = None
    local_candidate_sharpness: Optional[float] = None
    local_candidate_feature_count: Optional[int] = None
    local_candidate_spatial_coverage: Optional[float] = None
    local_validation_inliers: Optional[int] = None
    local_validation_inlier_ratio: Optional[float] = None
    local_validation_reprojection_error: Optional[float] = None
    local_validation_rotation: Optional[float] = None
    local_validation_translation: Optional[float] = None
    local_validation_scale: Optional[float] = None
    local_validation_required: int = LOCAL_VALIDATE_FRAMES
    frame_processing_budget_ms: Optional[float] = None
    absolute_matching_duration_ms: Optional[float] = None
    absolute_relocalization_duration_ms: Optional[float] = None
    local_candidate_selection_duration_ms: Optional[float] = None
    local_validation_duration_ms: Optional[float] = None
    budget_remaining_before_local_ms: Optional[float] = None
    budget_remaining_after_local_ms: Optional[float] = None
    local_skipped_due_to_budget: bool = False
    local_acquisition_attempt_count: int = 0
    # Recovery scheduling / budget split diagnostics.
    local_budget_allocated_ms: Optional[float] = None
    local_budget_used_ms: Optional[float] = None
    absolute_budget_allocated_ms: Optional[float] = None
    absolute_budget_used_ms: Optional[float] = None
    recovery_scheduling_mode: str = "NORMAL"
    absolute_skipped_due_to_budget: bool = False
    absolute_matching_attempted: bool = False
    absolute_matching_failed: bool = False
    absolute_matching_skipped: bool = False
    wide_matching_skip_reason: str = ""
    budget_remaining_at_skip_ms: Optional[float] = None
    frame_budget_overrun_ms: Optional[float] = None
    local_processed_before_absolute: bool = False
    slowest_matching_operation: str = ""
    slowest_matching_operation_ms: Optional[float] = None
    # Candidate lifecycle / episode diagnostics.
    local_recovery_episode_id: int = 0
    local_loss_start_time: Optional[float] = None
    local_candidate_quality_score: Optional[float] = None
    local_candidate_recency_weight: Optional[float] = None
    local_candidate_final_score: Optional[float] = None
    local_eligible_candidate_count: int = 0
    local_expired_candidate_count: int = 0
    local_failed_candidate_count: int = 0
    local_candidate_from_current_episode: bool = False
    local_pending_age_ms: Optional[float] = None
    local_validation_attempted: bool = False
    local_immediate_validation: bool = False
    # LOCAL reacquisition lifecycle diagnostics.
    local_tracking_state: str = "INACTIVE"
    local_reference_generation: int = 0
    local_consecutive_failures: int = 0
    local_last_success_age_ms: Optional[float] = None
    local_loss_reason: str = ""
    local_loss_frame_id: int = -1
    local_reacquisition_started: bool = False
    local_reacquisition_attempt_count: int = 0
    local_reacquisition_success_count: int = 0
    local_reacquisition_duration_ms: Optional[float] = None
    local_previous_reference_id: int = -1
    local_replacement_reference_id: int = -1
    local_replacement_linked_to_previous: bool = False
    local_replacement_validation_streak: int = 0
    local_replacement_block_reason: str = ""
    local_reset_cooldown_remaining_ms: Optional[float] = None
    absolute_watchdog_remaining_ms: Optional[float] = None
    local_coordinate_reset: bool = False
    # Post-takeoff archived-ref rematch diagnostics.
    archived_ref_count: int = 0
    rematch_ref_id: int = -1
    rematch_dx: str = ""
    rematch_dy: str = ""
    rematch_s_edge: str = ""
    carry_seed_active: int = 0
    # Freshness / camera-buffer diagnostics.
    camera_frame_id: int = 0
    camera_capture_timestamp: float = 0.0
    camera_buffer_size: int = 0
    camera_frames_received: int = 0
    camera_frames_processed: int = 0
    camera_frames_skipped: int = 0
    vision_queue_age_ms: Optional[float] = None
    vision_total_age_ms: Optional[float] = None
    vision_deadline_exceeded: bool = False
    vision_deadline_exceeded_count: int = 0
    stale_result_discarded: bool = False
    stale_result_discarded_count: int = 0
    wide_matching_attempted: bool = False
    wide_matching_skipped: bool = False
    wide_matching_duration_ms: Optional[float] = None
    background_recovery_active: bool = False
    background_recovery_result_age_ms: Optional[float] = None
    background_recovery_result_discarded: bool = False
    immediate_local_recovery_triggered: bool = False
    immediate_local_recovery_reason: str = ""
    buffered_reference_candidates_available: int = 0
    buffered_validation_frames_used: int = 0
    selected_reference_age_ms: Optional[float] = None
    # Probationary absolute-reference roles.
    primary_reference_id: int = -1
    backup_reference_id: int = -1
    candidate_reference_id: int = -1
    candidate_age_ms: Optional[float] = None
    candidate_sharpness: Optional[float] = None
    candidate_feature_count: Optional[int] = None
    candidate_validation_streak: int = 0
    candidate_validation_inliers: Optional[int] = None
    candidate_validation_coverage: Optional[float] = None
    candidate_rejection_reason: str = ""
    candidate_promotion_reason: str = ""
    candidate_transform_consistency_error: Optional[float] = None
    reference_used_for_measurement: int = -1
    reference_change_reason: str = ""
    primary_reference_status: str = ""
    measurement_reference_status: str = ""
    history_match_used: bool = False
    history_promotion_attempted: bool = False
    history_promotion_blocked: bool = False
    history_promotion_block_reason: str = ""
    promotion_validation_count: int = 0
    # Camera acquisition diagnostics (filled by runtime when available).
    camera_decode_timestamp: float = 0.0
    camera_interframe_ms: Optional[float] = None
    camera_read_duration_ms: Optional[float] = None
    camera_publish_age_ms: Optional[float] = None
    camera_fps_rolling: Optional[float] = None
    camera_frames_decoded: int = 0
    camera_frames_consumed: int = 0
    camera_frames_overwritten: int = 0
    vision_input_age_ms: Optional[float] = None
    camera_interface_mode: str = ""
    camera_interface_error_count: int = 0
    # ECC diagnostics (filled on every match_pair / findTransformECC attempt).
    ecc_invoked: int = 0
    ecc_initial_warp: str = ""
    ecc_phase_dx: str = ""
    ecc_phase_dy: str = ""
    ecc_phase_response: str = ""
    ecc_converged: int = 0
    ecc_exception: str = ""
    ecc_cc: str = ""
    ecc_dx: str = ""
    ecc_dy: str = ""
    ecc_scale: str = ""
    ecc_cells: str = ""
    ecc_eligible_cells: str = ""
    ecc_supporting_cells: str = ""
    ecc_required_cells: str = ""
    ecc_support_ratio: str = ""
    ecc_flat_cells: str = ""
    ecc_oob_cells: str = ""
    ecc_disagreeing_cells: str = ""
    ecc_supporting_rows: str = ""
    ecc_supporting_columns: str = ""
    ecc_reproj: str = ""
    ecc_coverage: str = ""
    ecc_overlap_ratio: str = ""
    ecc_post_zncc: str = ""
    ecc_reject_reason: str = ""
    ecc_deadline_exceeded: int = 0
    ecc_legacy_min_abs_inliers: int = 0
    match_fail_reason: str = ""
    reference_sharpness: Optional[float] = None
    reference_quality_tier: str = ""
    reference_acceptance_or_rejection_reason: str = ""
    # Gradient multi-patch diagnostics.
    gradient_candidate_patches: int = 0
    gradient_selected_patches: int = 0
    gradient_reliable_matches: int = 0
    gradient_consensus_inliers: int = 0
    gradient_consensus_ratio: str = ""
    gradient_median_similarity: str = ""
    gradient_median_peak_margin: str = ""
    gradient_dx: str = ""
    gradient_dy: str = ""
    gradient_scale: str = ""
    gradient_rotation_deg: str = ""
    gradient_translation_valid: int = 0
    gradient_scale_valid: int = 0
    gradient_rotation_valid: int = 0
    gradient_scale_pairwise_median: str = ""
    gradient_scale_pairwise_mad: str = ""
    gradient_spatial_baseline: str = ""
    gradient_median_reprojection_error: str = ""
    gradient_processing_ms: str = ""
    gradient_model_type: str = ""
    gradient_rejection_reason: str = ""
    gradient_scale_rejection_reason: str = ""
    gradient_patch_viz: str = ""
    # Joint gradient correlation diagnostics.
    joint_candidate_patches: int = 0
    joint_selected_patches: int = 0
    joint_contributing_patches: int = 0
    joint_best_score: str = ""
    joint_second_best_score: str = ""
    joint_peak_margin: str = ""
    joint_peak_to_sidelobe_ratio: str = ""
    joint_dx: str = ""
    joint_dy: str = ""
    joint_scale: str = ""
    joint_dx_valid: int = 0
    joint_dy_valid: int = 0
    joint_scale_valid: int = 0
    joint_dx_confidence: str = ""
    joint_dy_confidence: str = ""
    joint_scale_confidence: str = ""
    joint_raw_dx_confidence: str = ""
    joint_raw_dy_confidence: str = ""
    joint_raw_scale_confidence: str = ""
    joint_raw_dx: str = ""
    joint_raw_dy: str = ""
    joint_raw_scale: str = ""
    joint_margin_x: str = ""
    joint_margin_y: str = ""
    joint_margin_scale: str = ""
    joint_competitor_x: str = ""
    joint_competitor_y: str = ""
    joint_competitor_scale: str = ""
    joint_overlap: str = ""
    joint_boundary_peak: int = 0
    joint_heatmap_ms: str = ""
    joint_search_ms: str = ""
    joint_total_ms: str = ""
    joint_rejection_reason: str = ""
    joint_scale_rejection_reason: str = ""
    joint_dx_rejection_reason: str = ""
    joint_dy_rejection_reason: str = ""
    joint_patch_viz: str = ""
    joint_heatmap_b64: str = ""
    joint_scale_profile: str = ""
    joint_rotation_deg: str = ""
    joint_rotation_confidence: str = ""
    joint_rotation_valid: int = 0
    joint_rotation_boundary: int = 0
    joint_rotation_profile: str = ""
    joint_margin_rotation: str = ""
    joint_competitor_rotation: str = ""
    joint_raw_rotation_deg: str = ""
    joint_raw_rotation_confidence: str = ""
    joint_zero_rotation_score: str = ""
    joint_zero_rotation_dx: str = ""
    joint_zero_rotation_dy: str = ""
    joint_zero_rotation_scale: str = ""
    joint_zero_rotation_margin_x: str = ""
    joint_zero_rotation_margin_y: str = ""
    joint_zero_rotation_margin_scale: str = ""
    joint_zero_rotation_overlap: str = ""
    joint_rotation_score_gain: str = ""
    joint_rotation_search_ms: str = ""
    joint_preprocess_ms: str = ""
    joint_template_ms: str = ""
    joint_aggregate_ms: str = ""
    joint_confidence_ms: str = ""
    joint_pred_dx: str = ""
    joint_pred_dy: str = ""
    joint_search_dx_min: str = ""
    joint_search_dx_max: str = ""
    joint_search_dy_min: str = ""
    joint_search_dy_max: str = ""
    joint_translation_boundary: int = 0
    joint_frame_age_start_ms: str = ""
    joint_frame_age_end_ms: str = ""
    joint_queue_wait_ms: str = ""
    # Edge-normal scale complement diagnostics.
    edge_normal_invoked: int = 0
    edge_normal_scale: str = ""
    edge_normal_scale_delta: str = ""
    edge_normal_scale_sigma: str = ""
    edge_normal_scale_valid: int = 0
    edge_normal_scale_observable: int = 0
    edge_normal_direction: str = ""
    edge_normal_direction_valid: int = 0
    edge_normal_snr: str = ""
    edge_normal_median_residual: str = ""
    edge_normal_n_inliers: int = 0
    edge_normal_ms: str = ""
    edge_normal_rejection_reason: str = ""
    edge_normal_spatial_ok: int = 0
    edge_normal_used: int = 0
    scale_source: str = ""
    # LK+Sim2 / projection diagnostics (empty when not using lk_sim2).
    ctrl_xy_mode: str = ""
    proj_dx: str = ""
    proj_conf: str = ""
    proj_ms: str = ""
    proj_disagree_px: str = ""
    proj_ambiguous: int = 0
    rot_cross_x: str = ""
    legacy_dx: str = ""
    inc_dx: str = ""
    theta_inc_deg: str = ""
    theta_ref_deg: str = ""

    @property
    def processing_duration_ms(self) -> float:
        if self.process_end <= self.process_start:
            return 0.0
        return 1000.0 * (self.process_end - self.process_start)

    def age_ms(self, now: float) -> float:
        # capture_t == 0.0 is a valid virtual-clock timestamp; only NaN/inf are invalid.
        if self.capture_t != self.capture_t or abs(self.capture_t) == float("inf"):
            return float("inf")
        return 1000.0 * max(0.0, now - self.capture_t)

    def usable_for_absolute_pd(self, now: float, stale_ms: float) -> bool:
        if self.vision_deadline_exceeded or self.stale_result_discarded:
            return False
        return (
            self.valid
            and self.pose_mode == PoseMode.ABSOLUTE
            and self.absolute_to_origin
            and self.age_ms(now) <= stale_ms
            and self.conf_track >= 0.25
        )

    def usable_for_local_pd(self, now: float, stale_ms: float) -> bool:
        if self.vision_deadline_exceeded or self.stale_result_discarded:
            return False
        return (
            self.valid
            and self.pose_mode == PoseMode.LOCAL
            and not self.absolute_to_origin
            and self.age_ms(now) <= stale_ms
            and self.conf_track >= 0.25
        )


@dataclass
class FrameRecord:
    frame_id: int
    capture_t: float
    gray: np.ndarray
    pose_from_origin: Optional[SimilarityPose] = None  # None => unknown absolute
    linked_to_origin: bool = False
    ref_status: ReferenceStatus = ReferenceStatus.UNVALIDATED
    sharpness: float = 0.0
    feature_count: int = 0
    score: float = 0.0


@dataclass
class LocalCandidate:
    """Buffered frame scored as a possible independent local reference."""

    frame_id: int
    capture_t: float
    gray: np.ndarray
    sharpness: float
    feature_count: int
    score: float  # quality-only score (no recency)
    relative_support: float = 0.0  # evidence from successful subsequent relative matches
    relative_inliers: int = 0


@dataclass
class SoftRekeyCandidate:
    """Probationary absolute reference awaiting validation against later frames."""

    frame_id: int
    capture_t: float
    gray: np.ndarray
    pose_to_origin: SimilarityPose
    sharpness: float
    feature_count: int
    inliers: int
    coverage: float
    reproj: float
    conf_track: float
    nomination_reason: str
    validation_streak: int = 0
    last_validation_fid: int = -1
    consistency_error: Optional[float] = None


@dataclass
class ArchivedRef:
    """Lost post-takeoff LOCAL reference kept for LK rematch + pose restore."""

    frame_id: int
    capture_t: float
    gray: np.ndarray
    x: float
    y: float
    s: float


# Max lost refs retained for rematch (newest kept when full).
ARCHIVED_REF_MAX = 5
# Probe the full archive ring each decision (newest first under budget).
ARCHIVED_REF_PROBE_MAX_PER_FRAME = 5
# Temporarily off: rematch was freezing carry-s and thrashing back to old refs.
ARCHIVED_REF_REMATCH_ENABLED = False


@dataclass
class ProvenReference:
    """Primary or backup absolute reference with transform to origin."""

    frame_id: int
    capture_t: float
    gray: np.ndarray
    pose_to_origin: SimilarityPose
    linked: bool = True


@dataclass
class CameraFrame:
    """Recent camera frame for reference candidates, independent of matching."""

    frame_id: int
    capture_t: float
    gray: np.ndarray
    sharpness: Optional[float] = None
    feature_count: Optional[int] = None


class CameraFrameBuffer:
    """Bounded rolling camera buffer (thread-safe). Drops oldest when full/expired."""

    def __init__(
        self,
        *,
        duration_ms: float = CAMERA_BUFFER_DURATION_MS,
        max_frames: int = CAMERA_BUFFER_MAX_FRAMES,
    ):
        self.duration_ms = float(duration_ms)
        self.max_frames = int(max_frames)
        self._lock = threading.Lock()
        self._frames: Deque[CameraFrame] = deque()
        self.frames_received = 0
        self.frames_processed = 0
        self.frames_skipped = 0
        self._next_id = 0

    def _prune_unlocked(self, now_capture_t: float) -> None:
        cutoff = float(now_capture_t) - self.duration_ms / 1000.0
        while self._frames and (
            self._frames[0].capture_t < cutoff or len(self._frames) > self.max_frames
        ):
            if len(self._frames) > self.max_frames:
                self._frames.popleft()
            elif self._frames[0].capture_t < cutoff:
                self._frames.popleft()
            else:
                break

    def push(
        self,
        gray: np.ndarray,
        capture_t: float,
        *,
        sharpness: Optional[float] = None,
        feature_count: Optional[int] = None,
        frame_id: Optional[int] = None,
    ) -> CameraFrame:
        with self._lock:
            self.frames_received += 1
            if frame_id is None:
                self._next_id += 1
                fid = self._next_id
            else:
                fid = int(frame_id)
                self._next_id = max(self._next_id, fid)
            fr = CameraFrame(
                frame_id=fid,
                capture_t=float(capture_t),
                gray=gray.copy(),
                sharpness=sharpness,
                feature_count=feature_count,
            )
            self._frames.append(fr)
            self._prune_unlocked(capture_t)
            return fr

    def note_processed(self) -> None:
        with self._lock:
            self.frames_processed += 1

    def note_skipped(self, n: int = 1) -> None:
        with self._lock:
            self.frames_skipped += int(n)

    def size(self) -> int:
        with self._lock:
            return len(self._frames)

    def snapshot_stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "camera_buffer_size": len(self._frames),
                "camera_frames_received": int(self.frames_received),
                "camera_frames_processed": int(self.frames_processed),
                "camera_frames_skipped": int(self.frames_skipped),
            }

    def recent(
        self, now_capture_t: float, *, max_age_ms: float
    ) -> List[CameraFrame]:
        with self._lock:
            self._prune_unlocked(now_capture_t)
            out = [
                f
                for f in self._frames
                if 1000.0 * max(0.0, float(now_capture_t) - float(f.capture_t)) <= max_age_ms
            ]
            return list(out)


@dataclass
class TrackerSnapshot:
    state: TrackingState
    measurement: Measurement
    last_valid: Optional[Measurement]
    consecutive_failures: int
    time_since_last_valid: float
    soft_rekeys: int
    hard_resets: int
    recovered_matches: int
    state_reason: str = ""
    ref_change_reason: str = ""
    origin_ok: bool = False
    local_reference_active: bool = False
    local_reset_count: int = 0


def _load_matcher(path: str):
    spec = importlib.util.spec_from_file_location("wall_hover_matcher_plugin", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _inlier_cell_fraction(pts: np.ndarray, shape, n: int = 3) -> float:
    """Share of a 3x3 grid that contains at least one geometric inlier."""
    if pts is None or len(pts) == 0:
        return 0.0
    h, w = int(shape[0]), int(shape[1])
    if h < 1 or w < 1:
        return 0.0
    cols = np.clip((pts[:, 0] / max(w, 1) * n).astype(int), 0, n - 1)
    rows = np.clip((pts[:, 1] / max(h, 1) * n).astype(int), 0, n - 1)
    return float(len(set(zip(rows.tolist(), cols.tolist()))) / float(n * n))


def _gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def count_features(gray: np.ndarray) -> int:
    pts = cv2.goodFeaturesToTrack(gray, 300, 0.01, 10, blockSize=5)
    return 0 if pts is None else int(len(pts))


def image_sharpness(gray: np.ndarray) -> float:
    """Laplacian variance — low on motion blur."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def score_reference_candidate(
    *,
    sharpness: float,
    feature_count: int,
    coverage: float = 0.0,
    inliers: int = 0,
    reproj: float = 99.0,
    abs_theta_deg: float = 0.0,
) -> float:
    """Higher is better. Penalize blur, sparse features, rotation, high reprojection."""
    sharp_n = min(1.0, sharpness / 120.0)
    feat_n = min(1.0, feature_count / 80.0)
    cov_n = min(1.0, coverage / 0.20) if coverage > 0 else feat_n * 0.5
    inl_n = min(1.0, inliers / 40.0) if inliers > 0 else feat_n * 0.5
    reproj_n = 1.0 if reproj < 3.0 else max(0.0, 1.0 - (reproj - 3.0) / 10.0)
    rot_pen = max(0.0, 1.0 - abs(abs_theta_deg) / 25.0)
    return float(
        0.30 * sharp_n
        + 0.25 * feat_n
        + 0.15 * cov_n
        + 0.15 * inl_n
        + 0.10 * reproj_n
        + 0.05 * rot_pen
    )


def _fit_one(matcher, a, b, wide, detect, mask):
    """One stage of wall_flow_v3.fit. None when the stage does not lock."""
    pair = matcher.track(a, b, wide, detect=None if wide else detect, mask=None if wide else mask)
    if pair is None:
        return None
    p, q = pair
    H, hm = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
    if H is not None and int(hm.sum()) >= max(12, 0.55 * len(p)):
        x, y = p[hm.ravel() > 0], q[hm.ravel() > 0]
        coverage = min(cv2.contourArea(cv2.convexHull(t)) / float(a.size) for t in (x, y))
        corners = np.float64([[0, 0], [a.shape[1], 0], [0, a.shape[0]], a.shape[::-1]])
        den = corners @ H[2, :2] + H[2, 2]
        if coverage > 0.12 and float(den.min()) > 0.25 and float(np.linalg.det(H)) > 0:
            return wide, x, y, H
    M, mask_h = cv2.estimateAffinePartial2D(
        p, q, method=cv2.RANSAC, ransacReprojThreshold=6 if wide else 2
    )
    if M is None or int(mask_h.sum()) < max(6, 0.55 * len(p)):
        return None
    x, y = p[mask_h.ravel() > 0], q[mask_h.ravel() > 0]
    if np.linalg.norm(np.ptp(x, axis=0)) >= 0.25 * max(a.shape):
        return wide, x, y, None
    return None


def _match_photo(matcher, ref_gray, cur_gray, detect, mask, allow_wide, photo):
    """Apply normalization to flow, template search, or both. Originals stay intact."""
    motion = getattr(matcher, "_motion", None)
    same = photo.applies("flow") and (photo.applies("wide") or not allow_wide)
    if same:
        ref_n, cur_n = photo.correct(ref_gray, cur_gray, motion)
        if allow_wide:
            return matcher.fit(ref_n, cur_n, detect=detect, mask=mask)
        return _fit_one(matcher, ref_n, cur_n, False, detect, mask)
    if photo.applies("flow"):
        ref_f, cur_f = photo.correct(ref_gray, cur_gray, motion)
    else:
        ref_f, cur_f = ref_gray, cur_gray
    got = _fit_one(matcher, ref_f, cur_f, False, detect, mask)
    if got is not None or not allow_wide:
        return got
    if photo.applies("wide"):
        ref_w, cur_w = photo.correct(ref_gray, cur_gray, motion)
    else:
        ref_w, cur_w = ref_gray, cur_gray
    return _fit_one(matcher, ref_w, cur_w, True, None, None)


# Primary matcher: translation-only findTransformECC (no LK fallback). Full-frame
# ECC is too slow for the 80 ms vision deadline, so this runs on a short pyramid
# at <=160 px. Affine overfit low-texture scenes (e.g. scale=1.43 on 104→174).
_ECC_MAX_SIDE = 160
_ECC_ITERS = 20
_ECC_LEVELS = 2
_ECC_MIN_CC = 0.75
# Adaptive supporting-cell gates (drone_config / WIFI8K_* overrides).
_ECC_GRID_COLS = _cfg_int("ECC_GRID_COLS", 6)
_ECC_GRID_ROWS = _cfg_int("ECC_GRID_ROWS", 4)
_ECC_CELL_MIN_STD = _cfg_float("ECC_CELL_MIN_STD", 2.0)
_ECC_CELL_MIN_ZNCC = _cfg_float("ECC_CELL_MIN_ZNCC", 0.55)
_ECC_MIN_SUPPORT_CELLS = _cfg_int("ECC_MIN_SUPPORT_CELLS", 6)
_ECC_MIN_SUPPORT_RATIO = _cfg_float("ECC_MIN_SUPPORT_RATIO", 0.65)
_ECC_MIN_SUPPORT_COLS = _cfg_int("ECC_MIN_SUPPORT_COLS", 3)
_ECC_MIN_SUPPORT_ROWS = _cfg_int("ECC_MIN_SUPPORT_ROWS", 2)
# Legacy alias kept for diagnostics / older reject strings.
_ECC_MIN_CELLS = _ECC_MIN_SUPPORT_CELLS
# Keep absolute inlier gate in sync with the ECC support floor (drone_config / env).
MIN_ABS_INLIERS = _cfg_int("MIN_ABS_INLIERS", _ECC_MIN_SUPPORT_CELLS)
# Soft-rekey thin-support threshold (ECC cell count). Default = ECC accept floor.
SOFT_REKEY_BELOW = _cfg_int("SOFT_REKEY_BELOW", _ECC_MIN_SUPPORT_CELLS)
# Local reacquisition aggressiveness (defaults: no cooldown; LOST → acquire now).
LOCAL_MIN_RESET_INTERVAL_S = _cfg_float("LOCAL_MIN_RESET_INTERVAL_S", 0.0)
LOCAL_ACQUIRE_DELAY_S = _cfg_float("LOCAL_ACQUIRE_DELAY_S", 0.0)
LOCAL_VALIDATE_FRAMES_WHEN_LOST = _cfg_int("LOCAL_VALIDATE_FRAMES_WHEN_LOST", 1)
LOCAL_IGNORE_MAX_RESETS_WHEN_LOST = bool(
    int(_cfg_float("LOCAL_IGNORE_MAX_RESETS_WHEN_LOST", 1.0))
)


def _cfg_str(name: str, default: str) -> str:
    try:
        import drone_config as _dc

        if hasattr(_dc, name):
            return str(getattr(_dc, name)).strip().lower()
    except Exception:
        pass
    env = os.environ.get(f"WIFI8K_{name}", "").strip().lower()
    return env if env else str(default).strip().lower()


# Matcher selection (default: joint gradient primary, no fallback).
#   MATCH_PRIMARY: joint (default) | lk | gradient | ecc
#   MATCH_FALLBACK: none (default) | joint | gradient | ecc | lk
# Exclusive override: MATCH_ALGO=joint|gradient|ecc|lk runs only that algo.
MATCH_PRIMARY = _cfg_str("MATCH_PRIMARY", "joint")
MATCH_FALLBACK = _cfg_str("MATCH_FALLBACK", "none")
MATCH_ALGO = _cfg_str("MATCH_ALGO", "joint")  # exclusive joint by default

# Visual estimator (env WIFI8K_VISUAL_ESTIMATOR). Default lk_sim2: pyramidal LK +
# Sim(2) primary; joint only as translation fallback (never publishes joint/
# gradient scale as controller s). Set WIFI8K_VISUAL_ESTIMATOR=joint to roll back.
VISUAL_ESTIMATOR = _cfg_str("VISUAL_ESTIMATOR", "lk_sim2")

# Edge-normal scale complement (see drone_config EDGE_NORMAL_*).
EDGE_NORMAL_SCALE_ENABLE = bool(int(_cfg_float("EDGE_NORMAL_SCALE_ENABLE", 1.0)))
EDGE_NORMAL_ALWAYS = bool(int(_cfg_float("EDGE_NORMAL_ALWAYS", 1.0)))
EDGE_NORMAL_COMPLEMENT = bool(int(_cfg_float("EDGE_NORMAL_COMPLEMENT", 1.0)))


def _empty_ecc_diag() -> Dict[str, Any]:
    return {
        "ecc_invoked": 0,
        "ecc_initial_warp": "",
        "ecc_phase_dx": "",
        "ecc_phase_dy": "",
        "ecc_phase_response": "",
        "ecc_converged": 0,
        "ecc_exception": "",
        "ecc_cc": "",
        "ecc_dx": "",
        "ecc_dy": "",
        "ecc_scale": "unavailable",
        "ecc_cells": "",
        "ecc_eligible_cells": "",
        "ecc_supporting_cells": "",
        "ecc_required_cells": "",
        "ecc_support_ratio": "",
        "ecc_flat_cells": "",
        "ecc_oob_cells": "",
        "ecc_disagreeing_cells": "",
        "ecc_supporting_rows": "",
        "ecc_supporting_columns": "",
        "ecc_reproj": "",
        "ecc_coverage": "",
        "ecc_overlap_ratio": "",
        "ecc_post_zncc": "",
        "ecc_reject_reason": "",
        "ecc_deadline_exceeded": 0,
        "ecc_legacy_min_abs_inliers": int(MIN_ABS_INLIERS),
        "ecc_legacy_min_ok": "",
        "match_fail_reason": "",
    }


_LAST_ECC_DIAG: Dict[str, Any] = _empty_ecc_diag()


def last_ecc_diag() -> Dict[str, Any]:
    """Copy of the most recent ECC attempt diagnostics (also attached to matcher)."""
    return dict(_LAST_ECC_DIAG)


def _fmt_warp(W) -> str:
    try:
        a = np.asarray(W, dtype=float).reshape(-1)
        return ",".join(f"{float(v):.6g}" for v in a)
    except Exception:
        return ""


def _lk_pair(matcher, ref_gray, cur_gray, allow_wide, mask, detect):
    """Lucas-Kanade plus homography / partial-affine. None when that lock fails."""
    photo = getattr(matcher, "_photo", None)
    try:
        if photo is not None:
            got = _match_photo(matcher, ref_gray, cur_gray, detect, mask, allow_wide, photo)
            if got is None:
                return None
            return got
        if allow_wide:
            return matcher.fit(ref_gray, cur_gray, detect=detect, mask=mask)
        pair = matcher.track(ref_gray, cur_gray, False, detect=detect, mask=mask)
        if pair is None:
            return None
        p, q = pair
        H, hm = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
        if H is not None and hm.sum() >= max(12, 0.55 * len(p)):
            x, y = p[hm.ravel() > 0], q[hm.ravel() > 0]
            coverage = min(cv2.contourArea(cv2.convexHull(t)) / ref_gray.size for t in (x, y))
            corners = np.float64([[0, 0], [ref_gray.shape[1], 0], [0, ref_gray.shape[0]], ref_gray.shape[::-1]])
            den = corners @ H[2, :2] + H[2, 2]
            if coverage <= 0.12 or den.min() <= 0.25 or np.linalg.det(H) <= 0:
                H = None
                M, inl = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=2)
                if M is None or inl.sum() < max(6, 0.55 * len(p)):
                    return None
                x, y = p[inl.ravel() > 0], q[inl.ravel() > 0]
                wide = False
            else:
                wide = False
        else:
            M, inl = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=2)
            if M is None or inl.sum() < max(6, 0.55 * len(p)):
                return None
            x, y = p[inl.ravel() > 0], q[inl.ravel() > 0]
            H = None
            wide = False
        return wide, x, y, H
    except (SystemExit, Exception):
        return None


def _ecc_warp(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    diag: Dict[str, Any],
    *,
    init_dx: float = 0.0,
    init_dy: float = 0.0,
):
    """Translation-only findTransformECC on a short pyramid. (cc, full-res 2x3) or None."""
    h, w = ref_gray.shape[:2]
    if h < 16 or w < 16 or cur_gray.shape[:2] != (h, w):
        diag["ecc_reject_reason"] = f"bad_shape_ref={h}x{w}_cur={cur_gray.shape[:2]}"
        return None
    shrink = min(1.0, _ECC_MAX_SIDE / float(max(h, w)))
    size = (max(32, int(round(w * shrink))), max(32, int(round(h * shrink))))
    ref_s = cv2.resize(ref_gray, size, interpolation=cv2.INTER_AREA)
    cur_s = cv2.resize(cur_gray, size, interpolation=cv2.INTER_AREA)
    pyr_r = [ref_s]
    pyr_c = [cur_s]
    for _ in range(_ECC_LEVELS - 1):
        pyr_r.append(cv2.pyrDown(pyr_r[-1]))
        pyr_c.append(cv2.pyrDown(pyr_c[-1]))
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        _ECC_ITERS,
        1e-3,
    )
    n_levels = len(pyr_r)
    # Full-res init (dx, dy) → coarsest pyramid coordinates.
    coarse_scale = shrink / float(2 ** (n_levels - 1))
    warp = np.eye(2, 3, dtype=np.float32)
    warp[0, 2] = float(init_dx) * coarse_scale
    warp[1, 2] = float(init_dy) * coarse_scale
    diag["ecc_initial_warp"] = _fmt_warp(warp)
    cc = None
    for level in range(n_levels - 1, -1, -1):
        im1 = np.ascontiguousarray(pyr_r[level], dtype=np.float32)
        im2 = np.ascontiguousarray(pyr_c[level], dtype=np.float32)
        # Keep only translation degrees of freedom.
        warp = np.array(
            [[1.0, 0.0, float(warp[0, 2])], [0.0, 1.0, float(warp[1, 2])]],
            dtype=np.float32,
        )
        try:
            cc, warp = cv2.findTransformECC(
                im1, im2, warp, cv2.MOTION_TRANSLATION, criteria, None, 5
            )
        except cv2.error as exc:
            diag["ecc_exception"] = f"L{level}:{exc}"
            # Retry from the scaled init at this level (not identity).
            level_scale = shrink / float(2 ** level)
            warp = np.eye(2, 3, dtype=np.float32)
            warp[0, 2] = float(init_dx) * level_scale
            warp[1, 2] = float(init_dy) * level_scale
            try:
                cc, warp = cv2.findTransformECC(
                    im1, im2, warp, cv2.MOTION_TRANSLATION, criteria, None, 5
                )
                diag["ecc_exception"] = f"L{level}_retry_ok_after:{exc}"
            except cv2.error as exc2:
                diag["ecc_exception"] = f"L{level}:{exc2}"
                cc = None
                warp = np.eye(2, 3, dtype=np.float32)
                warp[0, 2] = float(init_dx) * level_scale
                warp[1, 2] = float(init_dy) * level_scale
                if level == 0:
                    diag["ecc_converged"] = 0
                    diag["ecc_reject_reason"] = f"ecc_exception:{exc2}"
                    return None
                continue
        # Force translation form even if OpenCV wrote noise into the linear part.
        warp = np.array(
            [[1.0, 0.0, float(warp[0, 2])], [0.0, 1.0, float(warp[1, 2])]],
            dtype=np.float32,
        )
        if level > 0:
            warp = warp.copy()
            warp[0, 2] *= 2.0
            warp[1, 2] *= 2.0
    if cc is None or not np.isfinite(cc):
        diag["ecc_converged"] = 0
        diag["ecc_reject_reason"] = diag.get("ecc_reject_reason") or "ecc_no_correlation"
        return None
    diag["ecc_cc"] = f"{float(cc):.6f}"
    if float(cc) < _ECC_MIN_CC:
        diag["ecc_converged"] = 1
        diag["ecc_reject_reason"] = f"ecc_cc={float(cc):.4f}<{_ECC_MIN_CC}"
        return None
    diag["ecc_converged"] = 1
    full = np.eye(2, 3, dtype=np.float64)
    full[0, 2] = float(warp[0, 2]) / shrink
    full[1, 2] = float(warp[1, 2]) / shrink
    return float(cc), full


def _ecc_hit(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    n_detected: int = 0,
    *,
    init_dx: float = 0.0,
    init_dy: float = 0.0,
) -> Optional[Dict[str, Any]]:
    """Translation-only ECC when sparse tracking did not lock.

    Scale is not estimated (unavailable). conf_s stays 0 so depth/scale PD is not driven.
    Validation thresholds (cc, cells, reproj, coverage) are unchanged.
    """
    global _LAST_ECC_DIAG
    diag = _empty_ecc_diag()
    diag["ecc_invoked"] = 1
    diag["ecc_legacy_min_abs_inliers"] = int(MIN_ABS_INLIERS)
    diag["ecc_scale"] = "unavailable"
    _LAST_ECC_DIAG = diag
    if ref_gray.ndim != 2 or cur_gray.ndim != 2:
        diag["ecc_reject_reason"] = "not_grayscale"
        return None
    found = _ecc_warp(
        ref_gray, cur_gray, diag, init_dx=float(init_dx), init_dy=float(init_dy)
    )
    if found is None:
        return None
    cc, W = found
    dx = float(W[0, 2])
    dy = float(W[1, 2])
    diag["ecc_dx"] = f"{dx:.4f}"
    diag["ecc_dy"] = f"{dy:.4f}"
    h, w = ref_gray.shape[:2]
    if not np.isfinite([dx, dy]).all() or float(np.hypot(dx, dy)) > 0.5 * max(h, w):
        diag["ecc_reject_reason"] = f"ecc_shift_too_large_dx={dx:.2f}_dy={dy:.2f}"
        return None
    aligned = cv2.warpAffine(
        cur_gray,
        W.astype(np.float32),
        (w, h),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    # Overlap mask: warp a ones image with the same transform.
    ones = np.ones((h, w), dtype=np.float32)
    aligned_w = cv2.warpAffine(
        ones,
        W.astype(np.float32),
        (w, h),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid = aligned_w >= 0.999
    overlap = float(np.count_nonzero(valid)) / float(h * w)
    diag["ecc_overlap_ratio"] = f"{overlap:.4f}"
    if int(np.count_nonzero(valid)) >= 16:
        a = ref_gray[valid].astype(np.float64)
        b = aligned[valid].astype(np.float64)
        a = a - float(a.mean())
        b = b - float(b.mean())
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        post_zncc = float(np.dot(a, b) / denom) if denom > 1e-9 else float("nan")
    else:
        post_zncc = float("nan")
    diag["ecc_post_zncc"] = (
        "" if not np.isfinite(post_zncc) else f"{float(post_zncc):.4f}"
    )
    cols, rows = int(_ECC_GRID_COLS), int(_ECC_GRID_ROWS)
    pts = []
    support_cols: Set[int] = set()
    support_rows: Set[int] = set()
    n_oob = 0
    n_flat = 0
    n_eligible = 0
    n_disagree = 0
    min_std = float(_ECC_CELL_MIN_STD)
    min_zncc = float(_ECC_CELL_MIN_ZNCC)
    for j in range(rows):
        y0 = int(round(j * h / rows))
        y1 = int(round((j + 1) * h / rows))
        for i in range(cols):
            x0 = int(round(i * w / cols))
            x1 = int(round((i + 1) * w / cols))
            # Translation maps ref cell → current by +(dx, dy).
            oob = (
                x0 + dx < 1
                or x1 + dx > w - 2
                or y0 + dy < 1
                or y1 + dy > h - 2
                or not bool(np.all(valid[y0:y1, x0:x1]))
            )
            if oob:
                n_oob += 1
                continue
            patch_a = ref_gray[y0:y1, x0:x1].astype(np.float32)
            patch_b = aligned[y0:y1, x0:x1].astype(np.float32)
            if patch_a.size < 16 or float(patch_a.std()) < min_std or float(patch_b.std()) < min_std:
                n_flat += 1
                continue
            # Eligible: fully in-bounds with texture in both patches.
            n_eligible += 1
            patch_a = patch_a - float(patch_a.mean())
            patch_b = patch_b - float(patch_b.mean())
            denom = float(np.linalg.norm(patch_a) * np.linalg.norm(patch_b))
            if denom < 1e-3:
                n_disagree += 1
                continue
            zncc = float(np.dot(patch_a.ravel(), patch_b.ravel()) / denom)
            if zncc < min_zncc:
                n_disagree += 1
                continue
            pts.append(((x0 + x1) * 0.5, (y0 + y1) * 0.5))
            support_cols.add(i)
            support_rows.add(j)
    n_support = int(len(pts))
    # Accept floor is the configured minimum cell count. Ratio vs eligible is
    # logged only — raising required with eligible (e.g. 6<8 on 11 elig) was
    # rejecting usable ECC locks during arming.
    required = int(_ECC_MIN_SUPPORT_CELLS)
    ratio_required = int(
        math.ceil(float(_ECC_MIN_SUPPORT_RATIO) * float(max(0, n_eligible)))
    )
    support_ratio = (
        float(n_support) / float(n_eligible) if n_eligible > 0 else 0.0
    )
    diag["ecc_cells"] = str(n_support)
    diag["ecc_eligible_cells"] = str(int(n_eligible))
    diag["ecc_supporting_cells"] = str(n_support)
    diag["ecc_required_cells"] = str(int(required))
    diag["ecc_support_ratio"] = f"{support_ratio:.4f}"
    diag["ecc_ratio_required_cells"] = str(int(ratio_required))
    diag["ecc_flat_cells"] = str(int(n_flat))
    diag["ecc_oob_cells"] = str(int(n_oob))
    diag["ecc_disagreeing_cells"] = str(int(n_disagree))
    diag["ecc_supporting_rows"] = str(int(len(support_rows)))
    diag["ecc_supporting_columns"] = str(int(len(support_cols)))
    cell_reject = ""
    if n_support < required:
        cell_reject = f"ecc_cells={n_support}<{required}(elig={n_eligible})"
    elif len(support_cols) < int(_ECC_MIN_SUPPORT_COLS):
        cell_reject = (
            f"ecc_support_cols={len(support_cols)}<{int(_ECC_MIN_SUPPORT_COLS)}"
        )
    elif len(support_rows) < int(_ECC_MIN_SUPPORT_ROWS):
        cell_reject = (
            f"ecc_support_rows={len(support_rows)}<{int(_ECC_MIN_SUPPORT_ROWS)}"
        )
    if cell_reject:
        diag["ecc_reject_reason"] = cell_reject
    pts_a = np.asarray(pts, dtype=np.float32) if pts else None
    coverage = 0.0
    if pts_a is not None and len(pts_a) >= 3:
        try:
            coverage = float(
                cv2.contourArea(cv2.convexHull(pts_a)) / max(1.0, float(ref_gray.size))
            )
        except cv2.error:
            coverage = 0.0
    diag["ecc_coverage"] = f"{coverage:.4f}"
    y0c, y1c = int(0.15 * h), int(0.85 * h)
    x0c, x1c = int(0.15 * w), int(0.85 * w)
    try:
        residual, resp = cv2.phaseCorrelate(
            ref_gray[y0c:y1c, x0c:x1c].astype(np.float32),
            aligned[y0c:y1c, x0c:x1c].astype(np.float32),
        )
        diag["ecc_phase_dx"] = f"{float(residual[0]):.4f}"
        diag["ecc_phase_dy"] = f"{float(residual[1]):.4f}"
        diag["ecc_phase_response"] = f"{float(resp):.6f}"
        reproj = float(np.hypot(residual[0], residual[1]))
        diag["ecc_reproj"] = f"{reproj:.4f}"
    except cv2.error as exc:
        diag["ecc_exception"] = (diag.get("ecc_exception") or "") + f"|phaseCorrelate:{exc}"
        if not diag.get("ecc_reject_reason"):
            diag["ecc_reject_reason"] = f"phase_correlate_exception:{exc}"
        return None
    if cell_reject:
        return None
    if not np.isfinite(reproj) or reproj > MAX_ABS_REPROJ_PX:
        diag["ecc_reject_reason"] = f"ecc_reproj={reproj:.3f}>{MAX_ABS_REPROJ_PX}"
        return None
    if coverage < MIN_ABS_COVERAGE:
        diag["ecc_reject_reason"] = f"ecc_coverage={coverage:.4f}<{MIN_ABS_COVERAGE}"
        return None
    n = int(len(pts_a))
    diag["ecc_legacy_min_ok"] = str(int(n))
    frac = float(support_ratio) if n_eligible > 0 else 0.0
    reproj_n = 1.0 if reproj < 3.0 else max(0.0, 1.0 - (reproj - 3.0) / 10.0)
    conf_track = float(np.clip(0.50 * float(cc) + 0.30 * frac + 0.20 * reproj_n, 0.0, 1.0))
    H = np.eye(3, dtype=np.float64)
    H[0, 2] = dx
    H[1, 2] = dy
    # s=1.0 is a placeholder only — scale is unavailable; conf_s=0 blocks depth use.
    pose = SimilarityPose(dx, dy, 1.0, 0.0)
    diag["ecc_reject_reason"] = ""
    return dict(
        x=dx,
        y=dy,
        s=1.0,
        n=n,
        method="ecc_translation",
        coverage=coverage,
        reproj=reproj,
        conf_x=conf_track * 0.75,
        conf_y=conf_track * 0.75,
        conf_s=0.0,
        conf_track=conf_track,
        H=H,
        wide=False,
        pose=pose,
        n_detected=int(n_detected),
        n_tracked=n,
        fb_median=None,
        inlier_cell_fraction=_inlier_cell_fraction(pts_a, ref_gray.shape),
        scale_available=False,
        ecc_diag=dict(diag),
    )


def _lk_hit_dict(
    matcher,
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    *,
    allow_wide: bool,
    mask,
    detect,
) -> Optional[Dict[str, Any]]:
    """Build a match_pair hit from Lucas-Kanade / partial-affine / homography."""
    got = _lk_pair(matcher, ref_gray, cur_gray, allow_wide, mask, detect)
    if got is None:
        return None
    wide, x, y, H = got
    if x is None or y is None or len(x) < 6:
        return None
    sc = matcher.similarity(x, y)
    if not np.isfinite(sc) or abs(sc) < 1e-6:
        return None
    c = (np.array(cur_gray.shape[::-1], dtype=float) - 1) / 2
    if H is None:
        A = np.array([[sc.real, -sc.imag], [sc.imag, sc.real]], dtype=float)
        sh = A @ (c - x.mean(0)) + y.mean(0) - c
        method = "wide_similarity" if wide else "lk_similarity"
        pred = (A @ (x - x.mean(0)).T).T + y.mean(0)
        reproj = float(np.median(np.linalg.norm(pred - y, axis=1)))
        theta = float(np.angle(sc))
        scale = float(abs(sc))
    else:
        sh = cv2.perspectiveTransform(c.reshape(1, 1, 2), H).ravel() - c
        method = "wide_homography" if wide else "lk_homography"
        proj = cv2.perspectiveTransform(x.reshape(-1, 1, 2), H).reshape(-1, 2)
        reproj = float(np.median(np.linalg.norm(proj - y, axis=1)))
        theta = float(np.angle(sc))
        scale = float(abs(sc))
    try:
        hull = cv2.contourArea(cv2.convexHull(x.astype(np.float32)))
        coverage = float(hull / max(1.0, float(ref_gray.size)))
    except Exception:
        coverage = 0.0
    span = float(np.linalg.norm(np.ptp(x, axis=0)))
    span_ok = span >= 0.2 * max(ref_gray.shape)
    n = int(len(x))
    conf_track = float(
        np.clip(
            0.35 * min(1.0, n / 40.0)
            + 0.35 * min(1.0, coverage / 0.20)
            + 0.30 * (1.0 if reproj < 3.0 else max(0.0, 1.0 - (reproj - 3.0) / 10.0)),
            0.0,
            1.0,
        )
    )
    if not span_ok:
        conf_track *= 0.5
    conf_xy = conf_track * (0.85 if H is not None else 0.55)
    conf_s = conf_track * (0.55 if H is not None else 0.25) * (0.7 if coverage > 0.12 else 0.35)
    pose = SimilarityPose(float(sh[0]), float(sh[1]), scale, theta)
    n_det = count_features(detect) if detect is not None else count_features(ref_gray)
    return dict(
        x=float(sh[0]),
        y=float(sh[1]),
        s=scale,
        n=n,
        method=method,
        coverage=coverage,
        reproj=reproj,
        conf_x=conf_xy,
        conf_y=conf_xy,
        conf_s=float(np.clip(conf_s, 0.0, 1.0)),
        conf_track=conf_track,
        H=H,
        wide=bool(wide),
        pose=pose,
        n_detected=int(n_det),
        n_tracked=n,
        scale_available=True,
        translation_valid=True,
        scale_valid=True,
        rotation_valid=True,
    )


def _init_shift_scale(matcher, ref_id: Optional[int]) -> Tuple[float, float, float]:
    last = getattr(matcher, "_last_reliable_shift", None)
    if last is None:
        return 0.0, 0.0, 1.0
    try:
        if len(last) >= 4:
            ldx, ldy, lref, lsc = last[0], last[1], last[2], last[3]
        else:
            ldx, ldy, lref = last[0], last[1], last[2]
            lsc = 1.0
    except Exception:
        return 0.0, 0.0, 1.0
    if ref_id is not None and lref is not None and int(lref) != int(ref_id):
        return 0.0, 0.0, 1.0
    if not np.isfinite([ldx, ldy, lsc]).all() or float(lsc) <= 0.2:
        return 0.0, 0.0, 1.0
    return float(ldx), float(ldy), float(lsc)


def _store_reliable_shift(
    matcher, dx: float, dy: float, ref_id: Optional[int], scale: float = 1.0
) -> None:
    try:
        matcher._last_reliable_shift = (float(dx), float(dy), ref_id, float(scale))
    except Exception:
        pass


def _empty_edge_normal_diag() -> Dict[str, Any]:
    from edge_normal_scale import edge_normal_diag_dict

    return edge_normal_diag_dict(None)


def _maybe_complement_joint_with_edge_normal(
    matcher, hit: Dict[str, Any], ref_gray, cur_gray
) -> Dict[str, Any]:
    """Optionally estimate edge-normal scale and fuse into joint hit."""
    from edge_normal_scale import (
        complement_joint_hit_with_edge_normal,
        controller_edge_config,
        edge_normal_diag_dict,
        estimate_edge_normal_scale,
    )

    if not EDGE_NORMAL_SCALE_ENABLE:
        diag = _empty_edge_normal_diag()
        diag["scale_source"] = "joint" if hit.get("scale_valid") else "none"
        hit["edge_normal_diag"] = diag
        try:
            matcher._last_edge_normal_diag = diag
        except Exception:
            pass
        return hit

    joint_scale_ok = bool(hit.get("scale_valid"))
    # Default: always estimate. Legacy skip only when BOTH always/complement are off.
    run = bool(EDGE_NORMAL_ALWAYS or EDGE_NORMAL_COMPLEMENT or not joint_scale_ok)
    if not run:
        diag = _empty_edge_normal_diag()
        diag["scale_source"] = "joint" if joint_scale_ok else "none"
        diag["edge_normal_rejection_reason"] = "skipped_edge_disabled"
        hit["edge_normal_diag"] = diag
        try:
            matcher._last_edge_normal_diag = diag
        except Exception:
            pass
        return hit

    cfg = controller_edge_config()
    try:
        est = estimate_edge_normal_scale(
            ref_gray,
            cur_gray,
            cfg=cfg,
            init_tx=float(hit.get("x") or 0.0),
            init_ty=float(hit.get("y") or 0.0),
            init_theta_deg=0.0,
            init_scale=1.0,
        )
    except Exception as exc:
        diag = _empty_edge_normal_diag()
        diag["edge_normal_invoked"] = 1
        diag["edge_normal_rejection_reason"] = f"exception:{exc}"
        diag["scale_source"] = "joint" if joint_scale_ok else "none"
        hit["edge_normal_diag"] = diag
        try:
            matcher._last_edge_normal_diag = diag
        except Exception:
            pass
        return hit

    hit = complement_joint_hit_with_edge_normal(
        hit, est, enable_complement=bool(EDGE_NORMAL_COMPLEMENT)
    )
    try:
        matcher._last_edge_normal_diag = dict(hit.get("edge_normal_diag") or edge_normal_diag_dict(est))
    except Exception:
        pass
    return hit


def _strip_control_scale(hit: Dict[str, Any], *, scale_source: str = "none") -> Dict[str, Any]:
    """Force controller scale undecided (used for joint translation-only fallback)."""
    hit["s"] = 1.0
    hit["raw_s"] = hit.get("raw_s", 1.0)
    hit["scale_valid"] = False
    hit["scale_available"] = False
    hit["conf_s"] = 0.0
    pose = hit.get("pose")
    if pose is not None:
        for attr in ("s", "scale"):
            if hasattr(pose, attr):
                try:
                    setattr(pose, attr, 1.0)
                except Exception:
                    pass
    diag = hit.get("edge_normal_diag")
    if not isinstance(diag, dict):
        diag = _empty_edge_normal_diag()
    diag["scale_source"] = str(scale_source or "none")
    diag["edge_normal_used"] = 0
    hit["edge_normal_diag"] = diag
    return hit


def hit_needs_scale_rekey(hit: Optional[Dict[str, Any]]) -> bool:
    """True when missing scale confidence should push a new absolute reference.

    ``conf_s==0`` while merely waiting on the async edge worker is normal between
    frames — that alone must not thrash soft-rekey. A completed edge rejection,
    held scale after failure, or scale stripped from the hit does.
    """
    if not hit:
        return False
    try:
        conf = float(hit.get("conf_s") or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    avail = bool(hit.get("scale_available", True))
    if conf > 0.0 and avail:
        return False
    diag = hit.get("edge_normal_diag") if isinstance(hit.get("edge_normal_diag"), dict) else {}
    rej = str(diag.get("edge_normal_rejection_reason") or "")
    src = str(diag.get("scale_source") or "")
    if rej == "async_pending" or src == "pending_edge_normal_async":
        return False
    if rej and rej != "async_pending":
        return True
    if src in ("held_pending_edge_normal_async", "none"):
        return True
    return (not avail) and conf <= 0.0


def _set_hit_pose_scale(hit: Dict[str, Any], s_use: float) -> None:
    """Write scale onto hit + SimilarityPose (attribute is ``scale``, not ``s``)."""
    s = float(s_use)
    if not np.isfinite(s) or s <= 1e-6:
        s = 1.0
    hit["s"] = s
    hit["raw_s"] = s
    pose = hit.get("pose")
    if pose is None:
        return
    for attr in ("scale", "s"):
        if hasattr(pose, attr):
            try:
                setattr(pose, attr, s)
            except Exception:
                pass


def _lk_hop_scale_delta(matcher, hit: Dict[str, Any]) -> float:
    """Frame-to-frame LK+Sim2 scale hop into the current frame (1.0 if unknown).

    Only trusted when the incremental Sim2 scale is marked valid — raw/invalid
    hops (e.g. ~0.80) must not rewrite control s when a late edge is caught up
    (flight 233407 frames 160→162: 1.054→0.843 with edge stuck at 1.018).
    """
    tracker = getattr(matcher, "_lk_sim2_tracker", None)
    inc = getattr(tracker, "last_incremental", None) if tracker is not None else None
    if (
        inc is not None
        and bool(getattr(inc, "ok", False))
        and bool(getattr(inc, "scale_valid", False))
    ):
        try:
            s = float(getattr(inc, "scale_raw", 1.0) or 1.0)
            if np.isfinite(s) and s > 1e-6:
                return s
        except (TypeError, ValueError):
            pass
    return 1.0


def _lk_hop_xy_delta(matcher) -> Optional[Tuple[float, float]]:
    """Frame-to-frame LK center translation hop (None if not a trusted incremental)."""
    tracker = getattr(matcher, "_lk_sim2_tracker", None)
    if tracker is None:
        return None
    inc = getattr(tracker, "last_incremental", None)
    acc = getattr(tracker, "last_accumulated", None)
    if inc is None or not bool(getattr(inc, "ok", False)):
        return None
    # Oneshot reseed is ref→cur, not prev→cur — never treat as a hop.
    if int((getattr(inc, "diag", None) or {}).get("reseed_oneshot", 0) or 0):
        return None
    # Prefer acc.inc_dx (filled by tracker); else incremental result dx/dy.
    dx = dy = float("nan")
    if acc is not None:
        try:
            dx = float(getattr(acc, "inc_dx", float("nan")))
            dy = float(getattr(acc, "inc_dy", float("nan")))
        except (TypeError, ValueError):
            dx = dy = float("nan")
    if not (np.isfinite(dx) and np.isfinite(dy)):
        try:
            dx = float(getattr(inc, "dx", float("nan")))
            dy = float(getattr(inc, "dy", float("nan")))
        except (TypeError, ValueError):
            dx = dy = float("nan")
    if not (np.isfinite(dx) and np.isfinite(dy)):
        return None
    return float(dx), float(dy)


def _coast_xy_from_last_hop(
    matcher,
    *,
    cur_gray,
    frame_id,
    capture_t,
    n_det: int = 0,
) -> Optional[Dict[str, Any]]:
    """When LK-vs-ref fails, re-apply the last consecutive Δx/Δy until a new ref.

    Keeps ctrl XY continuous using the hop ring (same idea as scale hop hold).
    """
    from edge_normal_async import last_lk_xy_delta

    tracker = getattr(matcher, "_lk_sim2_tracker", None)
    if tracker is None:
        return None
    hop = last_lk_xy_delta(matcher)
    if hop is None:
        return None
    hop_dx, hop_dy = float(hop[0]), float(hop[1])
    last = getattr(tracker, "last_accumulated", None)
    if last is None or not bool(getattr(last, "ok", False)):
        return None
    try:
        tracker.bridge_translation(hop_dx, hop_dy)
    except Exception:
        return None
    fid = int(frame_id) if frame_id is not None else -1
    if fid >= 0:
        tracker.prev_gray = cur_gray.copy()
        tracker.prev_frame_id = fid
        if capture_t is not None:
            try:
                tracker.prev_capture_t = float(capture_t)
            except (TypeError, ValueError):
                pass
    # Synthesize a held measurement at coasted ctrl XY; scale stays held (not fresh).
    kept = _lk_sim2_result_to_hit(last, n_det=int(n_det or 0))
    if kept is None:
        return None
    cx = float(tracker.ctrl_x)
    cy = float(tracker.ctrl_y)
    held = getattr(matcher, "_last_control_scale", None)
    try:
        held_f = float(held) if held is not None else None
    except (TypeError, ValueError):
        held_f = None
    s_keep = (
        held_f
        if held_f is not None and np.isfinite(held_f) and held_f > 1e-6
        else float(getattr(last, "scale_raw", 1.0) or 1.0)
    )
    kept["x"] = cx
    kept["y"] = cy
    kept["pose"] = SimilarityPose(cx, cy, float(s_keep), 0.0)
    _set_hit_pose_scale(kept, float(s_keep))
    kept["scale_valid"] = False
    kept["scale_available"] = False
    kept["conf_s"] = 0.0
    kept["conf_x"] = min(float(kept.get("conf_x") or 0.0), 0.45)
    kept["conf_y"] = min(float(kept.get("conf_y") or 0.0), 0.45)
    kept["dx_valid"] = True
    kept["dy_valid"] = True
    kept["method"] = "lk_sim2+xy_hop_coast"
    kept["estimator_switch"] = 1
    kept["discontinuity"] = 0
    kept["source"] = "xy_hop_coast"
    diag = dict(kept.get("lk_sim2_diag") or {})
    diag["xy_hop_coast_dx"] = float(hop_dx)
    diag["xy_hop_coast_dy"] = float(hop_dy)
    kept["lk_sim2_diag"] = diag
    try:
        matcher._last_match_fail_reason = ""
    except Exception:
        pass
    return kept


# Single async-edge apply may not jump relative s by more than this fraction of
# the held relative scale. Larger one-shot moves after a new ref are almost
# always false basins (20261218-104943 frames 306→308: 0.996→0.878→0.770 while
# offline edge vs the new ref stayed ≈1.00–1.02).
EDGE_ASYNC_MAX_REL_STEP = 0.10


def _edge_rel_step_ok(held: Optional[float], s_use: float) -> bool:
    """True when s_use is within EDGE_ASYNC_MAX_REL_STEP of held (or no hold yet)."""
    try:
        s = float(s_use)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(s) or s <= 1e-6:
        return False
    if held is None:
        return True
    try:
        h = float(held)
    except (TypeError, ValueError):
        return True
    if not np.isfinite(h) or h <= 1e-6:
        return True
    return abs(s / h - 1.0) <= float(EDGE_ASYNC_MAX_REL_STEP) + 1e-12


def _consecutive_edge_init(matcher) -> Tuple[float, float, float]:
    """LK incremental pose guess for a consecutive-frame edge comparison."""
    tracker = getattr(matcher, "_lk_sim2_tracker", None)
    inc = getattr(tracker, "last_incremental", None) if tracker is not None else None
    tx = ty = th = 0.0
    if inc is not None and bool(getattr(inc, "ok", False)):
        try:
            dx = float(getattr(inc, "dx", 0.0) or 0.0)
            dy = float(getattr(inc, "dy", 0.0) or 0.0)
            if np.isfinite(dx):
                tx = dx
            if np.isfinite(dy):
                ty = dy
        except (TypeError, ValueError):
            pass
        try:
            th_v = float(getattr(inc, "theta_deg", 0.0) or 0.0)
            if np.isfinite(th_v):
                th = th_v
        except (TypeError, ValueError):
            pass
    return float(tx), float(ty), float(th)


def _edge_ds_usable(async_res) -> bool:
    """True when a completed consecutive result carries a finite ds to multiply."""
    if async_res is None:
        return False
    if bool(getattr(async_res, "ds_available", False)):
        pass
    elif bool(getattr(async_res, "scale_valid", False)):
        pass
    else:
        return False
    try:
        ds = float(getattr(async_res, "scale", 1.0) or 1.0)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(ds) and ds > 1e-6)


def _publish_control_scale(
    matcher,
    hit: Dict[str, Any],
    s_use: float,
    *,
    conf_s: float,
    frame_id: int,
) -> None:
    from edge_normal_async import record_scale_at_frame

    _set_hit_pose_scale(hit, float(s_use))
    hit["scale_valid"] = True
    hit["scale_available"] = True
    hit["conf_s"] = float(max(0.0, conf_s))
    try:
        matcher._last_control_scale = float(s_use)
        matcher._ds_scale_live = True
    except Exception:
        pass
    if int(frame_id) >= 0:
        record_scale_at_frame(matcher, frame_id=int(frame_id), s=float(s_use))


def _apply_async_edge_normal_scale(
    matcher,
    hit: Dict[str, Any],
    ref_gray,
    cur_gray,
    *,
    frame_id,
    ref_id,
    capture_t,
    max_age_ms: float = 400.0,
) -> Dict[str, Any]:
    """Maintain s by multiplying consecutive ds (async edge, LK fill-in).

    - Submit the latest frame; the worker compares it to the last accepted frame.
      Dropped frames in the middle are fine: that ds covers the gap.
    - Use the edge ds even when conf_s=0, as long as a finite ds was estimated.
    - While waiting, multiply s by the LK+Sim2 hop, clamped to ±2%.
    - When the edge result returns, ignore LK ds on the covered interval and
      replace it with the edge ds, then catch up with later LK hops.
    """
    from edge_normal_async import (
        LK_SCALE_DELTA_MAX,
        LK_SCALE_MAX_REL_STEP,
        apply_consecutive_edge_ds,
        clamp_lk_scale_step,
        clear_lk_scale_deltas,
        get_edge_normal_worker,
        record_lk_scale_delta,
        record_scale_at_frame,
    )

    lk_scale_raw = float(hit.get("raw_s") or hit.get("s") or 1.0)
    if not np.isfinite(lk_scale_raw) or lk_scale_raw <= 1e-6:
        lk_scale_raw = 1.0
    hit["lk_scale_raw"] = lk_scale_raw

    held = getattr(matcher, "_last_control_scale", None)
    try:
        held_f = float(held) if held is not None else None
    except (TypeError, ValueError):
        held_f = None
    if held_f is None or not np.isfinite(held_f) or held_f <= 1e-6:
        held_f = None
    s_base = held_f if held_f is not None else 1.0
    live = bool(getattr(matcher, "_ds_scale_live", False))
    _set_hit_pose_scale(hit, s_base)
    hit["scale_valid"] = bool(live)
    hit["scale_available"] = bool(live)
    hit["conf_s"] = 0.45 if live else 0.0

    diag = dict(hit.get("edge_normal_diag") or _empty_edge_normal_diag())
    diag["edge_normal_async"] = 1
    diag["lk_scale_raw"] = f"{lk_scale_raw:.6f}"
    diag["scale_source"] = "pending_edge_normal_async"
    diag["edge_normal_used"] = 0
    if held_f is not None:
        diag["held_control_scale"] = f"{held_f:.6f}"

    try:
        worker = get_edge_normal_worker()
        tracker = getattr(matcher, "_lk_sim2_tracker", None)
        ref_gen = int(getattr(tracker, "reference_generation", 0) or 0)
        fid = int(frame_id) if frame_id is not None else -1
        rid = int(ref_id) if ref_id is not None else -1
        cap = float(capture_t) if capture_t is not None else 0.0

        prev_gen = getattr(matcher, "_lk_scale_delta_ref_gen", None)
        if prev_gen is not None and int(prev_gen) != int(ref_gen):
            clear_lk_scale_deltas(matcher)
            live = False
            s_base = 1.0
            held_f = 1.0
            try:
                matcher._last_control_scale = 1.0
                matcher._ds_scale_live = False
            except Exception:
                pass
        try:
            matcher._lk_scale_delta_ref_gen = int(ref_gen)
        except Exception:
            pass

        hop = 1.0
        hop_trusted = False
        if fid >= 0:
            hop = float(_lk_hop_scale_delta(matcher, hit))
            hop_trusted = abs(float(hop) - 1.0) > 1e-12 or _lk_hop_is_trusted(matcher)
            record_lk_scale_delta(matcher, frame_id=fid, delta=hop)
            diag["lk_scale_hop"] = f"{float(hop):.6f}"

        init_tx, init_ty, init_th = _consecutive_edge_init(matcher)
        if hasattr(worker, "ensure_consecutive_chain") and ref_gray is not None and rid >= 0:
            worker.ensure_consecutive_chain(ref_gray, rid, ref_gen)
            if getattr(matcher, "_scale_rel_hist", None) in (None, ()) or (
                hasattr(matcher._scale_rel_hist, "__len__")
                and len(matcher._scale_rel_hist) == 0
            ):
                record_scale_at_frame(matcher, frame_id=rid, s=1.0)

        if fid >= 0 and rid >= 0 and cur_gray is not None:
            submit_ref = ref_gray if ref_gray is not None else cur_gray
            worker.submit(
                frame_id=fid,
                reference_id=rid,
                reference_generation=ref_gen,
                capture_t=cap,
                ref_gray=submit_ref,
                cur_gray=cur_gray,
                lk_scale=lk_scale_raw,
                init_tx=float(init_tx),
                init_ty=float(init_ty),
                init_theta_deg=float(init_th),
            )

        # Consecutive ds stays useful after the old 250 ms freshness window;
        # LK fill-in is replaced whenever the result actually returns.
        poll_age_ms = max(float(max_age_ms), 30000.0)
        applied_raw = getattr(matcher, "_edge_ds_applied_to_id", -1)
        try:
            applied_to = int(applied_raw) if applied_raw is not None else -1
        except (TypeError, ValueError):
            applied_to = -1

        async_res = None
        # Drain every completed consecutive pair so a dropped poll cannot lose a ds.
        for _ in range(16):
            cand = worker.poll(
                current_frame_id=fid,
                reference_id=rid,
                reference_generation=ref_gen,
                current_capture_t=cap,
                max_age_ms=float(poll_age_ms),
                max_age_frames=max(int(LK_SCALE_DELTA_MAX), 48),
            )
            if cand is None:
                break
            async_res = cand
            if not _edge_ds_usable(cand):
                worker.mark_applied(int(cand.frame_id))
                continue
            if int(cand.frame_id) <= applied_to:
                worker.mark_applied(int(cand.frame_id))
                continue
            prev_id = int(getattr(cand, "prev_frame_id", -1) or -1)
            if prev_id < 0:
                prev_id = int(cand.frame_id) - 1
            ds = float(cand.scale)
            s_use, prop, n_hops = apply_consecutive_edge_ds(
                matcher,
                ds=ds,
                prev_frame_id=prev_id,
                edge_frame_id=int(cand.frame_id),
                current_frame_id=int(fid),
                held=float(getattr(matcher, "_last_control_scale", s_base) or s_base),
            )
            raw_conf = float(getattr(cand, "conf_s", 0.0) or 0.0)
            conf = raw_conf if raw_conf > 0.0 else 0.35
            age_ms_i = 1000.0 * max(0.0, cap - float(cand.capture_t))
            if age_ms_i > 0.0 and poll_age_ms > 0.0:
                conf *= float(max(0.35, 1.0 - 0.5 * (age_ms_i / poll_age_ms)))
            _publish_control_scale(matcher, hit, s_use, conf_s=conf, frame_id=fid)
            s_base = float(s_use)
            applied_to = int(cand.frame_id)
            try:
                matcher._edge_ds_applied_to_id = applied_to
            except Exception:
                pass
            worker.mark_applied(applied_to)
            async_res = cand
            diag.update(cand.diag or {})
            diag["edge_normal_used"] = 1
            diag["edge_normal_invoked"] = 1
            diag["scale_source"] = "edge_normal_async"
            diag["edge_normal_async_frame_id"] = int(cand.frame_id)
            diag["edge_normal_async_prev_frame_id"] = int(prev_id)
            diag["edge_normal_async_age_ms"] = f"{age_ms_i:.1f}"
            diag["edge_normal_async_age_frames"] = int(fid) - int(cand.frame_id)
            diag["edge_normal_async_propagation"] = prop
            diag["edge_normal_async_lk_hops"] = int(n_hops)
            diag["edge_normal_async_ds"] = f"{ds:.6f}"
            diag["edge_normal_async_scale_raw"] = f"{ds:.6f}"
            diag["edge_normal_async_scale_propagated"] = f"{float(s_use):.6f}"
            diag["edge_normal_conf_raw"] = f"{raw_conf:.4f}"
            diag["edge_normal_rejection_reason"] = str(
                getattr(cand, "rejection_reason", "") or ""
            )
            method = str(hit.get("method") or "lk_sim2")
            if "edge_normal" not in method:
                hit["method"] = method + "+edge_normal_async"
        diag.update(worker.stats())

        new_edge = bool(diag.get("edge_normal_used"))

        if not new_edge:
            # Fill the async gap with the clamped LK hop.
            if hop_trusted and fid >= 0:
                s_lk = float(clamp_lk_scale_step(s_base, float(s_base) * float(hop)))
                lk_conf = 0.45
                inc = getattr(tracker, "last_incremental", None) if tracker is not None else None
                if inc is not None:
                    try:
                        lk_conf = float(getattr(inc, "conf_s", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        lk_conf = 0.0
                    if lk_conf <= 0.0:
                        lk_conf = 0.45
                _publish_control_scale(matcher, hit, s_lk, conf_s=lk_conf, frame_id=fid)
                diag["scale_source"] = "lk_sim2_ds"
                diag["lk_scale_step_clamped"] = f"{float(s_lk):.6f}"
                diag["lk_scale_max_rel_step"] = f"{float(LK_SCALE_MAX_REL_STEP):.4f}"
                live = True
            elif live and fid >= 0:
                record_scale_at_frame(matcher, frame_id=fid, s=float(s_base))
                hit["scale_valid"] = True
                hit["scale_available"] = True
                hit["conf_s"] = 0.45
                diag["scale_source"] = "held_lk_or_edge_ds"

            why = ""
            if async_res is not None and not _edge_ds_usable(async_res):
                why = str(async_res.rejection_reason or "edge_normal_invalid")
            elif async_res is not None and int(async_res.frame_id) <= applied_to:
                why = "async_already_applied"
            else:
                why = "async_pending"
            if not hop_trusted:
                diag["edge_normal_rejection_reason"] = why
                if diag.get("scale_source") in (
                    "pending_edge_normal_async",
                    "held_lk_or_edge_ds",
                ):
                    if not live:
                        diag["scale_source"] = (
                            "held_pending_edge_normal_async"
                            if held_f is not None
                            else "pending_edge_normal_async"
                        )
            else:
                diag["edge_normal_rejection_reason"] = why
            diag["edge_normal_used"] = 0
            if async_res is not None:
                diag["edge_normal_invoked"] = 1
                diag["edge_normal_ms"] = f"{float(async_res.processing_ms):.2f}"
                diag["edge_normal_async_frame_id"] = int(async_res.frame_id)

        matcher._last_edge_normal_diag = diag
        hit["edge_normal_diag"] = diag
    except Exception as exc:
        diag["edge_normal_rejection_reason"] = f"async_error:{exc}"
        diag["scale_source"] = (
            "held_pending_edge_normal_async"
            if held_f is not None
            else "pending_edge_normal_async"
        )
        try:
            matcher._last_edge_normal_diag = diag
        except Exception:
            pass
        hit["edge_normal_diag"] = diag
    return hit


def _lk_hop_is_trusted(matcher) -> bool:
    tracker = getattr(matcher, "_lk_sim2_tracker", None)
    inc = getattr(tracker, "last_incremental", None) if tracker is not None else None
    return bool(
        inc is not None
        and bool(getattr(inc, "ok", False))
        and bool(getattr(inc, "scale_valid", False))
    )


def _lk_sim2_result_to_hit(res, *, n_det: int = 0) -> Optional[Dict[str, Any]]:
    """Map LkSim2Result → match_pair hit dict (controller contract)."""
    import math as _math

    if res is None or not bool(getattr(res, "ok", False)):
        return None
    dx = float(res.dx)
    dy = float(res.dy)
    scale_valid = bool(res.scale_valid)
    s = float(res.scale_raw) if scale_valid else 1.0
    theta = (
        float(_math.radians(float(res.theta_deg)))
        if bool(res.rotation_valid) and _math.isfinite(float(res.theta_deg))
        else 0.0
    )
    n = int(max(1, int(res.n_inliers or 0)))
    # Spatial coverage proxy from tracked points.
    coverage = 0.0
    try:
        pts = getattr(res, "prev_pts", None)
        if pts is not None and len(pts) >= 3:
            hull = cv2.contourArea(cv2.convexHull(pts.astype(np.float32)))
            coverage = float(hull / float(320 * 240))
    except Exception:
        coverage = 0.0
    reproj = float(res.median_reproj) if np.isfinite(float(res.median_reproj)) else 99.0
    conf_x = float(res.conf_x) if bool(res.dx_valid) else 0.0
    conf_y = float(res.conf_y) if bool(res.dy_valid) else 0.0
    conf_s = float(res.conf_s) if scale_valid else 0.0
    conf_track = float(
        np.clip(
            0.35 * min(1.0, n / 30.0)
            + 0.35 * min(1.0, coverage / 0.12)
            + 0.30 * (1.0 if reproj < 2.5 else max(0.0, 1.0 - (reproj - 2.5) / 8.0)),
            0.0,
            1.0,
        )
    )
    # Controller XY from tracker (inc_sum / inverse / legacy). Pose for composition
    # uses translation-only SimilarityPose so absolute compose does not re-introduce
    # rotation×Y coupling into Measurement.x/y (rotation kept in diagnostics).
    ctrl_dx = float(getattr(res, "ctrl_dx", dx))
    ctrl_dy = float(getattr(res, "ctrl_dy", dy))
    pose = SimilarityPose(ctrl_dx, ctrl_dy, s, 0.0)
    scale_source = "LK_SIM2" if scale_valid else "none"
    diag = _empty_edge_normal_diag()
    diag["scale_source"] = scale_source
    return dict(
        x=ctrl_dx,
        y=ctrl_dy,
        s=s,
        raw_s=float(res.scale_raw),
        n=n,
        method="lk_sim2",
        coverage=coverage,
        reproj=reproj,
        conf_x=conf_x,
        conf_y=conf_y,
        conf_s=conf_s,
        conf_track=conf_track,
        H=None,
        wide=False,
        pose=pose,
        n_detected=int(n_det),
        n_tracked=int(res.n_tracked or n),
        fb_median=float(res.median_fb_err)
        if np.isfinite(float(res.median_fb_err))
        else None,
        inlier_cell_fraction=0.0,
        scale_available=scale_valid,
        translation_valid=bool(res.dx_valid or res.dy_valid),
        scale_valid=scale_valid,
        rotation_valid=bool(res.rotation_valid),
        dx_valid=bool(res.dx_valid),
        dy_valid=bool(res.dy_valid),
        soft_overlap=False,
        edge_normal_diag=diag,
        theta_deg=float(getattr(res, "theta_ref_deg", res.theta_deg) or 0.0),
        theta_inc_deg=float(getattr(res, "theta_inc_deg", 0.0) or 0.0),
        theta_ref_deg=float(getattr(res, "theta_ref_deg", res.theta_deg) or 0.0),
        coordinate_system=str(getattr(res, "ctrl_xy_mode", "inc_sum") or "inc_sum"),
        source="lk_sim2",
        lk_sim2_diag={
            "processing_ms": float(res.processing_ms),
            "detect_ms": float(res.detect_ms),
            "flow_fwd_ms": float(res.flow_fwd_ms),
            "flow_bwd_ms": float(res.flow_bwd_ms),
            "ransac_ms": float(res.ransac_ms),
            "scale_conf_ms": float(res.scale_conf_ms),
            "n_inliers": int(res.n_inliers),
            "n_tracked": int(res.n_tracked),
            "inlier_ratio": float(res.inlier_ratio),
            "scale_raw": float(res.scale_raw),
            "scale_valid": int(scale_valid),
            "scale_direction": str(res.scale_direction),
            "scale_rejection_reason": str(res.scale_rejection_reason or ""),
            "chain_ok": int(bool(res.chain_ok)),
            "theta_deg": float(res.theta_deg),
            "theta_inc_deg": float(getattr(res, "theta_inc_deg", 0.0) or 0.0),
            "theta_ref_deg": float(getattr(res, "theta_ref_deg", res.theta_deg) or 0.0),
            "ctrl_xy_mode": str(getattr(res, "ctrl_xy_mode", "") or ""),
            "legacy_dx": float(getattr(res, "legacy_dx", 0.0) or 0.0),
            "legacy_dy": float(getattr(res, "legacy_dy", 0.0) or 0.0),
            "inc_dx": float(getattr(res, "inc_dx", 0.0) or 0.0),
            "inc_dy": float(getattr(res, "inc_dy", 0.0) or 0.0),
            "inv_dx": float(getattr(res, "inv_dx", 0.0) or 0.0),
            "inv_dy": float(getattr(res, "inv_dy", 0.0) or 0.0),
            "rot_cross_x": float(getattr(res, "rot_cross_x", 0.0) or 0.0),
            "pair_median_scale": float(res.pair_median_scale)
            if np.isfinite(float(res.pair_median_scale))
            else "",
        },
    )


def _run_lk_sim2_match(
    matcher,
    ref_gray,
    cur_gray,
    *,
    ref_id,
    rem,
    n_det,
):
    """Primary LK+Sim(2) estimate; optional edge-normal only when LK scale invalid."""
    from lk_sim2_estimator import estimate_lk_sim2

    try:
        matcher._last_edge_normal_diag = _empty_edge_normal_diag()
    except Exception:
        pass

    tracker = getattr(matcher, "_lk_sim2_tracker", None)
    frame_id = getattr(matcher, "_lk_sim2_frame_id", None)
    capture_t = getattr(matcher, "_lk_sim2_capture_t", None)
    if capture_t is None:
        capture_t = getattr(matcher, "_joint_capture_t", None)

    use = None
    used_incremental_hop = False
    # Consecutive-frame accumulation when tracker is locked to this reference.
    if (
        tracker is not None
        and ref_id is not None
        and int(getattr(tracker, "reference_id", -1)) == int(ref_id)
        and getattr(tracker, "ref_gray", None) is not None
        and frame_id is not None
    ):
        _inc, acc = tracker.process_frame(
            cur_gray, int(frame_id), float(capture_t if capture_t is not None else 0.0)
        )
        use = acc if acc.ok else None
        used_incremental_hop = bool(use is not None)
        if use is None:
            # Broken incremental chain: try verified one-shot against the reference.
            oneshot = estimate_lk_sim2(ref_gray, cur_gray)
            if oneshot.ok and oneshot.sim2 is not None:
                h, w = cur_gray.shape[:2]
                cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
                # Re-seed Sim2 from oneshot; reset ctrl sum to oneshot center_disp
                # (discontinuity vs prior ctrl — marked in diag).
                ldx, ldy = oneshot.sim2.center_displacement(cx, cy)
                tracker.T_ref_prev = oneshot.sim2
                tracker.ctrl_x = float(ldx)
                tracker.ctrl_y = float(ldy)
                tracker.chain_ok = True
                oneshot.ctrl_dx = float(tracker.ctrl_x)
                oneshot.ctrl_dy = float(tracker.ctrl_y)
                oneshot.legacy_dx, oneshot.legacy_dy = float(ldx), float(ldy)
                oneshot.ctrl_xy_mode = "inc_sum_reseed"
                oneshot.dx, oneshot.dy = oneshot.ctrl_dx, oneshot.ctrl_dy
                oneshot.theta_ref_deg = float(oneshot.theta_deg)
                oneshot.theta_inc_deg = float(oneshot.theta_deg)
                oneshot.diag = dict(oneshot.diag or {})
                oneshot.diag["reseed_oneshot"] = 1
                use = oneshot
                tracker.prev_gray = cur_gray.copy()
                tracker.prev_frame_id = int(frame_id)
                tracker.prev_capture_t = float(
                    capture_t if capture_t is not None else 0.0
                )
                tracker.last_incremental = oneshot
                tracker.last_accumulated = oneshot
            else:
                # LK-vs-ref failed: coast with last consecutive Δx/Δy until new ref.
                coasted = _coast_xy_from_last_hop(
                    matcher,
                    cur_gray=cur_gray,
                    frame_id=frame_id,
                    capture_t=capture_t,
                    n_det=int(n_det or 0),
                )
                if coasted is not None:
                    use = None  # publish via coasted hit below
                    hit = coasted
                    # Skip normal hit build; jump to edge/projection path.
                    return _finish_lk_sim2_hit(
                        matcher,
                        hit,
                        use=None,
                        ref_gray=ref_gray,
                        cur_gray=cur_gray,
                        ref_id=ref_id,
                        frame_id=frame_id,
                        capture_t=capture_t,
                        rem=rem,
                    )
    else:
        use = estimate_lk_sim2(ref_gray, cur_gray)
        if use is not None and use.ok and use.sim2 is not None:
            h, w = cur_gray.shape[:2]
            cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
            ldx, ldy = use.sim2.center_displacement(cx, cy)
            use.ctrl_dx, use.ctrl_dy = float(ldx), float(ldy)
            use.legacy_dx, use.legacy_dy = float(ldx), float(ldy)
            use.ctrl_xy_mode = "oneshot"
            use.dx, use.dy = use.ctrl_dx, use.ctrl_dy
            use.theta_ref_deg = float(use.theta_deg)
            use.theta_inc_deg = float(use.theta_deg)

    if use is None or not use.ok:
        why = (
            getattr(use, "scale_rejection_reason", None)
            if use is not None
            else "lk_sim2_failed"
        ) or "lk_sim2_failed"
        try:
            matcher._last_match_fail_reason = why
        except Exception:
            pass
        return None

    hit = _lk_sim2_result_to_hit(use, n_det=int(n_det or 0))
    if hit is None:
        try:
            matcher._last_match_fail_reason = "lk_sim2_empty_hit"
        except Exception:
            pass
        return None

    # Record consecutive-frame XY hop (same window as scale hops).
    if used_incremental_hop and frame_id is not None:
        try:
            from edge_normal_async import record_lk_xy_delta

            hop_xy = _lk_hop_xy_delta(matcher)
            if hop_xy is not None:
                record_lk_xy_delta(
                    matcher, frame_id=int(frame_id), dx=hop_xy[0], dy=hop_xy[1]
                )
        except Exception:
            pass

    return _finish_lk_sim2_hit(
        matcher,
        hit,
        use=use,
        ref_gray=ref_gray,
        cur_gray=cur_gray,
        ref_id=ref_id,
        frame_id=frame_id,
        capture_t=capture_t,
        rem=rem,
    )


def _finish_lk_sim2_hit(
    matcher,
    hit: Dict[str, Any],
    *,
    use,
    ref_gray,
    cur_gray,
    ref_id,
    frame_id,
    capture_t,
    rem,
):
    """Edge-normal + projection post-process shared by live LK and XY hop coast."""

    # Edge-normal: never block the LK primary path (WIFI8K_LK_SIM2_EDGE_NORMAL).
    # async (default): consecutive edge ds owns s when it returns; LK fills the gaps.
    edge_mode = "async"
    max_age_ms = 250.0
    try:
        import drone_config as _dc_en

        edge_mode = str(getattr(_dc_en, "LK_SIM2_EDGE_NORMAL", "async") or "async").lower()
        max_age_ms = float(getattr(_dc_en, "LK_SIM2_EDGE_ASYNC_MAX_AGE_MS", 250.0) or 250.0)
    except Exception:
        edge_mode = os.environ.get("WIFI8K_LK_SIM2_EDGE_NORMAL", "async").strip().lower() or "async"
        try:
            max_age_ms = float(os.environ.get("WIFI8K_LK_SIM2_EDGE_ASYNC_MAX_AGE_MS", "250") or 250)
        except ValueError:
            max_age_ms = 250.0
    run_sync_edge = edge_mode == "sync" and bool(EDGE_NORMAL_SCALE_ENABLE)
    if run_sync_edge:
        hit = _maybe_complement_joint_with_edge_normal(matcher, hit, ref_gray, cur_gray)
        if bool(hit.get("scale_valid")):
            method = str(hit.get("method") or "lk_sim2")
            if "edge_normal" not in method:
                hit["method"] = method + "+edge_normal_scale"
    elif edge_mode == "async" and bool(EDGE_NORMAL_SCALE_ENABLE):
        hit = _apply_async_edge_normal_scale(
            matcher,
            hit,
            ref_gray,
            cur_gray,
            frame_id=frame_id,
            ref_id=ref_id,
            capture_t=capture_t,
            max_age_ms=max_age_ms,
        )
    else:
        try:
            diag = dict(hit.get("edge_normal_diag") or _empty_edge_normal_diag())
            if edge_mode in ("off", ""):
                diag["edge_normal_rejection_reason"] = diag.get(
                    "edge_normal_rejection_reason"
                ) or f"skipped_lk_sim2_edge_{edge_mode or 'off'}"
            matcher._last_edge_normal_diag = diag
            hit["edge_normal_diag"] = diag
        except Exception:
            pass

    # Projection flow: independent horizontal consistency check (never overwrites
    # valid LK). Weakens conf_x when high-confidence disagreement is large.
    try:
        from projection_flow import ProjectionFlowTracker

        ptracker = getattr(matcher, "_proj_flow_tracker", None)
        if ptracker is None:
            ptracker = ProjectionFlowTracker()
            matcher._proj_flow_tracker = ptracker
        fid = int(frame_id) if frame_id is not None else -1
        # Keep projection on consecutive camera frames (not aging reference).
        if ptracker.prev_gray is None or (
            getattr(matcher, "_proj_flow_ref_id", None) != ref_id
        ):
            ptracker.reset(cur_gray, fid)
            matcher._proj_flow_ref_id = ref_id
            proj = None
        else:
            proj = ptracker.process(cur_gray, fid)
        if proj is not None and proj.dx_valid and bool(hit.get("dx_valid", True)):
            # Compare incremental LK center motion vs projection dx (same frame hop).
            inc_dx = float(
                (hit.get("lk_sim2_diag") or {}).get("inc_dx")
                if isinstance(hit.get("lk_sim2_diag"), dict)
                else float("nan")
            )
            if not np.isfinite(inc_dx) and use is not None:
                # Fall back to last tracker incremental if annotated on result.
                inc_dx = float(getattr(use, "inc_dx", float("nan")))
            if np.isfinite(inc_dx):
                disagree = abs(float(proj.dx) - float(inc_dx))
                hit["proj_dx"] = float(proj.dx)
                hit["proj_conf"] = float(proj.conf)
                hit["proj_ms"] = float(proj.processing_ms)
                hit["proj_disagree_px"] = float(disagree)
                if disagree > 12.0 and float(proj.conf) >= 0.55 and float(hit.get("conf_x") or 0) > 0:
                    # Reduce confidence; do not overwrite LK X.
                    hit["conf_x"] = float(hit["conf_x"]) * 0.35
                    hit["proj_ambiguous"] = 1
                    hit["method"] = str(hit.get("method") or "lk_sim2") + "+proj_disagree"
                else:
                    hit["proj_ambiguous"] = 0
            else:
                hit["proj_dx"] = float(proj.dx)
                hit["proj_conf"] = float(proj.conf)
                hit["proj_ms"] = float(proj.processing_ms)
        elif proj is not None:
            hit["proj_dx"] = float(proj.dx) if proj.ok else ""
            hit["proj_conf"] = float(proj.conf) if proj.ok else 0.0
            hit["proj_ms"] = float(proj.processing_ms)
            hit["proj_reject"] = str(proj.rejection_reason or "")
    except Exception:
        pass

    try:
        matcher._last_match_fail_reason = ""
        lk_diag = dict(hit.get("lk_sim2_diag") or {})
        for k in (
            "proj_dx",
            "proj_conf",
            "proj_ms",
            "proj_disagree_px",
            "proj_ambiguous",
            "coordinate_system",
            "theta_inc_deg",
            "theta_ref_deg",
        ):
            if hit.get(k) not in ("", None):
                lk_diag[k if k != "coordinate_system" else "ctrl_xy_mode"] = hit.get(k)
        matcher._last_lk_sim2_diag = lk_diag
        sx = float(hit["x"]) if hit.get("dx_valid", True) else 0.0
        sy = float(hit["y"]) if hit.get("dy_valid", True) else 0.0
        ss = float(hit["s"]) if hit.get("scale_valid") else 1.0
        _store_reliable_shift(matcher, sx, sy, ref_id, ss)
    except Exception:
        pass
    return hit


def _run_joint_match(
    matcher,
    ref_gray,
    cur_gray,
    *,
    ref_id,
    init_dx,
    init_dy,
    init_s,
    rem,
    n_det,
    allow_scale: bool = True,
):
    from joint_gradient_match import (
        empty_joint_diag,
        joint_result_to_hit,
        last_joint_diag,
        match_joint_gradients,
    )
    import joint_gradient_match as _jm

    _jm._LAST_JOINT_DIAG = empty_joint_diag()
    try:
        matcher._last_edge_normal_diag = _empty_edge_normal_diag()
    except Exception:
        pass
    capture_t = getattr(matcher, "_joint_capture_t", None)
    queue_wait_ms = getattr(matcher, "_joint_queue_wait_ms", None)
    jres = match_joint_gradients(
        ref_gray,
        cur_gray,
        ref_id=ref_id,
        pred_dx=init_dx,
        pred_dy=init_dy,
        pred_scale=init_s,
        budget_ms=float(rem),
        n_detected=n_det,
        capture_t=capture_t,
        queue_wait_ms=queue_wait_ms,
    )
    diag = last_joint_diag()
    try:
        matcher._last_joint_diag = dict(diag)
    except Exception:
        pass
    hit = joint_result_to_hit(jres, SimilarityPose)
    if hit is None:
        why = jres.rejection_reason or diag.get("joint_rejection_reason") or "joint_gradient_failed"
        try:
            matcher._last_match_fail_reason = why
            diag["match_fail_reason"] = why
        except Exception:
            pass
        return None
    if allow_scale:
        hit = _maybe_complement_joint_with_edge_normal(matcher, hit, ref_gray, cur_gray)
    else:
        # Translation-only fallback for lk_sim2 mode: never publish joint scale.
        hit = _strip_control_scale(hit, scale_source="none")
        method = str(hit.get("method") or "joint_gradient")
        if "translation_fallback" not in method:
            hit["method"] = method + "+translation_fallback"
        try:
            matcher._last_edge_normal_diag = dict(hit.get("edge_normal_diag") or {})
        except Exception:
            pass
    try:
        matcher._last_match_fail_reason = ""
        diag["match_fail_reason"] = ""
        # Only seed next search with axes that were clearly observed.
        sx = float(hit["x"]) if hit.get("dx_valid", True) else float(init_dx)
        sy = float(hit["y"]) if hit.get("dy_valid", True) else float(init_dy)
        ss = float(hit["s"]) if hit.get("scale_valid") else float(init_s)
        _store_reliable_shift(matcher, sx, sy, ref_id, ss)
    except Exception:
        pass
    return hit


def _run_independent_gradient(
    matcher,
    ref_gray,
    cur_gray,
    *,
    ref_id,
    init_dx,
    init_dy,
    init_s,
    rem,
    n_det,
):
    from gradient_match import (
        empty_grad_diag,
        grad_result_to_hit,
        last_grad_diag,
        match_gradients,
    )
    import gradient_match as _gm

    _gm._LAST_GRAD_DIAG = empty_grad_diag()
    gres = match_gradients(
        ref_gray,
        cur_gray,
        ref_id=ref_id,
        pred_dx=init_dx,
        pred_dy=init_dy,
        pred_scale=init_s,
        budget_ms=float(rem),
        n_detected=n_det,
    )
    diag = last_grad_diag()
    try:
        matcher._last_grad_diag = dict(diag)
    except Exception:
        pass
    hit = grad_result_to_hit(gres, SimilarityPose)
    if hit is None:
        why = gres.rejection_reason or diag.get("gradient_rejection_reason") or "gradient_failed"
        try:
            matcher._last_match_fail_reason = why
            diag["match_fail_reason"] = why
        except Exception:
            pass
        return None
    try:
        matcher._last_match_fail_reason = ""
        diag["match_fail_reason"] = ""
        _store_reliable_shift(
            matcher,
            hit["x"],
            hit["y"],
            ref_id,
            float(hit["s"]) if hit.get("scale_valid") else init_s,
        )
    except Exception:
        pass
    return hit


def _run_ecc_match(matcher, ref_gray, cur_gray, *, ref_id, init_dx, init_dy, n_det):
    hit = _ecc_hit(
        ref_gray,
        cur_gray,
        n_detected=n_det,
        init_dx=init_dx,
        init_dy=init_dy,
    )
    diag = last_ecc_diag()
    try:
        matcher._last_ecc_diag = dict(diag)
        if hit is None:
            why = diag.get("ecc_reject_reason") or "ecc_rejected"
            matcher._last_match_fail_reason = why
            diag["match_fail_reason"] = why
        else:
            matcher._last_match_fail_reason = ""
            diag["match_fail_reason"] = ""
            _store_reliable_shift(matcher, hit["x"], hit["y"], ref_id, 1.0)
    except Exception:
        pass
    return hit


def match_pair(
    matcher,
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    allow_wide: bool = True,
    mask=None,
    *,
    ref_id: Optional[int] = None,
    budget_ms: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Joint-gradient primary by default (no fallback).

    Exclusive ``MATCH_ALGO`` (joint|gradient|ecc|lk) disables chaining.
    ``VISUAL_ESTIMATOR=lk_sim2`` overrides to LK+Sim(2) primary with joint
    translation-only fallback (joint/gradient scale never published).
    Otherwise ``MATCH_PRIMARY`` then optional one ``MATCH_FALLBACK``.
    """
    global _LAST_ECC_DIAG
    from gradient_match import GRAD_BUDGET_MS, empty_grad_diag
    from joint_gradient_match import JOINT_BUDGET_MS, empty_joint_diag
    import gradient_match as _gm
    import joint_gradient_match as _jm

    prep = getattr(matcher, "_prep", None)
    detect = None
    flow_ref, flow_cur = ref_gray, cur_gray
    if prep is not None:
        flow_ref, flow_cur, detect = prep.views(ref_gray, cur_gray)

    _LAST_ECC_DIAG = _empty_ecc_diag()
    _gm._LAST_GRAD_DIAG = empty_grad_diag()
    _jm._LAST_JOINT_DIAG = empty_joint_diag()
    try:
        matcher._last_ecc_diag = _LAST_ECC_DIAG
        matcher._last_grad_diag = empty_grad_diag()
        matcher._last_joint_diag = empty_joint_diag()
        matcher._last_edge_normal_diag = _empty_edge_normal_diag()
        matcher._last_match_fail_reason = ""
    except Exception:
        pass

    exclusive = str(MATCH_ALGO or "").strip().lower()
    primary = str(MATCH_PRIMARY or "lk").strip().lower()
    fallback = str(MATCH_FALLBACK or "joint").strip().lower()
    vis = str(VISUAL_ESTIMATOR or "lk_sim2").strip().lower()
    init_dx, init_dy, init_s = _init_shift_scale(matcher, ref_id)
    n_det = count_features(detect) if detect is not None else count_features(ref_gray)
    rem = budget_ms
    if rem is None:
        rem = getattr(matcher, "_match_budget_ms", None)
    if rem is None:
        rem = float(JOINT_BUDGET_MS if "joint" in (exclusive, fallback, primary, vis) else GRAD_BUDGET_MS)

    def _dispatch(name: str, *, allow_scale: bool = True) -> Optional[Dict[str, Any]]:
        n = str(name or "").strip().lower()
        if n in ("lk_sim2", "lk-sim2", "sim2"):
            return _run_lk_sim2_match(
                matcher,
                ref_gray,
                cur_gray,
                ref_id=ref_id,
                rem=rem,
                n_det=n_det,
            )
        if n.startswith("joint"):
            return _run_joint_match(
                matcher,
                ref_gray,
                cur_gray,
                ref_id=ref_id,
                init_dx=init_dx,
                init_dy=init_dy,
                init_s=init_s,
                rem=rem,
                n_det=n_det,
                allow_scale=allow_scale,
            )
        if n.startswith("grad"):
            hit = _run_independent_gradient(
                matcher,
                ref_gray,
                cur_gray,
                ref_id=ref_id,
                init_dx=init_dx,
                init_dy=init_dy,
                init_s=init_s,
                rem=rem,
                n_det=n_det,
            )
            if hit is not None and not allow_scale:
                hit = _strip_control_scale(hit, scale_source="none")
            return hit
        if n.startswith("ecc"):
            return _run_ecc_match(
                matcher,
                ref_gray,
                cur_gray,
                ref_id=ref_id,
                init_dx=init_dx,
                init_dy=init_dy,
                n_det=n_det,
            )
        if n in ("lk", "lucas", "lucas_kanade"):
            hit = _lk_hit_dict(
                matcher, flow_ref, flow_cur, allow_wide=allow_wide, mask=mask, detect=detect
            )
            if hit is None:
                try:
                    matcher._last_match_fail_reason = "lk_failed"
                except Exception:
                    pass
                return None
            if not allow_scale:
                hit = _strip_control_scale(hit, scale_source="none")
            try:
                matcher._last_match_fail_reason = ""
                _store_reliable_shift(
                    matcher, hit["x"], hit["y"], ref_id, float(hit.get("s") or 1.0)
                )
            except Exception:
                pass
            return hit
        return None

    # WIFI8K_VISUAL_ESTIMATOR=lk_sim2: primary LK+Sim2, joint translation fallback.
    # Takes precedence over default MATCH_ALGO=joint exclusive mode.
    if vis == "lk_sim2":
        hit = _dispatch("lk_sim2")
        if hit is not None:
            return hit
        # Translation-only joint fallback. Bridge into LK ctrl XY; never reset
        # accumulated scale/rotation to identity; do not advance LK Sim2 on fail.
        jhit = _dispatch("joint", allow_scale=False)
        if jhit is None:
            fid = getattr(matcher, "_lk_sim2_frame_id", None)
            cap = getattr(matcher, "_lk_sim2_capture_t", None)
            coasted = _coast_xy_from_last_hop(
                matcher,
                cur_gray=cur_gray,
                frame_id=fid,
                capture_t=cap,
                n_det=n_det,
            )
            if coasted is not None:
                return coasted
            return None
        # Reject weak / boundary-limited translation (e.g. frame 226 style).
        try:
            from joint_gradient_match import JOINT_SEARCH_RADIUS

            rad = float(JOINT_SEARCH_RADIUS)
        except Exception:
            rad = 24.0
        jx = float(jhit.get("x") or 0.0)
        jy = float(jhit.get("y") or 0.0)
        score = float(jhit.get("conf_track") or 0.0)
        near_bound = abs(jx) >= rad - 1.0 or abs(jy) >= rad - 1.0
        tracker = getattr(matcher, "_lk_sim2_tracker", None)
        last = getattr(tracker, "last_accumulated", None) if tracker else None
        prev_cx = float(getattr(tracker, "ctrl_x", 0.0) or 0.0) if tracker else 0.0
        prev_cy = float(getattr(tracker, "ctrl_y", 0.0) or 0.0) if tracker else 0.0
        # Search-limited or weak absolute from ref cannot recover large motion.
        reject_fallback = bool(near_bound) or (
            score < 0.35 and (abs(jx - prev_cx) > 20.0 or abs(jy - prev_cy) > 20.0)
        )
        # Projection consistency: do not adopt a joint absolute that reverses
        # high-confidence consecutive-frame projection motion.
        try:
            ptracker = getattr(matcher, "_proj_flow_tracker", None)
            plast = getattr(ptracker, "last", None) if ptracker is not None else None
            if (
                plast is not None
                and bool(getattr(plast, "dx_valid", False))
                and float(getattr(plast, "conf", 0.0) or 0.0) >= 0.55
            ):
                joint_step = float(jx) - prev_cx
                if abs(float(plast.dx)) >= 3.0 and joint_step * float(plast.dx) < 0:
                    reject_fallback = True
        except Exception:
            pass
        if reject_fallback:
            try:
                matcher._last_match_fail_reason = (
                    f"joint_fallback_ambiguous_|dx|={abs(jx):.1f}/r={rad:.0f}/score={score:.2f}"
                )
            except Exception:
                pass
            # Prefer last consecutive Δx/Δy coast over a static hold.
            fid = getattr(matcher, "_lk_sim2_frame_id", None)
            cap = getattr(matcher, "_lk_sim2_capture_t", None)
            coasted = _coast_xy_from_last_hop(
                matcher,
                cur_gray=cur_gray,
                frame_id=fid,
                capture_t=cap,
                n_det=n_det,
            )
            if coasted is not None:
                return coasted
            # Keep last LK measurement if any (stale but not a false jump).
            if last is not None and last.ok:
                kept = _lk_sim2_result_to_hit(last, n_det=n_det)
                if kept is not None:
                    kept["method"] = "lk_sim2+hold_reject_fallback"
                    kept["estimator_switch"] = 1
                    kept["discontinuity"] = 0
                    # LK scale is often invalid here — restore last edge/control scale
                    # so LOCAL seed*s_rel does not snap back to the acquire seed.
                    held = getattr(matcher, "_last_control_scale", None)
                    try:
                        held_f = float(held) if held is not None else None
                    except (TypeError, ValueError):
                        held_f = None
                    if held_f is not None and np.isfinite(held_f) and held_f > 1e-6:
                        _set_hit_pose_scale(kept, held_f)
                    kept["scale_valid"] = False
                    kept["scale_available"] = False
                    kept["conf_s"] = 0.0
                    fid = getattr(matcher, "_lk_sim2_frame_id", None)
                    cap = getattr(matcher, "_lk_sim2_capture_t", None)
                    prev_before = (
                        tracker.prev_gray.copy()
                        if tracker is not None and getattr(tracker, "prev_gray", None) is not None
                        else None
                    )
                    # Projection recovery on this consecutive hop before advancing.
                    try:
                        from projection_flow import estimate_projection_flow

                        if tracker is not None and prev_before is not None:
                            pr = estimate_projection_flow(prev_before, cur_gray)
                            if pr.dx_valid and float(pr.conf) >= 0.55:
                                h, w = cur_gray.shape[:2]
                                cx0, cy0 = 0.5 * (w - 1), 0.5 * (h - 1)
                                nx = float(tracker.ctrl_x) + float(pr.dx)
                                ny = float(tracker.ctrl_y)
                                tracker.bridge_absolute_xy(nx, ny, cx=cx0, cy=cy0, replace_ctrl=True)
                                kept["x"] = float(tracker.ctrl_x)
                                s_pose = float(kept.get("s") or held_f or last.scale_raw or 1.0)
                                kept["pose"] = SimilarityPose(
                                    float(tracker.ctrl_x),
                                    float(tracker.ctrl_y),
                                    s_pose,
                                    0.0,
                                )
                                kept["method"] = "lk_sim2+proj_recovery"
                                kept["proj_dx"] = float(pr.dx)
                                kept["conf_x"] = max(float(kept.get("conf_x") or 0.0), 0.45)
                                kept["dx_valid"] = True
                    except Exception:
                        pass
                    # Advance prev so the next LK hop is consecutive-frame.
                    if tracker is not None and fid is not None:
                        tracker.prev_gray = cur_gray.copy()
                        tracker.prev_frame_id = int(fid)
                        if cap is not None:
                            tracker.prev_capture_t = float(cap)
                    return kept
            return None
        # Preserve last valid scale/rotation; only adopt translation in ctrl frame.
        if tracker is not None and last is not None and last.ok:
            # Bridge: set ctrl XY to joint's ref-relative translation (same ref).
            # Joint x/y are already ref→cur center-ish translation with θ≈0.
            prev_cx, prev_cy = float(tracker.ctrl_x), float(tracker.ctrl_y)
            bx = float(jx) if bool(jhit.get("dx_valid", True)) else prev_cx
            by = float(jy) if bool(jhit.get("dy_valid", True)) else prev_cy
            h, w = cur_gray.shape[:2]
            cx0, cy0 = 0.5 * (w - 1), 0.5 * (h - 1)
            tracker.bridge_absolute_xy(bx, by, cx=cx0, cy=cy0, replace_ctrl=True)
            # Sync prev image so LK does not resume across a multi-frame gap.
            fid = getattr(matcher, "_lk_sim2_frame_id", None)
            cap = getattr(matcher, "_lk_sim2_capture_t", None)
            if fid is not None:
                tracker.prev_gray = cur_gray.copy()
                tracker.prev_frame_id = int(fid)
                if cap is not None:
                    tracker.prev_capture_t = float(cap)
            jhit["x"] = float(tracker.ctrl_x) if jhit.get("dx_valid", True) else float(prev_cx)
            jhit["y"] = float(tracker.ctrl_y) if jhit.get("dy_valid", True) else float(prev_cy)
            held = getattr(matcher, "_last_control_scale", None)
            try:
                held_f = float(held) if held is not None else None
            except (TypeError, ValueError):
                held_f = None
            s_keep = (
                held_f
                if held_f is not None and np.isfinite(held_f) and held_f > 1e-6
                else float(last.scale_raw or 1.0)
            )
            jhit["pose"] = SimilarityPose(
                float(jhit["x"]), float(jhit["y"]), float(s_keep), 0.0
            )
            # Scale not freshly estimated from joint — hold last control scale.
            _set_hit_pose_scale(jhit, s_keep)
            jhit["scale_valid"] = False
            jhit["scale_available"] = False
            jhit["conf_s"] = 0.0
            jhit["source"] = "joint_fallback_bridged"
            jhit["coordinate_system"] = "inc_sum_bridged"
            jhit["estimator_switch"] = 1
            jhit["discontinuity"] = int(
                abs(float(jhit["x"]) - prev_cx) > 30.0
                or abs(float(jhit["y"]) - prev_cy) > 30.0
            )
            jhit["held_scale_raw"] = float(last.scale_raw or 1.0)
            jhit["held_theta_ref_deg"] = float(getattr(last, "theta_ref_deg", last.theta_deg) or 0.0)
            method = str(jhit.get("method") or "joint_gradient")
            if "bridged" not in method:
                jhit["method"] = method + "+bridged"
        else:
            jhit["source"] = "joint_fallback"
            jhit["estimator_switch"] = 1
            jhit["discontinuity"] = 1
        return jhit

    # Exclusive single-algo mode.
    if exclusive:
        hit = _dispatch(exclusive)
        if hit is None and not getattr(matcher, "_last_match_fail_reason", ""):
            try:
                matcher._last_match_fail_reason = f"unknown_match_algo={exclusive}"
            except Exception:
                pass
        return hit

    # Default chain: primary then one fallback (not both gradient variants).
    hit = _dispatch(primary)
    if hit is not None:
        return hit
    if fallback in ("", "none", "off") or fallback == primary:
        return None
    return _dispatch(fallback)


def _pct_summary(xs: List[float]) -> Dict[str, Optional[float]]:
    if not xs:
        return {"median": None, "p95": None, "max": None, "count": 0}
    ys = sorted(float(v) for v in xs)
    def _p(p: float) -> float:
        i = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
        return ys[i]
    return {
        "median": _p(50),
        "p95": _p(95),
        "max": ys[-1],
        "count": len(ys),
    }


class ReferenceTracker:
    def __init__(
        self,
        matcher_path: str,
        history: int = 12,
        min_ok: int = 8,
        soft_rekey_below: Optional[int] = None,
        degraded_conf: float = 0.45,
        lost_after_fails: int = 3,
        min_origin_features: int = MIN_ORIGIN_FEATURES,
        match_budget_ms: float = MATCH_BUDGET_MS,
        offline_ignore_match_budget: bool = False,
        replay_frames_are_fresh: bool = False,
        preprocess=None,
        photo=None,
        recovery=None,
    ):
        self.matcher = _load_matcher(matcher_path)
        from image_preprocess import resolve_preprocess
        from photometric import resolve_photo
        from recovery_match import resolve_recovery

        self.preprocess = resolve_preprocess(preprocess)
        self.matcher._prep = self.preprocess
        # None keeps the baseline match path. Config defaults are "none".
        self.photo = resolve_photo(photo)
        self.matcher._photo = self.photo
        self.recovery = resolve_recovery(recovery)
        self.recovery_last = None
        self._photo_motion = None
        # Optional consecutive-frame LK+Sim(2) tracker (WIFI8K_VISUAL_ESTIMATOR=lk_sim2).
        self.lk_sim2 = None
        self.visual_estimator = str(VISUAL_ESTIMATOR or "lk_sim2").strip().lower()
        if self.visual_estimator == "lk_sim2":
            from lk_sim2_estimator import LkSim2Tracker

            self.lk_sim2 = LkSim2Tracker()
        try:
            self.matcher._lk_sim2_tracker = self.lk_sim2
        except Exception:
            pass
        self.history: Deque[FrameRecord] = deque(maxlen=history)
        self.min_ok = min_ok
        self.soft_rekey_below = (
            int(soft_rekey_below)
            if soft_rekey_below is not None
            else int(SOFT_REKEY_BELOW)
        )
        self.degraded_conf = degraded_conf
        self.lost_after_fails = lost_after_fails
        self.min_origin_features = min_origin_features
        self.match_budget_ms = match_budget_ms
        # Offline/deterministic replay only: skip wall-clock match deadlines (production unchanged).
        self.offline_ignore_match_budget = bool(offline_ignore_match_budget)
        # Recorded frames are presented as just-arrived. The processing budget
        # still applies. Live flights leave this false.
        self.replay_frames_are_fresh = bool(replay_frames_are_fresh)
        self._lock = threading.RLock()
        self.camera_buffer = CameraFrameBuffer()
        self.force_immediate_local = False
        self.immediate_local_reason = ""
        # Runtime clears this during arming/post-arm so absolute is not abandoned pre-takeoff.
        self.allow_local_acquisition = True
        self.vision_deadline_exceeded_count = 0
        self.stale_result_discarded_count = 0
        self.diag_deadline_local_acquisitions = 0
        self.diag_vision_process_ms: List[float] = []
        self.diag_vision_age_ms: List[float] = []
        self.diag_max_gap_without_fresh_s = 0.0
        self.diag_last_fresh_mono: Optional[float] = None

        self.origin_gray: Optional[np.ndarray] = None
        self.origin_id: int = -1
        self.origin_t: float = 0.0
        self.origin_ok: bool = False
        self.origin_generation: int = 0  # bumped on every lock attempt; discards stale worker results
        self.current_ref_gray: Optional[np.ndarray] = None
        self.current_ref_id: int = -1
        self.current_ref_t: float = 0.0
        self.current_ref_status: ReferenceStatus = ReferenceStatus.UNVALIDATED
        self.current_ref_sharpness: Optional[float] = None
        self.current_ref_quality_tier: str = ""
        self.reference_accept_or_reject_reason: str = ""
        self.pose_to_origin = SimilarityPose()
        # Absolute control scale of the active primary vs origin. Soft-rekey carry-
        # seeds this so Measurement.s = absolute_scale_seed × edge_rel (not edge alone).
        # Kept separate from pose_to_origin.scale so geometric x/y compose is unchanged.
        self.absolute_scale_seed: float = 1.0
        self.linked_to_origin = False
        # Whether the *current reference image* sits on an absolute chain to origin.
        # Survives temporary LOST so rematching that ref can restore ABSOLUTE pose.
        self.current_ref_linked = False
        # Last preferred-tier (sharp) absolute reference kept for continuity / upgrade.
        self.last_preferred_ref_gray: Optional[np.ndarray] = None
        self.last_preferred_ref_id: int = -1
        self.last_preferred_ref_t: float = 0.0
        self.last_preferred_pose_to_origin = SimilarityPose()
        self.last_preferred_ref_sharpness: Optional[float] = None
        # Probationary soft-rekey roles (PRIMARY=current_*, CANDIDATE, BACKUP).
        self.backup_ref_gray: Optional[np.ndarray] = None
        self.backup_ref_id: int = -1
        self.backup_ref_t: float = 0.0
        self.backup_pose_to_origin = SimilarityPose()
        self.backup_ref_linked = False
        self.backup_ref_status: ReferenceStatus = ReferenceStatus.UNVALIDATED
        self.soft_candidate: Optional[SoftRekeyCandidate] = None
        self.soft_failed_candidate_ids: Deque[int] = deque(maxlen=32)
        self.soft_failed_candidate_set: Set[int] = set()
        self.candidate_rejection_reason: str = ""
        self.candidate_promotion_reason: str = ""
        self.candidate_validation_inliers: Optional[int] = None
        self.candidate_validation_coverage: Optional[float] = None
        self.candidate_transform_consistency_error: Optional[float] = None
        self.diag_soft_candidates_created = 0
        self.diag_soft_candidates_promoted = 0
        self.diag_soft_candidates_rejected = 0
        self.diag_soft_candidates_expired = 0
        self.diag_backup_recoveries = 0
        self.diag_history_promotions_blocked = 0
        self.diag_max_candidate_streak = 0
        self.diag_primary_changes = 0
        # Per-frame history promotion diagnostics.
        self.history_match_used = False
        self.history_promotion_attempted = False
        self.history_promotion_blocked = False
        self.history_promotion_block_reason = ""
        self.measurement_reference_status = ""

        self.state = TrackingState.WAITING_FOR_REFERENCE
        self.consecutive_failures = 0
        self.soft_rekeys = 0
        self.hard_resets = 0
        self.recovered_matches = 0
        self.last_valid: Optional[Measurement] = None
        self.last_valid_t: float = 0.0
        self.state_reason = "init"
        self.ref_change_reason = ""
        self._frame_i = 0
        self._meas_i = 0
        self._camera_id_hint: Optional[int] = None
        self.chain_depth = 0
        self.chain_uncertainty = 0.0
        self._prev_theta_rad: Optional[float] = None
        self.last_candidate_log: List[Dict[str, Any]] = []

        # Independent local reference (orthogonal to soft-rekey / origin chain).
        self.local_candidates: Deque[LocalCandidate] = deque(maxlen=LOCAL_CANDIDATE_BUFFER)
        self.local_failed_candidate_ids: Deque[int] = deque(maxlen=LOCAL_FAILED_CANDIDATE_MAX)
        self.local_failed_candidate_set: Set[int] = set()
        self.local_recovery_episode_id: int = 0
        self.local_loss_start_capture_t: Optional[float] = None
        self.local_recovery_active: bool = False
        self.local_active = False
        self.local_ref_gray: Optional[np.ndarray] = None
        self.local_ref_id: int = -1
        self.local_ref_t: float = 0.0  # candidate capture time (reference age)
        self.local_ref_score: float = 0.0
        # After first LOCAL acquire: never rematch absolute / old refs (drift handled later).
        self.stay_on_local: bool = False
        # Maps measurements in the current LOCAL ref frame into the linked LOCAL origin.
        self.local_pose_to_anchor: SimilarityPose = SimilarityPose()
        self.local_reset_count: int = 0
        self.local_last_reset_t: float = 0.0  # monotonic fallback
        self.local_last_reset_capture_t: Optional[float] = None  # replay-friendly cooldown clock
        self.local_validation_streak: int = 0
        self.local_pending: Optional[LocalCandidate] = None
        self.local_pending_last_fid: int = -1
        self.local_rejection_reason: str = ""
        self.local_rejection_value: Optional[float] = None
        self.local_rejection_threshold: Optional[float] = None
        # LOCAL track / reacquisition lifecycle (distinct from acquisition_state strings).
        self.local_tracking_state: str = LocalTrackingState.INACTIVE.value
        self.local_reference_generation: int = 0
        self.local_consecutive_failures: int = 0
        self.local_last_success_fid: int = -1
        self.local_last_success_capture_t: Optional[float] = None
        self.local_last_failure_fid: int = -1
        self.local_loss_reason: str = ""
        self.local_loss_frame_id: int = -1
        self.local_reacquisition_started: bool = False
        self.local_reacquisition_attempt_count: int = 0
        self.local_reacquisition_success_count: int = 0
        self.local_reacquisition_start_capture_t: Optional[float] = None
        self.local_previous_reference_id: int = -1
        self.local_previous_ref_gray: Optional[np.ndarray] = None
        self.local_previous_ref_t: float = 0.0
        self.local_replacement_reference_id: int = -1
        self.local_replacement_linked_to_previous: bool = False
        self.local_replacement_block_reason: str = ""
        self.local_coordinate_reset: bool = False
        self.local_accept_generation: int = 0  # bumps on accept; stale async cannot restore older gen
        # Post-takeoff ref archive: rematch lost refs without zeroing control pose.
        self.allow_ref_archive: bool = False
        self.archived_refs: Deque[ArchivedRef] = deque(maxlen=int(ARCHIVED_REF_MAX))
        self.local_seed_x: float = 0.0
        self.local_seed_y: float = 0.0
        self.local_seed_s: float = 1.0
        self.last_local_pub_x: float = 0.0
        self.last_local_pub_y: float = 0.0
        self.last_local_pub_s: float = 1.0
        self.pending_carry_seed: Optional[Tuple[float, float, float]] = None
        self.carry_seed_active: bool = False
        self.rematch_ref_id: int = -1
        self.rematch_dx: float = float("nan")
        self.rematch_dy: float = float("nan")
        self.rematch_s_edge: float = float("nan")
        self.local_candidate_score: Optional[float] = None  # selected quality score
        self.local_candidate_quality_score: Optional[float] = None
        self.local_candidate_recency_weight: Optional[float] = None
        self.local_candidate_final_score: Optional[float] = None
        self.local_eligible_candidate_count: int = 0
        self.local_expired_candidate_count: int = 0
        self.local_candidate_from_current_episode: bool = False
        self.local_pending_age_ms: Optional[float] = None
        self.local_validation_attempted: bool = False
        self.local_immediate_validation: bool = False
        self.local_acquisition_state: str = "NOT_NEEDED"
        self.local_acquisition_attempted: bool = False
        self.local_acquisition_attempt_count: int = 0
        self.local_skipped_due_to_budget: bool = False
        self.local_candidate_frame_id: int = -1
        self.local_candidate_age_ms: Optional[float] = None
        self.local_candidate_sharpness: Optional[float] = None
        self.local_candidate_feature_count: Optional[int] = None
        self.local_candidate_spatial_coverage: Optional[float] = None
        self.local_validation_inliers: Optional[int] = None
        self.local_validation_inlier_ratio: Optional[float] = None
        self.local_validation_reprojection_error: Optional[float] = None
        self.local_validation_rotation: Optional[float] = None
        self.local_validation_translation: Optional[float] = None
        self.local_validation_scale: Optional[float] = None
        self.frame_processing_budget_ms: Optional[float] = None
        self.absolute_matching_duration_ms: Optional[float] = None
        self.absolute_relocalization_duration_ms: Optional[float] = None
        self.local_candidate_selection_duration_ms: Optional[float] = None
        self.local_validation_duration_ms: Optional[float] = None
        self.budget_remaining_before_local_ms: Optional[float] = None
        self.budget_remaining_after_local_ms: Optional[float] = None
        self.last_absolute_capture_t: Optional[float] = None
        self.last_usable_visual_capture_t: Optional[float] = None
        self.absolute_recovery_attempts: int = 0
        self.absolute_recovery_streak: int = 0
        self.last_abs_recovery_attempt_t: float = 0.0
        # Lock-free diagnostic delivery (control thread must never wait on vision processing).
        self._local_event_q: queue.Queue = queue.Queue(maxsize=64)
        self._diag_image_q: queue.Queue = queue.Queue(maxsize=8)
        self._local_ref_image_q: queue.Queue = queue.Queue(maxsize=2)
        self.diag_images_dropped: int = 0
        self.diag_events_dropped: int = 0
        # Per-frame recovery scheduling diagnostics.
        self.local_budget_allocated_ms: Optional[float] = None
        self.local_budget_used_ms: Optional[float] = None
        self.absolute_budget_allocated_ms: Optional[float] = None
        self.absolute_budget_used_ms: Optional[float] = None
        self.recovery_scheduling_mode: str = "NORMAL"
        self.absolute_skipped_due_to_budget: bool = False
        self.absolute_matching_attempted: bool = False
        self.absolute_matching_failed: bool = False
        self.absolute_matching_skipped: bool = False
        self.wide_matching_skip_reason: str = ""
        self.budget_remaining_at_skip_ms: Optional[float] = None
        self.frame_budget_overrun_ms: Optional[float] = None
        self.local_processed_before_absolute: bool = False
        self.slowest_matching_operation: str = ""
        self.slowest_matching_operation_ms: Optional[float] = None
        # Flight-summary counters (diagnostics only).
        self.diag_abs_loss_count: int = 0
        self.diag_was_absolute: bool = False
        self.diag_local_acquire_attempts: int = 0
        self.diag_local_validation_executed: int = 0
        self.diag_candidates_evaluated: int = 0
        self.diag_candidates_selected: int = 0
        self.diag_max_validation_streak: int = 0
        self.diag_local_acquisitions: int = 0
        self.diag_budget_skips: int = 0
        self.diag_rejection_hist: Dict[str, int] = {}
        self.diag_t_abs_loss: Optional[float] = None
        self.diag_t_first_local_attempt: Optional[float] = None
        self.diag_t_local_acquired: Optional[float] = None

    def has_origin(self) -> bool:
        with self._lock:
            return self.origin_ok and self.origin_gray is not None

    def _detect_view(self, gray: np.ndarray) -> np.ndarray:
        """Image passed to goodFeaturesToTrack. Flow images stay original."""
        prep = self.preprocess
        if prep is None or prep.method == "none":
            return gray
        return prep.enhance(gray)

    def lock_origin(self, frame: np.ndarray, capture_t: float) -> Tuple[bool, int, Measurement]:
        """Acquire origin. Returns (ok, feature_count, measurement). Never fakes TRACKING."""
        with self._lock:
            # Always bump generation so in-flight worker publishes are discarded.
            self.origin_generation += 1
            g = _gray(frame)
            # Same detection image match_pair will use. The stored reference stays original.
            n = count_features(self._detect_view(g))
            self._meas_i += 1
            if self._camera_id_hint is not None:
                fid = int(self._camera_id_hint)
                self._frame_i = max(self._frame_i, fid)
            else:
                self._frame_i += 1
                fid = self._frame_i
            if n < self.min_origin_features:
                self.origin_gray = None
                self.origin_ok = False
                self.current_ref_gray = None
                self.linked_to_origin = False
                self.current_ref_linked = False
                self.state = TrackingState.WAITING_FOR_REFERENCE
                self.state_reason = f"origin_features_insufficient_{n}"
                m = Measurement(
                    valid=False,
                    n=n,
                    inlier_count=0,
                    n_detected=n,
                    capture_t=capture_t,
                    process_start=capture_t,
                    process_end=time.monotonic(),
                    frame_id=fid,
                    measurement_id=self._meas_i,
                    match_method="origin_lock_failed",
                    reason=self.state_reason,
                    tracking_state=TrackingState.WAITING_FOR_REFERENCE,
                    pose_mode=PoseMode.UNKNOWN,
                    absolute_to_origin=False,
                )
                return False, n, m

            self.origin_gray = g
            self.origin_id = fid
            self.origin_t = capture_t
            self.origin_ok = True
            self.current_ref_gray = g.copy()
            self.current_ref_id = fid
            self.current_ref_t = capture_t
            self.current_ref_status = ReferenceStatus.PROVEN
            self.pose_to_origin = SimilarityPose()
            self.absolute_scale_seed = 1.0
            self.linked_to_origin = True
            self.current_ref_linked = True
            self.backup_ref_gray = None
            self.backup_ref_id = -1
            self.backup_ref_t = 0.0
            self.backup_pose_to_origin = SimilarityPose()
            self.backup_ref_linked = False
            self.backup_ref_status = ReferenceStatus.UNVALIDATED
            try:
                from edge_normal_async import clear_lk_scale_deltas

                clear_lk_scale_deltas(self.matcher)
                self.matcher._last_control_scale = 1.0
                self.matcher._ds_scale_live = False
                self.matcher._edge_ds_applied_to_id = -1
            except Exception:
                pass
            self._clear_soft_candidate("origin_lock", count_reject=False)
            self.chain_depth = 0
            self.chain_uncertainty = 0.0
            self._prev_theta_rad = None
            self.state = TrackingState.TRACKING
            self.state_reason = "origin_lock"
            self.ref_change_reason = "lock_origin"
            self.consecutive_failures = 0
            self.history.clear()
            self._sync_lk_sim2_reference(g, fid, capture_t)
            try:
                from edge_normal_async import get_edge_normal_worker, record_scale_at_frame

                ref_gen = int(getattr(self.lk_sim2, "reference_generation", 0) or 0)
                record_scale_at_frame(self.matcher, frame_id=int(fid), s=1.0)
                worker = get_edge_normal_worker()
                if hasattr(worker, "seed_consecutive_chain"):
                    worker.seed_consecutive_chain(g, int(fid), ref_gen)
                self.matcher._lk_scale_delta_ref_gen = ref_gen
            except Exception:
                pass
            sharp = image_sharpness(g)
            self.current_ref_sharpness = float(sharp)
            self.current_ref_quality_tier = sharpness_tier(sharp)
            self.reference_accept_or_reject_reason = (
                f"accepted_{self.current_ref_quality_tier}_lock_origin"
            )
            if self.current_ref_quality_tier == "preferred":
                self.last_preferred_ref_gray = g.copy()
                self.last_preferred_ref_id = int(fid)
                self.last_preferred_ref_t = float(capture_t)
                self.last_preferred_pose_to_origin = SimilarityPose()
                self.last_preferred_ref_sharpness = float(sharp)
            self.history.append(
                FrameRecord(
                    frame_id=fid,
                    capture_t=capture_t,
                    gray=g.copy(),
                    pose_from_origin=SimilarityPose(),
                    linked_to_origin=True,
                    ref_status=ReferenceStatus.PROVEN,
                    sharpness=sharp,
                    feature_count=n,
                    score=score_reference_candidate(sharpness=sharp, feature_count=n),
                )
            )
            self.diag_primary_changes += 1
            self._clear_local_reference(reason="origin_lock", sticky_rejection=False)
            self.archived_refs.clear()
            self.pending_carry_seed = None
            self.carry_seed_active = False
            self._set_local_seed(0.0, 0.0, 1.0, carry=False)
            self.last_local_pub_x = self.last_local_pub_y = 0.0
            self.last_local_pub_s = 1.0
            self.local_acquisition_state = "NOT_NEEDED"
            self.local_rejection_reason = ""
            self.local_rejection_value = None
            self.local_rejection_threshold = None
            self.last_absolute_capture_t = capture_t
            self.last_usable_visual_capture_t = capture_t
            self.diag_was_absolute = True
            m = Measurement(
                valid=True,
                x=0.0,
                y=0.0,
                s=1.0,
                n=n,
                inlier_count=n,
                n_detected=n,
                capture_t=capture_t,
                process_start=capture_t,
                process_end=time.monotonic(),
                frame_id=fid,
                measurement_id=self._meas_i,
                reference_id=fid,
                primary_reference_id=fid,
                reference_change_reason="lock_origin",
                match_method="origin_lock",
                conf_x=1.0,
                conf_y=1.0,
                conf_s=0.5,
                conf_track=1.0,
                absolute_to_origin=True,
                pose_mode=PoseMode.ABSOLUTE,
                reason="origin_lock",
                tracking_state=TrackingState.TRACKING,
                reference_sharpness=float(sharp),
                reference_quality_tier=str(self.current_ref_quality_tier),
                reference_acceptance_or_rejection_reason=str(
                    self.reference_accept_or_reject_reason
                ),
            )
            self.last_valid = m
            self.last_valid_t = capture_t
            return True, n, m

    def _set_state(self, st: TrackingState, reason: str) -> None:
        if st != self.state:
            self.state_reason = reason
        self.state = st

    def _budget_remaining(self, deadline: float) -> bool:
        if self.offline_ignore_match_budget:
            return True
        return time.monotonic() < deadline

    def _wide_match_allowed(self) -> bool:
        """Wide matching allowed only for offline replay (or if LIVE_ALLOW_WIDE_MATCH)."""
        if self.offline_ignore_match_budget:
            return True
        return bool(LIVE_ALLOW_WIDE_MATCH)

    def _capture_age_ms(self, capture_t: float, now: Optional[float] = None) -> float:
        if self.replay_frames_are_fresh:
            return 0.0
        t = time.monotonic() if now is None else float(now)
        return 1000.0 * max(0.0, t - float(capture_t))

    def _freshness_deadline_exceeded(self, capture_t: float, now: Optional[float] = None) -> bool:
        if self.offline_ignore_match_budget:
            return False
        return self._capture_age_ms(capture_t, now) > float(VISION_HARD_DEADLINE_MS)

    def _trigger_immediate_local(self, reason: str, loss_capture_t: float) -> None:
        if not self.allow_local_acquisition:
            self.immediate_local_reason = f"suppressed_pre_takeoff:{reason}"
            return
        self.force_immediate_local = True
        self.immediate_local_reason = reason
        if not self.local_recovery_active:
            self._start_recovery_episode(loss_capture_t)
        self._queue_local_event(
            {
                "event": "immediate_local_recovery",
                "t_mono": time.monotonic(),
                "reason": reason,
                "episode_id": self.local_recovery_episode_id,
            }
        )

    def ingest_camera_frame(
        self,
        frame: np.ndarray,
        capture_t: float,
        *,
        camera_frame_id: Optional[int] = None,
    ) -> CameraFrame:
        """Push a camera frame into the independent buffer (gray copy only; no matching).

        Quality metrics are filled later on the vision worker when processing/seeding
        so the control/submit path stays non-blocking.
        """
        g = _gray(frame)
        return self.camera_buffer.push(g, capture_t, frame_id=camera_frame_id)

    def process_frame(
        self,
        frame: np.ndarray,
        capture_t: float,
        *,
        camera_frame_id: Optional[int] = None,
    ) -> TrackerSnapshot:
        """Process one frame. Holds _lock only for exclusive mutation vs lock_origin.

        Diagnostic drains use independent queues and never wait on this lock.
        """
        with self._lock:
            self._camera_id_hint = camera_frame_id
            try:
                return self._process_frame_locked(frame, capture_t)
            finally:
                self._camera_id_hint = None

    def _clear_soft_candidate(self, reason: str, *, count_reject: bool = False) -> None:
        if self.soft_candidate is not None and count_reject:
            self.diag_soft_candidates_rejected += 1
            fid = int(self.soft_candidate.frame_id)
            if fid not in self.soft_failed_candidate_set:
                self.soft_failed_candidate_ids.append(fid)
                self.soft_failed_candidate_set.add(fid)
                self.soft_failed_candidate_set = set(self.soft_failed_candidate_ids)
            self._mark_history_status(fid, ReferenceStatus.REJECTED)
            self.candidate_rejection_reason = reason
        elif count_reject:
            self.candidate_rejection_reason = reason
        else:
            # Administrative clear (origin lock) — not a validation failure.
            # Do not use this to wipe probation after a mere history measurement.
            self.candidate_rejection_reason = ""
            if self.soft_candidate is not None:
                self._mark_history_status(
                    self.soft_candidate.frame_id, ReferenceStatus.UNVALIDATED
                )
        self.soft_candidate = None
        self.candidate_validation_inliers = None
        self.candidate_validation_coverage = None
        self.candidate_transform_consistency_error = None

    def _mark_history_status(self, frame_id: int, status: ReferenceStatus) -> None:
        for rec in self.history:
            if rec.frame_id == int(frame_id):
                rec.ref_status = status

    def _stash_primary_as_backup(self) -> None:
        """Only a previously PROVEN primary may become backup."""
        if self.current_ref_gray is None or self.current_ref_id < 0:
            return
        if self.current_ref_status != ReferenceStatus.PROVEN:
            return
        self.backup_ref_gray = self.current_ref_gray.copy()
        self.backup_ref_id = int(self.current_ref_id)
        self.backup_ref_t = float(self.current_ref_t)
        self.backup_pose_to_origin = self.pose_to_origin
        self.backup_ref_linked = bool(self.current_ref_linked)
        self.backup_ref_status = ReferenceStatus.PROVEN

    def _set_primary_proven(
        self,
        *,
        gray: np.ndarray,
        frame_id: int,
        capture_t: float,
        pose_to_origin: SimilarityPose,
        reason: str,
        stash_backup: bool = True,
        bump_soft_rekey: bool = False,
        chain_step: float = 0.0,
        validation_count: int = 0,
        sharpness: Optional[float] = None,
    ) -> None:
        """Central guarded promotion: only PROVEN primaries are installed here."""
        if int(frame_id) in self.soft_failed_candidate_set:
            # Hard guard: rejected frames can never become primary.
            self.history_promotion_attempted = True
            self.history_promotion_blocked = True
            self.history_promotion_block_reason = "rejected_frame_blocked"
            self.reference_accept_or_reject_reason = "rejected_frame_blocked"
            self.diag_history_promotions_blocked += 1
            return
        sharp = (
            float(sharpness)
            if sharpness is not None and np.isfinite(sharpness)
            else float(image_sharpness(gray))
        )
        tier = sharpness_tier(sharp)
        prev_tier = str(self.current_ref_quality_tier or "")
        # Never demote a working preferred primary to a blurrier secondary.
        if (
            prev_tier == "preferred"
            and tier == "secondary"
            and self.state == TrackingState.TRACKING
            and self.linked_to_origin
            and int(self.consecutive_failures) <= 0
        ):
            self.reference_accept_or_reject_reason = "refuse_downgrade_preferred_to_secondary"
            self.candidate_rejection_reason = "refuse_downgrade_preferred_to_secondary"
            return
        prev_id = int(self.current_ref_id)
        if stash_backup:
            self._stash_primary_as_backup()
        # Preserve last reliable sharp (preferred) reference for later upgrade / history.
        if prev_tier == "preferred" and self.current_ref_gray is not None and prev_id >= 0:
            self.last_preferred_ref_gray = self.current_ref_gray.copy()
            self.last_preferred_ref_id = prev_id
            self.last_preferred_ref_t = float(self.current_ref_t)
            self.last_preferred_pose_to_origin = self.pose_to_origin
            self.last_preferred_ref_sharpness = self.current_ref_sharpness
        self.current_ref_gray = gray.copy()
        self.current_ref_id = int(frame_id)
        self.current_ref_t = float(capture_t)
        self.current_ref_status = ReferenceStatus.PROVEN
        self.current_ref_sharpness = sharp
        self.current_ref_quality_tier = tier
        self.pose_to_origin = pose_to_origin
        self.current_ref_linked = True
        self.linked_to_origin = True
        self.ref_change_reason = reason
        self.reference_accept_or_reject_reason = f"accepted_{tier}_{reason}"
        self._mark_history_status(frame_id, ReferenceStatus.PROVEN)
        self._sync_lk_sim2_reference(gray, frame_id, capture_t)
        if tier == "preferred":
            self.last_preferred_ref_gray = gray.copy()
            self.last_preferred_ref_id = int(frame_id)
            self.last_preferred_ref_t = float(capture_t)
            self.last_preferred_pose_to_origin = pose_to_origin
            self.last_preferred_ref_sharpness = sharp
        if prev_id != int(frame_id):
            self.diag_primary_changes += 1
            self._queue_local_event(
                {
                    "event": "primary_reference_changed",
                    "t_mono": time.monotonic(),
                    "from_id": prev_id,
                    "to_id": int(frame_id),
                    "status": ReferenceStatus.PROVEN.value,
                    "reason": reason,
                    "validation_count": int(validation_count),
                    "sharpness": sharp,
                    "tier": tier,
                }
            )
        if bump_soft_rekey:
            self.soft_rekeys += 1
            if chain_step > 0.0:
                self.chain_depth += 1
                self.chain_uncertainty = min(
                    MAX_CHAIN_UNCERTAINTY, self.chain_uncertainty + chain_step
                )

    def _tracking_struggle(self, hit: Optional[Dict[str, Any]] = None) -> bool:
        """True when the preferred absolute reference is lost or not tracking well."""
        if self.state in (TrackingState.LOST, TrackingState.RELOCALIZING, TrackingState.DEGRADED):
            return True
        if int(self.consecutive_failures) > 0:
            return True
        if not self.linked_to_origin:
            return True
        if hit is not None:
            if hit_needs_scale_rekey(hit):
                return True
            floor = self._method_min_inliers(hit, int(self.soft_rekey_below))
            # Soft-rekey floor is at least the method accept floor, never stricter for gradient.
            thin = max(int(self.soft_rekey_below), int(floor))
            meth = str(hit.get("method") or "")
            if meth.startswith("gradient") or meth.startswith("joint_gradient"):
                thin = int(floor)
            if int(hit.get("n", 0)) < thin:
                return True
        return False

    def _candidate_quality_ok(
        self,
        *,
        sharpness: float,
        feature_count: int,
        hit: Dict[str, Any],
        allow_secondary: bool = False,
    ) -> Tuple[bool, str]:
        tier = sharpness_tier(sharpness)
        if tier == "reject":
            return False, "candidate_too_blurry"
        if tier == "secondary" and not allow_secondary:
            return False, "candidate_blur_preferred_required"
        if feature_count < int(SOFT_REKEY_MIN_FEATURES):
            return False, "candidate_sparse_features"
        if int(hit.get("n", 0)) < self.min_ok:
            return False, "candidate_few_inliers"
        if float(hit.get("coverage", 0.0)) < MIN_ABS_COVERAGE:
            return False, "candidate_low_coverage"
        if float(hit.get("reproj", 99.0)) > MAX_ABS_REPROJ_PX:
            return False, "candidate_high_reproj"
        if float(hit.get("conf_track", 0.0)) < self.degraded_conf:
            return False, "candidate_low_confidence"
        return True, f"ok_{tier}"

    def _nominate_soft_candidate(
        self,
        *,
        fid: int,
        capture_t: float,
        gray: np.ndarray,
        composed: SimilarityPose,
        hit: Dict[str, Any],
        reason: str,
    ) -> bool:
        """Soft-rekey nomination disabled — never-primary frames must not become primary.

        Ref changes go through archived-ref rematch or current-frame mint only.
        """
        del fid, capture_t, gray, composed, hit, reason
        return False

    def _nominate_soft_candidate_legacy(
        self,
        *,
        fid: int,
        capture_t: float,
        gray: np.ndarray,
        composed: SimilarityPose,
        hit: Dict[str, Any],
        reason: str,
    ) -> bool:
        if fid in self.soft_failed_candidate_set:
            self.candidate_rejection_reason = "previously_failed_candidate"
            self.reference_accept_or_reject_reason = "previously_failed_candidate"
            return False
        if self.soft_candidate is not None and self.soft_candidate.frame_id == fid:
            return False
        sharp = image_sharpness(gray)
        n_feat = count_features(gray)
        tier = sharpness_tier(sharp)
        # Secondary refs only when preferred is lost / not tracking well, or when
        # upgrading away from an existing secondary primary.
        allow_secondary = bool(
            self._tracking_struggle(hit)
            or self.current_ref_quality_tier == "secondary"
            or reason.startswith("soft_rekey_upgrade")
        )
        # Never nominate a blurrier secondary while a preferred primary still works.
        if (
            tier == "secondary"
            and self.current_ref_quality_tier == "preferred"
            and not self._tracking_struggle(hit)
        ):
            self.candidate_rejection_reason = "refuse_blurry_over_working_preferred"
            self.reference_accept_or_reject_reason = "refuse_blurry_over_working_preferred"
            return False
        ok_q, why = self._candidate_quality_ok(
            sharpness=sharp,
            feature_count=n_feat,
            hit=hit,
            allow_secondary=allow_secondary,
        )
        if not ok_q:
            self.candidate_rejection_reason = why
            self.reference_accept_or_reject_reason = why
            # Only hard-reject permanently-unusable frames (< secondary floor).
            if tier == "reject":
                if fid not in self.soft_failed_candidate_set:
                    self.soft_failed_candidate_ids.append(fid)
                    self.soft_failed_candidate_set.add(fid)
                    self.diag_soft_candidates_rejected += 1
                self._mark_history_status(fid, ReferenceStatus.REJECTED)
            return False
        # Prefer sharper pending candidates; otherwise keep the in-progress one.
        if self.soft_candidate is not None:
            age = 1000.0 * max(0.0, capture_t - self.soft_candidate.capture_t)
            pending_sharp = float(self.soft_candidate.sharpness)
            if sharp > pending_sharp + 1e-6:
                self.diag_soft_candidates_expired += 1
                self._clear_soft_candidate("candidate_replaced_by_sharper", count_reject=False)
            elif age <= float(SOFT_REKEY_MAX_CANDIDATE_AGE_MS):
                self.candidate_rejection_reason = "candidate_already_pending"
                return False
            else:
                self.diag_soft_candidates_expired += 1
                self._clear_soft_candidate("candidate_expired_replaced", count_reject=False)
        self.soft_candidate = SoftRekeyCandidate(
            frame_id=fid,
            capture_t=float(capture_t),
            gray=gray.copy(),
            pose_to_origin=composed,
            sharpness=float(sharp),
            feature_count=int(n_feat),
            inliers=int(hit["n"]),
            coverage=float(hit["coverage"]),
            reproj=float(hit["reproj"]),
            conf_track=float(hit["conf_track"]),
            nomination_reason=reason,
        )
        self._mark_history_status(fid, ReferenceStatus.CANDIDATE)
        self.diag_soft_candidates_created += 1
        self.candidate_rejection_reason = ""
        self.candidate_promotion_reason = ""
        self.ref_change_reason = f"soft_rekey_candidate_{reason}_{fid}"
        self.reference_accept_or_reject_reason = f"nominated_{tier}_{reason}"
        return True

    def _expire_soft_candidate_if_needed(self, capture_t: float) -> None:
        cand = self.soft_candidate
        if cand is None:
            return
        age = 1000.0 * max(0.0, float(capture_t) - float(cand.capture_t))
        if age > float(SOFT_REKEY_MAX_CANDIDATE_AGE_MS):
            self.diag_soft_candidates_expired += 1
            self._clear_soft_candidate("candidate_expired", count_reject=True)

    def _control_scale_for_rekey_seed(self) -> float:
        """Absolute control scale to attach to a newly promoted soft-rekey primary.

        Edge after rekey is relative to the new ref (~1). Published s must be
        seed×edge so we do not drop the pre-rekey scale (e.g. 1.086×1.01).
        """
        if self.last_valid is not None:
            try:
                s = float(self.last_valid.s)
                if np.isfinite(s) and s > 1e-6:
                    return s
            except (TypeError, ValueError, AttributeError):
                pass
        try:
            seed = float(self.absolute_scale_seed)
        except (TypeError, ValueError, AttributeError):
            seed = 1.0
        if not np.isfinite(seed) or seed <= 1e-6:
            seed = 1.0
        held = getattr(self.matcher, "_last_control_scale", None)
        try:
            rel = float(held) if held is not None else 1.0
        except (TypeError, ValueError):
            rel = 1.0
        if not np.isfinite(rel) or rel <= 1e-6:
            rel = 1.0
        return float(seed * rel)

    def _promote_soft_candidate(self, *, step_u: float) -> None:
        """Soft-rekey promotion disabled (644-style never-primary promote is illegal)."""
        del step_u
        if self.soft_candidate is not None:
            self.reference_accept_or_reject_reason = "soft_rekey_disabled"
            self._clear_soft_candidate("soft_rekey_disabled", count_reject=False)

    def _annotate_ecc_fields(self, m: Measurement, *, deadline_exceeded: bool = False) -> None:
        """Copy the latest ECC attempt onto the measurement (zeros when ECC was not run)."""
        diag = None
        try:
            diag = getattr(self.matcher, "_last_ecc_diag", None)
        except Exception:
            diag = None
        if not isinstance(diag, dict):
            diag = last_ecc_diag()
        m.ecc_invoked = int(diag.get("ecc_invoked") or 0)
        m.ecc_initial_warp = str(diag.get("ecc_initial_warp") or "")
        m.ecc_phase_dx = str(diag.get("ecc_phase_dx") or "")
        m.ecc_phase_dy = str(diag.get("ecc_phase_dy") or "")
        m.ecc_phase_response = str(diag.get("ecc_phase_response") or "")
        m.ecc_converged = int(diag.get("ecc_converged") or 0)
        m.ecc_exception = str(diag.get("ecc_exception") or "")
        m.ecc_cc = str(diag.get("ecc_cc") or "")
        m.ecc_dx = str(diag.get("ecc_dx") or "")
        m.ecc_dy = str(diag.get("ecc_dy") or "")
        m.ecc_scale = str(diag.get("ecc_scale") or "")
        m.ecc_cells = str(diag.get("ecc_cells") or "")
        m.ecc_eligible_cells = str(diag.get("ecc_eligible_cells") or "")
        m.ecc_supporting_cells = str(diag.get("ecc_supporting_cells") or "")
        m.ecc_required_cells = str(diag.get("ecc_required_cells") or "")
        m.ecc_support_ratio = str(diag.get("ecc_support_ratio") or "")
        m.ecc_flat_cells = str(diag.get("ecc_flat_cells") or "")
        m.ecc_oob_cells = str(diag.get("ecc_oob_cells") or "")
        m.ecc_disagreeing_cells = str(diag.get("ecc_disagreeing_cells") or "")
        m.ecc_supporting_rows = str(diag.get("ecc_supporting_rows") or "")
        m.ecc_supporting_columns = str(diag.get("ecc_supporting_columns") or "")
        m.ecc_reproj = str(diag.get("ecc_reproj") or "")
        m.ecc_coverage = str(diag.get("ecc_coverage") or "")
        m.ecc_overlap_ratio = str(diag.get("ecc_overlap_ratio") or "")
        m.ecc_post_zncc = str(diag.get("ecc_post_zncc") or "")
        m.ecc_reject_reason = str(diag.get("ecc_reject_reason") or "")
        m.ecc_deadline_exceeded = int(
            bool(deadline_exceeded) or bool(diag.get("ecc_deadline_exceeded") or 0)
        )
        m.ecc_legacy_min_abs_inliers = int(
            diag.get("ecc_legacy_min_abs_inliers") or MIN_ABS_INLIERS
        )
        fail = str(
            diag.get("match_fail_reason")
            or getattr(self.matcher, "_last_match_fail_reason", "")
            or ""
        )
        m.match_fail_reason = fail
        self._annotate_gradient_fields(m)
        self._annotate_joint_fields(m)
        self._annotate_edge_normal_fields(m)
        self._annotate_lk_sim2_fields(m)

    def _remember_edge_diag_from_hit(self, hit: Optional[Dict[str, Any]]) -> None:
        """Keep edge diag on the matcher so control-loop ticks can annotate CSV."""
        if not isinstance(hit, dict):
            return
        diag = hit.get("edge_normal_diag")
        if isinstance(diag, dict):
            try:
                self.matcher._last_edge_normal_diag = dict(diag)
            except Exception:
                pass
        # Also stash LK/projection fields from the hit for CSV annotation.
        try:
            lk = dict(hit.get("lk_sim2_diag") or {})
            if hit.get("coordinate_system"):
                lk["ctrl_xy_mode"] = hit.get("coordinate_system")
            if hit.get("proj_dx") not in ("", None):
                lk["proj_dx"] = hit.get("proj_dx")
            if hit.get("proj_conf") not in ("", None):
                lk["proj_conf"] = hit.get("proj_conf")
            if hit.get("proj_ms") not in ("", None):
                lk["proj_ms"] = hit.get("proj_ms")
            if hit.get("proj_disagree_px") not in ("", None):
                lk["proj_disagree_px"] = hit.get("proj_disagree_px")
            if hit.get("proj_ambiguous") not in ("", None):
                lk["proj_ambiguous"] = hit.get("proj_ambiguous")
            if hit.get("theta_inc_deg") not in ("", None):
                lk["theta_inc_deg"] = hit.get("theta_inc_deg")
            if hit.get("theta_ref_deg") not in ("", None):
                lk["theta_ref_deg"] = hit.get("theta_ref_deg")
            if lk:
                self.matcher._last_lk_sim2_diag = lk
        except Exception:
            pass

    def _annotate_lk_sim2_fields(self, m: Measurement) -> None:
        diag = None
        try:
            diag = getattr(self.matcher, "_last_lk_sim2_diag", None)
        except Exception:
            diag = None
        if not isinstance(diag, dict):
            diag = {}

        def _s(key: str) -> str:
            v = diag.get(key, "")
            if v in ("", None):
                return ""
            try:
                return f"{float(v):.4f}"
            except (TypeError, ValueError):
                return str(v)

        m.ctrl_xy_mode = str(diag.get("ctrl_xy_mode") or "")
        m.proj_dx = _s("proj_dx")
        m.proj_conf = _s("proj_conf")
        m.proj_ms = _s("proj_ms")
        m.proj_disagree_px = _s("proj_disagree_px")
        m.proj_ambiguous = int(diag.get("proj_ambiguous") or 0)
        m.rot_cross_x = _s("rot_cross_x")
        m.legacy_dx = _s("legacy_dx")
        m.inc_dx = _s("inc_dx")
        m.theta_inc_deg = _s("theta_inc_deg")
        m.theta_ref_deg = _s("theta_ref_deg")

    def _annotate_edge_normal_fields(self, m: Measurement) -> None:
        diag = None
        try:
            diag = getattr(self.matcher, "_last_edge_normal_diag", None)
        except Exception:
            diag = None
        if not isinstance(diag, dict):
            diag = {}
        m.edge_normal_invoked = int(diag.get("edge_normal_invoked") or 0)
        m.edge_normal_scale = str(diag.get("edge_normal_scale") or "")
        m.edge_normal_scale_delta = str(diag.get("edge_normal_scale_delta") or "")
        m.edge_normal_scale_sigma = str(diag.get("edge_normal_scale_sigma") or "")
        m.edge_normal_scale_valid = int(diag.get("edge_normal_scale_valid") or 0)
        m.edge_normal_scale_observable = int(diag.get("edge_normal_scale_observable") or 0)
        m.edge_normal_direction = str(diag.get("edge_normal_direction") or "")
        m.edge_normal_direction_valid = int(diag.get("edge_normal_direction_valid") or 0)
        m.edge_normal_snr = str(diag.get("edge_normal_snr") or "")
        m.edge_normal_median_residual = str(diag.get("edge_normal_median_residual") or "")
        m.edge_normal_n_inliers = int(diag.get("edge_normal_n_inliers") or 0)
        m.edge_normal_ms = str(diag.get("edge_normal_ms") or "")
        m.edge_normal_rejection_reason = str(diag.get("edge_normal_rejection_reason") or "")
        m.edge_normal_spatial_ok = int(diag.get("edge_normal_spatial_ok") or 0)
        m.edge_normal_used = int(diag.get("edge_normal_used") or 0)
        m.scale_source = str(diag.get("scale_source") or "")

    def _annotate_joint_fields(self, m: Measurement) -> None:
        diag = None
        try:
            diag = getattr(self.matcher, "_last_joint_diag", None)
        except Exception:
            diag = None
        if not isinstance(diag, dict):
            try:
                from joint_gradient_match import last_joint_diag

                diag = last_joint_diag()
            except Exception:
                diag = {}
        m.joint_candidate_patches = int(diag.get("joint_candidate_patches") or 0)
        m.joint_selected_patches = int(diag.get("joint_selected_patches") or 0)
        m.joint_contributing_patches = int(diag.get("joint_contributing_patches") or 0)
        m.joint_best_score = str(diag.get("joint_best_score") or "")
        m.joint_second_best_score = str(diag.get("joint_second_best_score") or "")
        m.joint_peak_margin = str(diag.get("joint_peak_margin") or "")
        m.joint_peak_to_sidelobe_ratio = str(diag.get("joint_peak_to_sidelobe_ratio") or "")
        m.joint_dx = str(diag.get("joint_dx") or "")
        m.joint_dy = str(diag.get("joint_dy") or "")
        m.joint_scale = str(diag.get("joint_scale") or "")
        m.joint_dx_valid = int(diag.get("joint_dx_valid") or 0)
        m.joint_dy_valid = int(diag.get("joint_dy_valid") or 0)
        m.joint_scale_valid = int(diag.get("joint_scale_valid") or 0)
        m.joint_dx_confidence = str(diag.get("joint_dx_confidence") or "")
        m.joint_dy_confidence = str(diag.get("joint_dy_confidence") or "")
        m.joint_scale_confidence = str(diag.get("joint_scale_confidence") or "")
        m.joint_raw_dx_confidence = str(diag.get("joint_raw_dx_confidence") or "")
        m.joint_raw_dy_confidence = str(diag.get("joint_raw_dy_confidence") or "")
        m.joint_raw_scale_confidence = str(diag.get("joint_raw_scale_confidence") or "")
        m.joint_raw_dx = str(diag.get("joint_raw_dx") or "")
        m.joint_raw_dy = str(diag.get("joint_raw_dy") or "")
        m.joint_raw_scale = str(diag.get("joint_raw_scale") or "")
        m.joint_margin_x = str(diag.get("joint_margin_x") or "")
        m.joint_margin_y = str(diag.get("joint_margin_y") or "")
        m.joint_margin_scale = str(diag.get("joint_margin_scale") or "")
        m.joint_competitor_x = str(diag.get("joint_competitor_x") or "")
        m.joint_competitor_y = str(diag.get("joint_competitor_y") or "")
        m.joint_competitor_scale = str(diag.get("joint_competitor_scale") or "")
        m.joint_overlap = str(diag.get("joint_overlap") or "")
        m.joint_boundary_peak = int(diag.get("joint_boundary_peak") or 0)
        m.joint_heatmap_ms = str(diag.get("joint_heatmap_ms") or "")
        m.joint_search_ms = str(diag.get("joint_search_ms") or "")
        m.joint_total_ms = str(diag.get("joint_total_ms") or "")
        m.joint_rejection_reason = str(diag.get("joint_rejection_reason") or "")
        m.joint_scale_rejection_reason = str(diag.get("joint_scale_rejection_reason") or "")
        m.joint_dx_rejection_reason = str(diag.get("joint_dx_rejection_reason") or "")
        m.joint_dy_rejection_reason = str(diag.get("joint_dy_rejection_reason") or "")
        m.joint_patch_viz = str(diag.get("joint_patch_viz") or "")
        m.joint_heatmap_b64 = str(diag.get("joint_heatmap_b64") or "")
        m.joint_scale_profile = str(diag.get("joint_scale_profile") or "")
        m.joint_rotation_deg = str(diag.get("joint_rotation_deg") or "")
        m.joint_rotation_confidence = str(diag.get("joint_rotation_confidence") or "")
        m.joint_rotation_valid = int(diag.get("joint_rotation_valid") or 0)
        m.joint_rotation_boundary = int(diag.get("joint_rotation_boundary") or 0)
        m.joint_rotation_profile = str(diag.get("joint_rotation_profile") or "")
        m.joint_margin_rotation = str(diag.get("joint_margin_rotation") or "")
        m.joint_competitor_rotation = str(diag.get("joint_competitor_rotation") or "")
        m.joint_raw_rotation_deg = str(diag.get("joint_raw_rotation_deg") or "")
        m.joint_raw_rotation_confidence = str(diag.get("joint_raw_rotation_confidence") or "")
        m.joint_zero_rotation_score = str(diag.get("joint_zero_rotation_score") or "")
        m.joint_zero_rotation_dx = str(diag.get("joint_zero_rotation_dx") or "")
        m.joint_zero_rotation_dy = str(diag.get("joint_zero_rotation_dy") or "")
        m.joint_zero_rotation_scale = str(diag.get("joint_zero_rotation_scale") or "")
        m.joint_zero_rotation_margin_x = str(diag.get("joint_zero_rotation_margin_x") or "")
        m.joint_zero_rotation_margin_y = str(diag.get("joint_zero_rotation_margin_y") or "")
        m.joint_zero_rotation_margin_scale = str(diag.get("joint_zero_rotation_margin_scale") or "")
        m.joint_zero_rotation_overlap = str(diag.get("joint_zero_rotation_overlap") or "")
        m.joint_rotation_score_gain = str(diag.get("joint_rotation_score_gain") or "")
        m.joint_rotation_search_ms = str(diag.get("joint_rotation_search_ms") or "")
        m.joint_preprocess_ms = str(diag.get("joint_preprocess_ms") or "")
        m.joint_template_ms = str(diag.get("joint_template_ms") or "")
        m.joint_aggregate_ms = str(diag.get("joint_aggregate_ms") or "")
        m.joint_confidence_ms = str(diag.get("joint_confidence_ms") or "")
        m.joint_pred_dx = str(diag.get("joint_pred_dx") or "")
        m.joint_pred_dy = str(diag.get("joint_pred_dy") or "")
        m.joint_search_dx_min = str(diag.get("joint_search_dx_min") or "")
        m.joint_search_dx_max = str(diag.get("joint_search_dx_max") or "")
        m.joint_search_dy_min = str(diag.get("joint_search_dy_min") or "")
        m.joint_search_dy_max = str(diag.get("joint_search_dy_max") or "")
        m.joint_translation_boundary = int(diag.get("joint_translation_boundary") or 0)
        m.joint_frame_age_start_ms = str(diag.get("joint_frame_age_start_ms") or "")
        m.joint_frame_age_end_ms = str(diag.get("joint_frame_age_end_ms") or "")
        m.joint_queue_wait_ms = str(diag.get("joint_queue_wait_ms") or "")
        jfail = str(diag.get("match_fail_reason") or "")
        if jfail and not m.match_fail_reason:
            m.match_fail_reason = jfail

    def _annotate_gradient_fields(self, m: Measurement) -> None:
        diag = None
        try:
            diag = getattr(self.matcher, "_last_grad_diag", None)
        except Exception:
            diag = None
        if not isinstance(diag, dict):
            try:
                from gradient_match import last_grad_diag

                diag = last_grad_diag()
            except Exception:
                diag = {}
        m.gradient_candidate_patches = int(diag.get("gradient_candidate_patches") or 0)
        m.gradient_selected_patches = int(diag.get("gradient_selected_patches") or 0)
        m.gradient_reliable_matches = int(diag.get("gradient_reliable_matches") or 0)
        m.gradient_consensus_inliers = int(diag.get("gradient_consensus_inliers") or 0)
        m.gradient_consensus_ratio = str(diag.get("gradient_consensus_ratio") or "")
        m.gradient_median_similarity = str(diag.get("gradient_median_similarity") or "")
        m.gradient_median_peak_margin = str(diag.get("gradient_median_peak_margin") or "")
        m.gradient_dx = str(diag.get("gradient_dx") or "")
        m.gradient_dy = str(diag.get("gradient_dy") or "")
        m.gradient_scale = str(diag.get("gradient_scale") or "")
        m.gradient_rotation_deg = str(diag.get("gradient_rotation_deg") or "")
        m.gradient_translation_valid = int(diag.get("gradient_translation_valid") or 0)
        m.gradient_scale_valid = int(diag.get("gradient_scale_valid") or 0)
        m.gradient_rotation_valid = int(diag.get("gradient_rotation_valid") or 0)
        m.gradient_scale_pairwise_median = str(
            diag.get("gradient_scale_pairwise_median") or ""
        )
        m.gradient_scale_pairwise_mad = str(diag.get("gradient_scale_pairwise_mad") or "")
        m.gradient_spatial_baseline = str(diag.get("gradient_spatial_baseline") or "")
        m.gradient_median_reprojection_error = str(
            diag.get("gradient_median_reprojection_error") or ""
        )
        m.gradient_processing_ms = str(diag.get("gradient_processing_ms") or "")
        m.gradient_model_type = str(diag.get("gradient_model_type") or "")
        m.gradient_rejection_reason = str(diag.get("gradient_rejection_reason") or "")
        m.gradient_scale_rejection_reason = str(
            diag.get("gradient_scale_rejection_reason") or ""
        )
        m.gradient_patch_viz = str(diag.get("gradient_patch_viz") or "")
        gfail = str(diag.get("match_fail_reason") or "")
        if gfail and not m.match_fail_reason:
            m.match_fail_reason = gfail

    def _annotate_reference_roles(self, m: Measurement, capture_t: float) -> None:
        # Once on LOCAL, advertise the local (or none while seeking) — never a stale absolute.
        if self.local_active and int(self.local_ref_id) >= 0:
            m.primary_reference_id = int(self.local_ref_id)
            m.primary_reference_status = LocalTrackingState.LOCAL_TRACKING.value
        elif self.stay_on_local:
            m.primary_reference_id = -1
            m.primary_reference_status = LocalTrackingState.LOCAL_REACQUIRING.value
        else:
            m.primary_reference_id = int(self.current_ref_id)
            m.primary_reference_status = self.current_ref_status.value
        m.backup_reference_id = int(self.backup_ref_id)
        m.reference_sharpness = (
            None
            if self.current_ref_sharpness is None
            else float(self.current_ref_sharpness)
        )
        m.reference_quality_tier = str(self.current_ref_quality_tier or "")
        m.reference_acceptance_or_rejection_reason = str(
            self.reference_accept_or_reject_reason or ""
        )
        cand = self.soft_candidate
        if cand is None:
            m.candidate_reference_id = -1
            m.candidate_age_ms = None
            m.candidate_sharpness = None
            m.candidate_feature_count = None
            m.candidate_validation_streak = 0
            m.promotion_validation_count = 0
        else:
            m.candidate_reference_id = int(cand.frame_id)
            m.candidate_age_ms = 1000.0 * max(0.0, float(capture_t) - float(cand.capture_t))
            m.candidate_sharpness = float(cand.sharpness)
            m.candidate_feature_count = int(cand.feature_count)
            m.candidate_validation_streak = int(cand.validation_streak)
            m.promotion_validation_count = int(cand.validation_streak)
            self.diag_max_candidate_streak = max(
                self.diag_max_candidate_streak, int(cand.validation_streak)
            )
        m.candidate_validation_inliers = self.candidate_validation_inliers
        m.candidate_validation_coverage = self.candidate_validation_coverage
        m.candidate_rejection_reason = self.candidate_rejection_reason
        m.candidate_promotion_reason = self.candidate_promotion_reason
        m.candidate_transform_consistency_error = self.candidate_transform_consistency_error
        m.reference_used_for_measurement = int(m.reference_id)
        m.reference_change_reason = self.ref_change_reason
        m.measurement_reference_status = self.measurement_reference_status
        m.history_match_used = bool(self.history_match_used)
        m.history_promotion_attempted = bool(self.history_promotion_attempted)
        m.history_promotion_blocked = bool(self.history_promotion_blocked)
        m.history_promotion_block_reason = self.history_promotion_block_reason

    def _validate_soft_candidate(
        self,
        g: np.ndarray,
        fid: int,
        capture_t: float,
        *,
        primary_hit: Optional[Dict[str, Any]],
        primary_composed: Optional[SimilarityPose],
        budget_deadline: float,
        cand_log: List[Dict[str, Any]],
        breakdown: Dict[str, float],
    ) -> None:
        """Match pending soft-rekey candidate against a later frame when budget allows."""
        self._expire_soft_candidate_if_needed(capture_t)
        cand = self.soft_candidate
        if cand is None:
            return
        if fid == cand.frame_id or fid == cand.last_validation_fid:
            return  # never validate against itself / never double-count
        if self._budget_left_ms(budget_deadline) < MIN_LK_BUDGET_MS:
            # Skip neither succeeds nor fails probation; leave candidate pending.
            return
        hit, _a = self._try_match(
            cand.gray,
            g,
            allow_wide=False,
            ref_id=cand.frame_id,
            method="soft_candidate_lk",
            budget_deadline=budget_deadline,
            cand_log=cand_log,
            breakdown=breakdown,
            breakdown_key="soft_candidate_lk_ms",
        )
        if hit is None or not self._hit_usable(hit, min_conf=0.25):
            self.candidate_validation_inliers = 0 if hit is None else int(hit.get("n", 0))
            self.candidate_validation_coverage = (
                None if hit is None else float(hit.get("coverage", 0.0))
            )
            self._clear_soft_candidate("candidate_validation_failed", count_reject=True)
            return
        # Soft-rekey promotion still needs a full xy lock (same rule as new local refs).
        if not self._hit_full_xy(hit):
            self.candidate_validation_inliers = int(hit.get("n", 0))
            self.candidate_validation_coverage = float(hit.get("coverage", 0.0))
            self._clear_soft_candidate("candidate_partial_axes_only", count_reject=True)
            return
        ok_q, why = self._absolute_quality_ok(hit, self.chain_uncertainty)
        self.candidate_validation_inliers = int(hit["n"])
        self.candidate_validation_coverage = float(hit["coverage"])
        if not ok_q:
            self._clear_soft_candidate(f"candidate_quality_{why}", count_reject=True)
            return
        # Consistency vs primary estimate when both are available.
        # cand.pose_to_origin is the candidate image's transform to origin (fixed at nomination).
        cand_pose = hit["pose"]
        frame_via_cand = cand.pose_to_origin.compose(cand_pose)
        if primary_hit is not None and primary_composed is not None:
            err = math.hypot(
                float(frame_via_cand.tx - primary_composed.tx),
                float(frame_via_cand.ty - primary_composed.ty),
            )
            self.candidate_transform_consistency_error = err
            if err > float(SOFT_REKEY_CONSISTENCY_PX):
                self._clear_soft_candidate("candidate_inconsistent_transform", count_reject=True)
                return
        else:
            self.candidate_transform_consistency_error = None
        cand.validation_streak += 1
        cand.last_validation_fid = fid
        cand.consistency_error = self.candidate_transform_consistency_error
        if cand.validation_streak >= int(SOFT_REKEY_VALIDATION_STREAK):
            self._promote_soft_candidate(step_u=self._uncertainty_step(hit))

    def _try_backup_lk(
        self,
        g: np.ndarray,
        budget_deadline: float,
        cand_log: List[Dict[str, Any]],
        breakdown: Dict[str, float],
    ) -> Tuple[Optional[Dict[str, Any]], int, SimilarityPose]:
        """Backup/old-reference rematch is disabled — never revert to a left-behind ref."""
        return None, self.current_ref_id, self.pose_to_origin

    def _log_attempt(
        self,
        cand_log: List[Dict[str, Any]],
        *,
        ref_id: int,
        method: str,
        dt_ms: float,
        budget_left_ms: float,
        hit: Optional[Dict[str, Any]],
        decision: str,
    ) -> None:
        entry = {
            "ref_id": ref_id,
            "method": method,
            "dt_ms": round(dt_ms, 2),
            "budget_left_ms": round(budget_left_ms, 2),
            "decision": decision,
        }
        if hit is not None:
            entry.update(
                n=int(hit["n"]),
                coverage=round(float(hit["coverage"]), 4),
                reproj=round(float(hit["reproj"]), 3),
                conf=round(float(hit["conf_track"]), 3),
                wide=bool(hit.get("wide")),
                theta_deg=round(float(np.degrees(hit["pose"].theta)), 2),
            )
        cand_log.append(entry)

    def _budget_left_ms(self, deadline: float) -> float:
        if self.offline_ignore_match_budget or deadline == float("inf"):
            return float("inf")
        return max(0.0, 1000.0 * (deadline - time.monotonic()))

    def _sync_lk_sim2_reference(
        self, gray: np.ndarray, frame_id: int, capture_t: float
    ) -> None:
        """Reset consecutive LK+Sim(2) accumulation onto a new primary reference."""
        if self.lk_sim2 is None:
            return
        try:
            self.lk_sim2.set_reference(_gray(gray), int(frame_id), float(capture_t))
            self.matcher._lk_sim2_tracker = self.lk_sim2
        except Exception:
            pass

    def _reset_relative_scale_for_new_ref(
        self, gray: np.ndarray, frame_id: int, capture_t: float
    ) -> None:
        """New ref image: relative edge hold restarts at 1.0; clear stale LK hops.

        Absolute/local carry seeds keep published distance continuity separately.
        Without this, local reacquire left the old LK tracker + hop ring + absolute
        ``_last_control_scale`` in place and the first async edge could yank s
        (20261218-104943 frames 306–308).
        """
        self._sync_lk_sim2_reference(gray, frame_id, capture_t)
        try:
            from edge_normal_async import (
                clear_lk_scale_deltas,
                get_edge_normal_worker,
                record_scale_at_frame,
            )

            clear_lk_scale_deltas(self.matcher)
            ref_gen = int(getattr(self.lk_sim2, "reference_generation", 0) or 0)
            record_scale_at_frame(self.matcher, frame_id=int(frame_id), s=1.0)
            worker = get_edge_normal_worker()
            if hasattr(worker, "seed_consecutive_chain"):
                worker.seed_consecutive_chain(gray, int(frame_id), ref_gen)
        except Exception:
            pass
        try:
            self.matcher._last_control_scale = 1.0
            self.matcher._ds_scale_live = False
            self.matcher._edge_ds_applied_to_id = -1
            self.matcher._lk_scale_delta_ref_gen = int(
                getattr(self.lk_sim2, "reference_generation", 0) or 0
            )
        except Exception:
            pass

    def _method_min_inliers(self, hit: Dict[str, Any], default: int) -> int:
        method = str(hit.get("method") or "")
        if method.startswith("lk_sim2"):
            return 4
        if method.startswith("joint_gradient"):
            from joint_gradient_match import JOINT_MIN_CONTRIBUTING

            # Joint confidence replaces independent inlier counts; use contributors floor.
            return int(JOINT_MIN_CONTRIBUTING)
        if method.startswith("gradient_similarity"):
            from gradient_match import GRAD_MIN_INLIERS

            return int(GRAD_MIN_INLIERS)
        if method.startswith("gradient_translation") or method.startswith("gradient_"):
            from gradient_match import GRAD_TRANS_MIN_SUPPORT

            return int(GRAD_TRANS_MIN_SUPPORT)
        if method.startswith("ecc"):
            return int(_ECC_MIN_SUPPORT_CELLS)
        return int(default)

    def _hit_usable(self, hit: Optional[Dict[str, Any]], *, min_n: Optional[int] = None, min_conf: float = 0.20) -> bool:
        if hit is None:
            return False
        if min_n is None:
            nmin = self._method_min_inliers(hit, self.min_ok)
        else:
            nmin = min_n
        return hit["n"] >= nmin and hit["conf_track"] >= min_conf

    @staticmethod
    def _hit_full_xy(hit: Dict[str, Any]) -> bool:
        """True when both translation axes are clear (required for new references)."""
        method = str(hit.get("method") or "")
        if method.startswith("joint_gradient_partial"):
            return False
        if "dx_valid" in hit and "dy_valid" in hit:
            return bool(hit.get("dx_valid")) and bool(hit.get("dy_valid"))
        if "translation_valid" in hit:
            return bool(hit.get("translation_valid"))
        return True

    def _absolute_quality_ok(self, hit: Dict[str, Any], chain_u: float) -> Tuple[bool, str]:
        """Reject sparse / high-error absolute candidates (frame 43→44 style).

        ``chain_u`` is *accumulated* multi-hop uncertainty only. Do not add the
        instantaneous ``_uncertainty_step(hit)``: that term is dominated by
        ``0.08/coverage`` and makes the sparse-method coverage floor unreachable
        (lk_sim2 floor 0.02 vs step>3.5 whenever coverage≲0.023). Coverage /
        inliers / reproj already gate single-frame geometry.
        """
        nmin = self._method_min_inliers(hit, MIN_ABS_INLIERS)
        if int(hit["n"]) < nmin:
            return False, f"reject_abs_inliers={hit['n']}<{nmin}"
        method = str(hit.get("method") or "")
        sparse = (
            method.startswith("gradient")
            or method.startswith("joint_gradient")
            or method.startswith("lk_sim2")
        )
        # Sparse estimators: allow thin hulls when support + reproj are solid
        # (low-texture ground scenes during arming concentrate points on a door
        # frame / marker; dense ECC floors would false-trip absolute loss).
        if sparse:
            n = int(hit["n"])
            reproj = float(hit["reproj"])
            if n >= max(8, nmin) and reproj <= 2.0:
                cov_floor = 0.0
            else:
                cov_floor = 0.01
        else:
            cov_floor = MIN_ABS_COVERAGE
        if float(hit["coverage"]) < cov_floor:
            return False, f"reject_abs_coverage={hit['coverage']:.3f}<{cov_floor}"
        if float(hit["reproj"]) > MAX_ABS_REPROJ_PX:
            return False, f"reject_abs_reproj={hit['reproj']:.2f}>{MAX_ABS_REPROJ_PX}"
        if chain_u > MAX_CHAIN_UNCERTAINTY:
            return False, f"reject_abs_chain_u={chain_u:.2f}>{MAX_CHAIN_UNCERTAINTY}"
        if hit.get("wide") and float(hit["coverage"]) < 0.12:
            return False, "reject_wide_low_coverage"
        return True, "accept_abs"

    def _uncertainty_step(self, hit: Dict[str, Any]) -> float:
        n = max(1, int(hit["n"]))
        cov = max(1e-3, float(hit["coverage"]))
        reproj = float(hit["reproj"])
        return (1.0 / n) * 8.0 + (0.08 / cov) + max(0.0, (reproj - 2.0) / 10.0)

    def _try_match(
        self,
        ref_gray: np.ndarray,
        cur_gray: np.ndarray,
        *,
        allow_wide: bool,
        ref_id: int,
        method: str,
        budget_deadline: float,
        cand_log: List[Dict[str, Any]],
        breakdown: Dict[str, float],
        breakdown_key: str,
    ) -> Tuple[Optional[Dict[str, Any]], int]:
        if allow_wide and not self._wide_match_allowed():
            self._log_attempt(
                cand_log,
                ref_id=ref_id,
                method=method,
                dt_ms=0.0,
                budget_left_ms=self._budget_left_ms(budget_deadline),
                hit=None,
                decision="skipped_wide_live",
            )
            return None, 0
        min_needed = MIN_WIDE_BUDGET_MS if allow_wide else MIN_LK_BUDGET_MS
        if (not self._budget_remaining(budget_deadline)) or (
            self._budget_left_ms(budget_deadline) < min_needed
        ):
            self._log_attempt(
                cand_log,
                ref_id=ref_id,
                method=method,
                dt_ms=0.0,
                budget_left_ms=self._budget_left_ms(budget_deadline),
                hit=None,
                decision="skipped_budget",
            )
            return None, 0
        t0 = time.monotonic()
        left0 = self._budget_left_ms(budget_deadline)
        try:
            self.matcher._match_budget_ms = float(left0)
            # Freshness context for joint diagnostics (age / queue wait).
            cap = getattr(self, "_joint_frame_capture_t", None)
            self.matcher._joint_capture_t = float(cap) if cap is not None else None
            qwa = getattr(self, "_joint_frame_queue_age_ms", None)
            self.matcher._joint_queue_wait_ms = (
                float(qwa) if qwa is not None else None
            )
            # Consecutive LK+Sim2 needs the live frame id / capture time.
            self.matcher._lk_sim2_frame_id = int(
                getattr(self, "_frame_i", getattr(self, "_camera_id_hint", -1) or -1)
            )
            if getattr(self, "_camera_id_hint", None) is not None:
                self.matcher._lk_sim2_frame_id = int(self._camera_id_hint)
            self.matcher._lk_sim2_capture_t = (
                float(cap) if cap is not None else None
            )
            self.matcher._lk_sim2_tracker = self.lk_sim2
        except Exception:
            pass
        hit = match_pair(
            self.matcher,
            ref_gray,
            cur_gray,
            allow_wide=allow_wide,
            ref_id=ref_id,
            budget_ms=float(left0) if left0 != float("inf") else None,
        )
        dt = 1000.0 * (time.monotonic() - t0)
        breakdown[breakdown_key] = breakdown.get(breakdown_key, 0.0) + dt
        left = self._budget_left_ms(budget_deadline)
        fail_why = str(getattr(self.matcher, "_last_match_fail_reason", "") or "")
        if hit is None:
            decision = fail_why or "no_match"
        elif not self._hit_usable(hit):
            # Method-aware floors (LK min_ok / ECC cells / gradient patch inliers).
            decision = (
                f"reject_weak_n={hit.get('n')}_conf={float(hit.get('conf_track', 0)):.3f}"
                + (f"+{fail_why}" if fail_why else "")
            )
        else:
            decision = "candidate"
        self._log_attempt(
            cand_log,
            ref_id=ref_id,
            method=method,
            dt_ms=dt,
            budget_left_ms=left,
            hit=hit,
            decision=decision,
        )
        return hit, 1

    def _linked_history_candidates(self) -> List[FrameRecord]:
        """Origin-linked history for measurement. Prefer PROVEN; never return REJECTED."""
        recent = list(reversed(self.history))[:HISTORY_FALLBACK_MAX]
        linked = [
            r
            for r in recent
            if r.linked_to_origin
            and r.pose_from_origin is not None
            and r.ref_status != ReferenceStatus.REJECTED
            and r.frame_id not in self.soft_failed_candidate_set
        ]
        proven = [r for r in linked if r.ref_status == ReferenceStatus.PROVEN]
        other = [r for r in linked if r.ref_status != ReferenceStatus.PROVEN]
        return proven + other

    def take_local_ref_image(self) -> Optional[np.ndarray]:
        """Consume pending local-reference image (non-blocking; never waits on vision)."""
        try:
            return self._local_ref_image_q.get_nowait()
        except queue.Empty:
            return None

    def drain_diag_images(self) -> List[Tuple[str, np.ndarray]]:
        """Drain diagnostic images without acquiring the vision processing lock."""
        out: List[Tuple[str, np.ndarray]] = []
        while True:
            try:
                out.append(self._diag_image_q.get_nowait())
            except queue.Empty:
                break
        return out

    def drain_local_events(self) -> List[Dict[str, Any]]:
        """Drain LOCAL state-transition events without acquiring the vision processing lock."""
        out: List[Dict[str, Any]] = []
        while True:
            try:
                out.append(self._local_event_q.get_nowait())
            except queue.Empty:
                break
        return out

    def diagnostic_drop_counts(self) -> Dict[str, int]:
        return {
            "diagnostic_images_dropped": int(self.diag_images_dropped),
            "diagnostic_events_dropped": int(self.diag_events_dropped),
        }

    def flight_local_summary(self) -> Dict[str, Any]:
        with self._lock:
            t_loss = self.diag_t_abs_loss
            t_attempt = self.diag_t_first_local_attempt
            t_acq = self.diag_t_local_acquired
            return {
                "absolute_tracking_losses": self.diag_abs_loss_count,
                "local_acquisition_attempts": self.diag_local_acquire_attempts,
                "local_validation_attempts_executed": self.diag_local_validation_executed,
                "local_attempts_skipped_due_to_budget": self.diag_budget_skips,
                "candidates_evaluated": self.diag_candidates_evaluated,
                "candidates_selected": self.diag_candidates_selected,
                "max_validation_streak": self.diag_max_validation_streak,
                "successful_local_acquisitions": self.diag_local_acquisitions,
                "budget_related_skips": self.diag_budget_skips,
                "rejection_reason_histogram": dict(self.diag_rejection_hist),
                "diagnostic_images_dropped": int(self.diag_images_dropped),
                "diagnostic_events_dropped": int(self.diag_events_dropped),
                "local_recovery_episode_id": int(self.local_recovery_episode_id),
                "local_expired_candidate_count": int(self.local_expired_candidate_count),
                "local_failed_candidate_count": len(self.local_failed_candidate_set),
                "local_max_candidate_age_ms": float(LOCAL_MAX_CANDIDATE_AGE_MS),
                "local_max_pending_age_ms": float(LOCAL_MAX_PENDING_AGE_MS),
                "local_recency_decay_ms": float(LOCAL_RECENCY_DECAY_MS),
                "vision_hard_deadline_ms": float(VISION_HARD_DEADLINE_MS),
                "vision_target_processing_ms": float(VISION_TARGET_PROCESSING_MS),
                "live_allow_wide_match": bool(LIVE_ALLOW_WIDE_MATCH),
                "vision_deadline_exceeded_count": int(self.vision_deadline_exceeded_count),
                "stale_result_discarded_count": int(self.stale_result_discarded_count),
                "local_acquisitions_from_deadline": int(self.diag_deadline_local_acquisitions),
                "max_gap_without_fresh_vision_s": float(self.diag_max_gap_without_fresh_s),
                "camera_buffer": self.camera_buffer.snapshot_stats(),
                "vision_processing_ms": _pct_summary(self.diag_vision_process_ms),
                "vision_total_age_ms": _pct_summary(self.diag_vision_age_ms),
                "soft_rekey_candidates_created": int(self.diag_soft_candidates_created),
                "soft_rekey_candidates_promoted": int(self.diag_soft_candidates_promoted),
                "soft_rekey_candidates_rejected": int(self.diag_soft_candidates_rejected),
                "soft_rekey_candidates_expired": int(self.diag_soft_candidates_expired),
                "backup_recoveries": int(self.diag_backup_recoveries),
                "history_promotions_blocked": int(self.diag_history_promotions_blocked),
                "primary_reference_changes": int(self.diag_primary_changes),
                "max_candidate_validation_streak": int(self.diag_max_candidate_streak),
                "ms_abs_loss_to_first_local_attempt": (
                    None
                    if t_loss is None or t_attempt is None
                    else round(1000.0 * (t_attempt - t_loss), 1)
                ),
                "ms_abs_loss_to_local_acquisition": (
                    None
                    if t_loss is None or t_acq is None
                    else round(1000.0 * (t_acq - t_loss), 1)
                ),
            }

    def _note_rejection(
        self,
        reason: str,
        value: Optional[float] = None,
        threshold: Optional[float] = None,
        *,
        count: bool = True,
    ) -> None:
        self.local_rejection_reason = reason
        self.local_rejection_value = value
        self.local_rejection_threshold = threshold
        if count and reason:
            self.diag_rejection_hist[reason] = self.diag_rejection_hist.get(reason, 0) + 1

    def _queue_diag_image(self, name: str, img: np.ndarray) -> None:
        """Non-blocking diagnostic image publish; drops oldest policy when full."""
        if img is None:
            return
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        item = (name, img.copy())
        try:
            self._diag_image_q.put_nowait(item)
        except queue.Full:
            try:
                self._diag_image_q.get_nowait()
            except queue.Empty:
                pass
            self.diag_images_dropped += 1
            try:
                self._diag_image_q.put_nowait(item)
            except queue.Full:
                self.diag_images_dropped += 1

    def _queue_local_event(self, event: Dict[str, Any]) -> None:
        """Non-blocking LOCAL state-transition event; drop newest if full (keep older transitions)."""
        try:
            self._local_event_q.put_nowait(event)
        except queue.Full:
            self.diag_events_dropped += 1

    def _queue_local_ref_image(self, img: np.ndarray) -> None:
        try:
            self._local_ref_image_q.put_nowait(img)
        except queue.Full:
            try:
                self._local_ref_image_q.get_nowait()
            except queue.Empty:
                pass
            self.diag_images_dropped += 1
            try:
                self._local_ref_image_q.put_nowait(img)
            except queue.Full:
                self.diag_images_dropped += 1

    def _absolute_is_lost(self) -> bool:
        """True when absolute tracking is gone and a local ref should be forced."""
        return self.state in (
            TrackingState.LOST,
            TrackingState.RELOCALIZING,
        ) or (
            not self.linked_to_origin
            and int(self.consecutive_failures) >= int(self.lost_after_fails)
        )

    def _local_validate_required(self) -> int:
        """Validation streak needed before activating a local reference."""
        if self._absolute_is_lost() or self.force_immediate_local:
            return max(1, int(LOCAL_VALIDATE_FRAMES_WHEN_LOST))
        return max(1, int(LOCAL_VALIDATE_FRAMES))

    def _local_activation_allowed(self, now_capture_t: Optional[float] = None) -> Tuple[bool, str]:
        """Whether a validated LOCAL candidate may become the active reference."""
        lost = self._absolute_is_lost() or bool(self.force_immediate_local)
        # When absolute is LOST, acquire a new local ref at all costs (no reset cap).
        if (
            self.local_reset_count >= LOCAL_MAX_RESETS
            and not (lost and LOCAL_IGNORE_MAX_RESETS_WHEN_LOST)
        ):
            return False, "maximum_resets_reached"
        # Prefer capture-time clock so offline replay is independent of wall-clock speed.
        interval = float(LOCAL_MIN_RESET_INTERVAL_S)
        if interval > 0.0:
            if self.local_last_reset_capture_t is not None and now_capture_t is not None:
                elapsed = float(now_capture_t) - float(self.local_last_reset_capture_t)
                if elapsed < interval:
                    return False, "minimum_reset_interval"
            elif self.local_last_reset_t > 0.0:
                elapsed = time.monotonic() - float(self.local_last_reset_t)
                if elapsed < interval:
                    return False, "minimum_reset_interval"
        return True, ""

    def _local_reset_cooldown_remaining_ms(self, now_capture_t: Optional[float] = None) -> Optional[float]:
        interval = float(LOCAL_MIN_RESET_INTERVAL_S)
        if interval <= 0.0:
            return 0.0
        if self.local_last_reset_capture_t is not None and now_capture_t is not None:
            left = interval - (
                float(now_capture_t) - float(self.local_last_reset_capture_t)
            )
            return max(0.0, 1000.0 * left)
        if self.local_last_reset_t <= 0.0:
            return 0.0
        left = interval - (time.monotonic() - float(self.local_last_reset_t))
        return max(0.0, 1000.0 * left)

    def _force_local_reacquire(
        self, reason: str, loss_capture_t: Optional[float] = None
    ) -> None:
        """Immediate local-reference search (no acquire delay)."""
        self.force_immediate_local = True
        self.immediate_local_reason = reason
        self.local_reacquisition_started = True
        if self.local_acquisition_state in (
            "NOT_NEEDED",
            "WAITING_FOR_DELAY",
            "LOCAL_LOST",
            "",
        ):
            self.local_acquisition_state = "SEARCHING"
        if loss_capture_t is not None and not self.local_recovery_active:
            self._start_recovery_episode(float(loss_capture_t))

    def _absolute_watchdog_remaining_ms(self, now_t: Optional[float] = None) -> Optional[float]:
        """Remaining ms before absolute-loss land timeout (does not refresh on LOCAL).

        Matches wall_hover_core.TRACK_LOST_LAND_S (=1.0s). Kept as a literal here to
        avoid a circular import with wall_hover_core. ``now_t`` should be on the same
        clock as ``last_absolute_capture_t`` (capture time / monotonic hybrid).
        """
        t = float(now_t) if now_t is not None else time.monotonic()
        age = self._time_since_absolute_ms(t)
        if age == float("inf"):
            return None
        return max(0.0, 1000.0 * 1.0 - float(age))

    def _note_local_match_success(self, fid: int, capture_t: float) -> None:
        self.local_consecutive_failures = 0
        self.local_last_success_fid = int(fid)
        self.local_last_success_capture_t = float(capture_t)
        self.local_last_failure_fid = -1
        self.local_tracking_state = LocalTrackingState.LOCAL_TRACKING.value
        self.local_acquisition_state = "TRACKING_LOCAL"
        self.local_rejection_reason = ""
        self.local_loss_reason = ""

    def _declare_local_lost(self, fid: int, capture_t: float, *, reason: str) -> None:
        """Invalidate active LOCAL and enable immediate replacement search (no 300 ms delay)."""
        prev_id = int(self.local_ref_id)
        prev_gray = self.local_ref_gray
        prev_t = float(self.local_ref_t)
        # Archive pose-at-loss before clearing (post-takeoff only).
        if prev_id >= 0 and prev_gray is not None:
            ax, ay, a_s = self._current_pose_for_archive()
            self._archive_local_ref(
                frame_id=prev_id,
                capture_t=prev_t,
                gray=prev_gray,
                x=ax,
                y=ay,
                s=a_s,
            )
        self.local_previous_reference_id = prev_id
        self.local_previous_ref_gray = prev_gray.copy() if prev_gray is not None else None
        self.local_previous_ref_t = prev_t
        if prev_id >= 0:
            self._blacklist_failed_candidate(prev_id)
        self.local_loss_reason = reason
        self.local_loss_frame_id = int(fid)
        self.local_tracking_state = LocalTrackingState.LOCAL_LOST.value
        self.local_acquisition_state = "LOCAL_LOST"
        self.local_reacquisition_started = True
        self.local_reacquisition_attempt_count += 1
        self.local_reacquisition_start_capture_t = float(capture_t)
        self.local_reference_generation += 1
        self.local_replacement_block_reason = ""
        self.local_replacement_reference_id = -1
        self.local_replacement_linked_to_previous = False
        self.local_coordinate_reset = False
        # Invalidate active LOCAL; keep absolute refs, history, camera buffer.
        self.local_active = False
        self.local_ref_gray = None
        self.local_ref_id = -1
        self.local_ref_t = 0.0
        self.local_ref_score = 0.0
        self.local_validation_streak = 0
        self.local_pending = None
        self.local_pending_last_fid = -1
        self.absolute_recovery_streak = 0
        self.local_consecutive_failures = 0
        # Skip LOCAL_ACQUIRE_DELAY_S — absolute already lost; reacquire immediately.
        self.force_immediate_local = True
        self.immediate_local_reason = "local_reference_lost_reacquire"
        self.local_tracking_state = LocalTrackingState.LOCAL_REACQUIRING.value
        self.local_acquisition_state = "LOCAL_REACQUIRING"
        self._note_rejection(reason)
        self._queue_local_event(
            {
                "event": "local_reference_lost",
                "t_mono": time.monotonic(),
                "reason": reason,
                "frame_id": int(fid),
                "previous_local_id": prev_id,
                "generation": int(self.local_reference_generation),
                "reacquisition_attempt": int(self.local_reacquisition_attempt_count),
            }
        )
        self._queue_local_event(
            {
                "event": "local_reacquisition_started",
                "t_mono": time.monotonic(),
                "previous_local_id": prev_id,
                "capture_t": float(capture_t),
            }
        )
        # Keep / start a recovery episode WITHOUT clearing the failed-ID blacklist
        # (standard _start_recovery_episode clears exclusions — wrong for reacquisition).
        if not self.local_recovery_active:
            self.local_recovery_episode_id += 1
            self.local_loss_start_capture_t = float(capture_t)
            self.local_recovery_active = True
            self._queue_local_event(
                {
                    "event": "local_recovery_episode_start",
                    "t_mono": time.monotonic(),
                    "episode_id": self.local_recovery_episode_id,
                    "loss_start_capture_t": self.local_loss_start_capture_t,
                    "reason": "local_reference_lost_reacquire",
                }
            )

    def _note_local_match_failure(
        self,
        fid: int,
        capture_t: float,
        why: str,
        *,
        budget_skipped: bool = False,
    ) -> bool:
        """Record a LOCAL match failure. Returns True if LOCAL was declared lost.

        Duplicate camera frames and budget skips do not advance the failure counter.
        Soft competitor/profile failures (same-direction ambiguity, partial axes)
        degrade tracking but do not count toward reference replacement — only
        joint-overlap / opposing-direction failures do (plus hard match failures).
        """
        age_ms = None
        if self.local_last_success_capture_t is not None:
            age_ms = 1000.0 * max(0.0, float(capture_t) - float(self.local_last_success_capture_t))
        # Budget skips are not matching failures. Age-based loss only when timeout > 0.
        lost_timeout = float(LOCAL_LOST_TIMEOUT_MS)
        if budget_skipped:
            if (
                lost_timeout > 0.0
                and age_ms is not None
                and age_ms >= lost_timeout
            ):
                self._declare_local_lost(
                    fid,
                    capture_t,
                    reason=f"local_lost_no_local_success_{age_ms:.0f}ms_budget_skip",
                )
                return True
            return False
        self.local_rejection_reason = f"local_track_fail_{why}"
        if not self._local_failure_counts_toward_replace(why):
            self.local_tracking_state = LocalTrackingState.LOCAL_DEGRADED.value
            return False
        if int(fid) == int(self.local_last_failure_fid):
            self.local_tracking_state = LocalTrackingState.LOCAL_DEGRADED.value
            return False
        self.local_last_failure_fid = int(fid)
        self.local_consecutive_failures += 1
        # Overlap too small (< control min, or hard overlap reject): rekey immediately.
        immediate = self._overlap_failure_immediate_replace(why)
        lost = immediate or self.local_consecutive_failures >= int(
            LOCAL_MAX_CONSECUTIVE_FAILURES
        )
        if lost_timeout > 0.0 and age_ms is not None and age_ms >= lost_timeout:
            lost = True
        if lost:
            if immediate:
                detail = "overlap_immediate"
            elif self.local_consecutive_failures >= int(LOCAL_MAX_CONSECUTIVE_FAILURES):
                detail = f"consecutive_failures_{self.local_consecutive_failures}"
            else:
                detail = f"no_local_success_{age_ms:.0f}ms"
            self._declare_local_lost(
                fid,
                capture_t,
                reason=f"local_lost_{detail}_{why}",
            )
            return True
        self.local_tracking_state = LocalTrackingState.LOCAL_DEGRADED.value
        return False

    def _boost_relative_support(
        self,
        fid: int,
        *,
        inliers: int,
        coverage: float,
        reproj: float,
    ) -> None:
        """Use a successful relative match as soft evidence for LOCAL candidate selection."""
        if inliers < LOCAL_MIN_INLIERS:
            return
        support = float(inliers) / 40.0 + float(coverage) + max(0.0, 1.0 - float(reproj) / 5.0)
        for c in self.local_candidates:
            if c.frame_id == int(fid):
                c.relative_support = max(float(c.relative_support), support)
                c.relative_inliers = max(int(c.relative_inliers), int(inliers))
                c.score = float(c.score) + 0.15 * support
                return

    def _clear_local_reference(self, *, reason: str, sticky_rejection: bool = True) -> None:
        was = self.local_active
        self.local_active = False
        self.local_ref_gray = None
        self.local_ref_id = -1
        self.local_ref_t = 0.0
        self.local_ref_score = 0.0
        self.local_validation_streak = 0
        self.local_pending = None
        self.local_pending_last_fid = -1
        self.absolute_recovery_streak = 0
        self.local_consecutive_failures = 0
        if reason.startswith("absolute_"):
            self.local_pose_to_anchor = SimilarityPose()
        if was:
            self.local_acquisition_state = "LOCAL_LOST"
            self.local_tracking_state = LocalTrackingState.LOCAL_LOST.value
            if sticky_rejection:
                self._note_rejection(reason)
            self._queue_local_event(
                {"event": "local_reference_lost", "t_mono": time.monotonic(), "reason": reason}
            )
        elif sticky_rejection:
            # Clearing while inactive (e.g. origin lock) must not poison rejection for later abs-loss.
            pass
        else:
            self.local_acquisition_state = "NOT_NEEDED"
            self.local_tracking_state = LocalTrackingState.INACTIVE.value
        if reason.startswith("absolute_"):
            self.local_reacquisition_started = False
            self.local_tracking_state = LocalTrackingState.INACTIVE.value
            self.force_immediate_local = False
            self.immediate_local_reason = ""
            self.local_previous_ref_gray = None
            self.local_replacement_block_reason = ""

    def _start_recovery_episode(self, loss_capture_t: float) -> None:
        """Begin a fresh tracking-loss recovery episode (does not inherit prior pending state)."""
        self.local_recovery_episode_id += 1
        self.local_loss_start_capture_t = float(loss_capture_t)
        self.local_recovery_active = True
        self.local_pending = None
        self.local_pending_last_fid = -1
        self.local_validation_streak = 0
        self._clear_failed_candidates()
        self._clear_selected_candidate_diag()
        self.local_expired_candidate_count = 0
        self._queue_local_event(
            {
                "event": "local_recovery_episode_start",
                "t_mono": time.monotonic(),
                "episode_id": self.local_recovery_episode_id,
                "loss_start_capture_t": self.local_loss_start_capture_t,
            }
        )

    def _end_recovery_episode(self, *, reason: str) -> None:
        """End recovery episode after absolute restore; clear pending/exclusions."""
        self.force_immediate_local = False
        self.immediate_local_reason = ""
        if not self.local_recovery_active and self.local_pending is None and not self.local_failed_candidate_set:
            self.local_pending = None
            self.local_pending_last_fid = -1
            self.local_validation_streak = 0
            return
        ep = self.local_recovery_episode_id
        self.local_recovery_active = False
        self.local_pending = None
        self.local_pending_last_fid = -1
        self.local_validation_streak = 0
        self._clear_failed_candidates()
        self._clear_selected_candidate_diag()
        self.local_pending_age_ms = None
        self._queue_local_event(
            {
                "event": "local_recovery_episode_end",
                "t_mono": time.monotonic(),
                "episode_id": ep,
                "reason": reason,
            }
        )

    def _fill_camera_buffer_quality(
        self, gray: np.ndarray, capture_t: float, *, frame_id: int
    ) -> None:
        """Attach sharpness/features to the newest matching buffer entry (vision thread)."""
        sharp = image_sharpness(gray)
        n_feat = count_features(gray)
        with self.camera_buffer._lock:
            for fr in reversed(self.camera_buffer._frames):
                if abs(float(fr.capture_t) - float(capture_t)) < 1e-4 or fr.frame_id == frame_id:
                    fr.sharpness = sharp
                    fr.feature_count = n_feat
                    return
            # Not found (e.g. offline path without submit) — push now.
            self.camera_buffer._frames.append(
                CameraFrame(
                    frame_id=frame_id,
                    capture_t=float(capture_t),
                    gray=gray.copy(),
                    sharpness=sharp,
                    feature_count=n_feat,
                )
            )
            self.camera_buffer.frames_received += 1
            self.camera_buffer._prune_unlocked(capture_t)

    def _seed_candidates_from_camera_buffer(self, now_capture_t: float, *, exclude_id: int = -1) -> int:
        """Import recent camera-buffer frames into LOCAL candidate deque (vision thread)."""
        added = 0
        for fr in self.camera_buffer.recent(now_capture_t, max_age_ms=LOCAL_MAX_CANDIDATE_AGE_MS):
            if fr.frame_id == exclude_id:
                continue
            if fr.frame_id in self.local_failed_candidate_set:
                continue
            if fr.sharpness is None:
                fr.sharpness = image_sharpness(fr.gray)
            if fr.feature_count is None:
                fr.feature_count = count_features(fr.gray)
            # Buffer may hold secondary-tier frames; reject only unusable blur.
            if float(fr.sharpness) < float(REF_SHARP_SECONDARY):
                continue
            if fr.feature_count < max(8, LOCAL_MIN_FEATURES // 2):
                continue
            if any(c.frame_id == fr.frame_id for c in self.local_candidates):
                continue
            score = score_reference_candidate(
                sharpness=float(fr.sharpness), feature_count=int(fr.feature_count)
            )
            self.local_candidates.append(
                LocalCandidate(
                    frame_id=fr.frame_id,
                    capture_t=fr.capture_t,
                    gray=fr.gray.copy(),
                    sharpness=float(fr.sharpness),
                    feature_count=int(fr.feature_count),
                    score=score,
                )
            )
            added += 1
        return added

    def _annotate_freshness_fields(
        self,
        m: Measurement,
        *,
        capture_t: float,
        queue_age_ms: float,
        wide_attempted: bool,
        wide_skipped: bool,
        wide_ms: Optional[float],
        buffered_validation_frames_used: int,
        deadline_exceeded: bool = False,
        stale_discarded: bool = False,
        immediate_triggered: bool = False,
        immediate_reason: str = "",
    ) -> None:
        stats = self.camera_buffer.snapshot_stats()
        total_age = self._capture_age_ms(capture_t)
        m.camera_frame_id = int(m.frame_id)
        m.camera_capture_timestamp = float(capture_t)
        m.camera_buffer_size = int(stats["camera_buffer_size"])
        m.camera_frames_received = int(stats["camera_frames_received"])
        m.camera_frames_processed = int(stats["camera_frames_processed"])
        m.camera_frames_skipped = int(stats["camera_frames_skipped"])
        m.vision_queue_age_ms = float(queue_age_ms)
        m.vision_total_age_ms = float(total_age)
        m.vision_deadline_exceeded = bool(deadline_exceeded)
        m.vision_deadline_exceeded_count = int(self.vision_deadline_exceeded_count)
        m.stale_result_discarded = bool(stale_discarded)
        m.stale_result_discarded_count = int(self.stale_result_discarded_count)
        m.wide_matching_attempted = bool(wide_attempted)
        m.wide_matching_skipped = bool(wide_skipped)
        m.wide_matching_duration_ms = wide_ms
        m.wide_matching_skip_reason = str(self.wide_matching_skip_reason or "")
        m.absolute_matching_attempted = bool(self.absolute_matching_attempted)
        m.absolute_matching_failed = bool(self.absolute_matching_failed)
        m.absolute_matching_skipped = bool(self.absolute_matching_skipped)
        m.budget_remaining_at_skip_ms = self.budget_remaining_at_skip_ms
        m.background_recovery_active = False
        m.background_recovery_result_age_ms = None
        m.background_recovery_result_discarded = False
        m.immediate_local_recovery_triggered = bool(immediate_triggered or self.force_immediate_local)
        m.immediate_local_recovery_reason = immediate_reason or self.immediate_local_reason
        m.buffered_reference_candidates_available = len(
            self.camera_buffer.recent(capture_t, max_age_ms=LOCAL_MAX_CANDIDATE_AGE_MS)
        )
        m.buffered_validation_frames_used = int(buffered_validation_frames_used)
        if self.local_candidate_age_ms is not None:
            m.selected_reference_age_ms = self.local_candidate_age_ms
        elif self.local_active:
            m.selected_reference_age_ms = 1000.0 * max(0.0, capture_t - self.local_ref_t)
        else:
            m.selected_reference_age_ms = None
        self._annotate_reference_roles(m, capture_t)
        self.diag_vision_process_ms.append(float(m.processing_duration_ms))
        self.diag_vision_age_ms.append(float(total_age))
        if len(self.diag_vision_process_ms) > 4000:
            self.diag_vision_process_ms = self.diag_vision_process_ms[-2000:]
            self.diag_vision_age_ms = self.diag_vision_age_ms[-2000:]

    def _discard_for_deadline(
        self,
        m: Measurement,
        capture_t: float,
        *,
        queue_age_ms: float,
        wide_attempted: bool,
        wide_skipped: bool,
        wide_ms: Optional[float],
        buffered_validation_frames_used: int,
        immediate_reason: str,
    ) -> Measurement:
        """Convert a finished measurement into a non-control discard after hard deadline."""
        if not m.vision_deadline_exceeded:
            self.vision_deadline_exceeded_count += 1
        if not m.stale_result_discarded:
            self.stale_result_discarded_count += 1
        self._trigger_immediate_local(
            immediate_reason or "vision_deadline_exceeded",
            float(self.last_absolute_capture_t)
            if self.last_absolute_capture_t is not None
            else float(capture_t),
        )
        m.valid = False
        m.absolute_to_origin = False
        m.pose_mode = PoseMode.UNKNOWN
        m.reason = "vision_deadline_exceeded"
        m.vision_deadline_exceeded = True
        m.stale_result_discarded = True
        self._annotate_freshness_fields(
            m,
            capture_t=capture_t,
            queue_age_ms=queue_age_ms,
            wide_attempted=wide_attempted,
            wide_skipped=wide_skipped,
            wide_ms=wide_ms,
            buffered_validation_frames_used=buffered_validation_frames_used,
            deadline_exceeded=True,
            stale_discarded=True,
            immediate_triggered=True,
            immediate_reason=immediate_reason or "vision_deadline_exceeded",
        )
        return m

    def _clear_failed_candidates(self) -> None:
        self.local_failed_candidate_ids.clear()
        self.local_failed_candidate_set.clear()

    def _clear_selected_candidate_diag(self) -> None:
        self.local_candidate_score = None
        self.local_candidate_quality_score = None
        self.local_candidate_recency_weight = None
        self.local_candidate_final_score = None
        self.local_candidate_frame_id = -1
        self.local_candidate_age_ms = None
        self.local_candidate_sharpness = None
        self.local_candidate_feature_count = None
        self.local_candidate_spatial_coverage = None
        self.local_candidate_from_current_episode = False
        self.local_eligible_candidate_count = 0

    def _blacklist_failed_candidate(self, frame_id: int) -> None:
        if frame_id < 0:
            return
        if frame_id in self.local_failed_candidate_set:
            return
        if len(self.local_failed_candidate_ids) >= LOCAL_FAILED_CANDIDATE_MAX:
            old = self.local_failed_candidate_ids.popleft()
            self.local_failed_candidate_set.discard(old)
        self.local_failed_candidate_ids.append(frame_id)
        self.local_failed_candidate_set.add(frame_id)
        self.local_candidates = deque(
            (c for c in self.local_candidates if c.frame_id != frame_id),
            maxlen=LOCAL_CANDIDATE_BUFFER,
        )
        self._queue_local_event(
            {
                "event": "local_candidate_failed",
                "t_mono": time.monotonic(),
                "episode_id": self.local_recovery_episode_id,
                "frame_id": frame_id,
            }
        )

    def _candidate_age_ms(self, cand: LocalCandidate, now_capture_t: float) -> float:
        return 1000.0 * max(0.0, float(now_capture_t) - float(cand.capture_t))

    def _recency_weight(self, age_ms: float) -> float:
        return float(math.exp(-max(0.0, age_ms) / float(LOCAL_RECENCY_DECAY_MS)))

    def _prune_expired_candidates(self, now_capture_t: float) -> int:
        """Remove candidates older than LOCAL_MAX_CANDIDATE_AGE_MS. Returns expired count.

        Age limit <= 0 disables expiry (keep candidates until replaced / blacklisted).
        """
        max_age = float(LOCAL_MAX_CANDIDATE_AGE_MS)
        if max_age <= 0.0:
            return 0
        kept: List[LocalCandidate] = []
        expired = 0
        for c in self.local_candidates:
            age = self._candidate_age_ms(c, now_capture_t)
            if age > max_age:
                expired += 1
            else:
                kept.append(c)
        if expired:
            self.local_candidates = deque(kept, maxlen=LOCAL_CANDIDATE_BUFFER)
            self.local_expired_candidate_count += expired
            self._queue_local_event(
                {
                    "event": "local_candidates_expired",
                    "t_mono": time.monotonic(),
                    "episode_id": self.local_recovery_episode_id,
                    "expired_count": expired,
                    "now_capture_t": now_capture_t,
                }
            )
        return expired

    def _expire_pending_if_needed(self, now_capture_t: float) -> bool:
        """Expire pending candidate that is too old. Returns True if expired.

        LOCAL_MAX_PENDING_AGE_MS <= 0 disables expiry (keep validating the same candidate).
        """
        pending = self.local_pending
        if pending is None:
            self.local_pending_age_ms = None
            return False
        age = self._candidate_age_ms(pending, now_capture_t)
        self.local_pending_age_ms = age
        max_age = float(LOCAL_MAX_PENDING_AGE_MS)
        if max_age <= 0.0 or age <= max_age:
            return False
        self.local_pending = None
        self.local_pending_last_fid = -1
        self.local_validation_streak = 0
        self.local_acquisition_state = "SEARCHING"
        self._note_rejection("pending_candidate_expired", age, max_age)
        self._queue_local_event(
            {
                "event": "local_pending_expired",
                "t_mono": time.monotonic(),
                "episode_id": self.local_recovery_episode_id,
                "frame_id": pending.frame_id,
                "age_ms": age,
            }
        )
        return True

    def _set_selected_candidate_diag(
        self,
        cand: LocalCandidate,
        now_capture_t: float,
        *,
        quality: float,
        recency: float,
        final: float,
    ) -> None:
        age = self._candidate_age_ms(cand, now_capture_t)
        self.local_candidate_frame_id = cand.frame_id
        self.local_candidate_age_ms = age
        self.local_candidate_sharpness = cand.sharpness
        self.local_candidate_feature_count = cand.feature_count
        self.local_candidate_score = quality
        self.local_candidate_quality_score = quality
        self.local_candidate_recency_weight = recency
        self.local_candidate_final_score = final
        loss_t = self.local_loss_start_capture_t
        self.local_candidate_from_current_episode = bool(
            loss_t is not None and cand.capture_t >= float(loss_t) - 1e-9
        )
        self.local_pending_age_ms = age

    def _time_since_absolute_ms(self, capture_t: float) -> float:
        if self.last_absolute_capture_t is None:
            return float("inf")
        return 1000.0 * max(0.0, capture_t - self.last_absolute_capture_t)

    def _time_since_usable_visual_ms(self, capture_t: float) -> float:
        if self.last_usable_visual_capture_t is None:
            return float("inf")
        return 1000.0 * max(0.0, capture_t - self.last_usable_visual_capture_t)

    def _push_candidate(self, fid: int, capture_t: float, gray: np.ndarray) -> LocalCandidate:
        """Buffer a frame as a possible LOCAL reference. Does not overwrite selection diags."""
        sharp = image_sharpness(gray)
        n_feat = count_features(gray)
        score = score_reference_candidate(sharpness=sharp, feature_count=n_feat)
        cand = LocalCandidate(
            frame_id=fid,
            capture_t=capture_t,
            gray=gray.copy(),
            sharpness=sharp,
            feature_count=n_feat,
            score=score,
        )
        self.diag_candidates_evaluated += 1
        self._prune_expired_candidates(capture_t)
        if LOCAL_UNGATED_ACQUIRE:
            if fid not in self.local_failed_candidate_set:
                self.local_candidates.append(cand)
        elif sharp >= float(REF_SHARP_SECONDARY) and n_feat >= max(8, LOCAL_MIN_FEATURES // 2):
            # Buffer secondary-tier frames; reject only unusable blur (< secondary floor).
            if fid not in self.local_failed_candidate_set:
                self.local_candidates.append(cand)
        return cand

    def _best_local_candidate(
        self,
        *,
        exclude_id: int = -1,
        now_capture_t: float,
        allow_current_as_pending: bool = True,
        current_cand: Optional[LocalCandidate] = None,
    ) -> Tuple[Optional[LocalCandidate], str, Optional[float], Optional[float], float, float, float]:
        """Return (candidate, reject_reason, value, threshold, quality, recency, final).

        Prefers recent post-loss candidates. Never returns a failed or aged-out ID.
        Secondary-tier sharpness is allowed after absolute loss; preferred tier wins ties.
        """
        self._prune_expired_candidates(now_capture_t)
        best = None
        best_quality = 0.0
        best_recency = 0.0
        best_final = -1.0
        eligible = 0
        saw_old = False
        saw_pre_episode = False
        saw_failed = False
        saw_quality_fail = False
        quality_reject = ("no_eligible_candidate", None, None)
        loss_t = self.local_loss_start_capture_t
        # After absolute loss, secondary refs are acceptable; while absolute still
        # works, prefer preferred-tier only (local path usually runs after loss).
        allow_secondary = bool(self._tracking_struggle() or not self.linked_to_origin)

        def _consider(c: LocalCandidate) -> None:
            nonlocal best, best_quality, best_recency, best_final, eligible
            nonlocal saw_old, saw_pre_episode, saw_failed, saw_quality_fail, quality_reject
            if c.frame_id == exclude_id:
                return
            if c.frame_id in self.local_failed_candidate_set:
                saw_failed = True
                return
            age = self._candidate_age_ms(c, now_capture_t)
            max_age = float(LOCAL_MAX_CANDIDATE_AGE_MS)
            if max_age > 0.0 and age > max_age:
                saw_old = True
                return
            if (
                not LOCAL_UNGATED_ACQUIRE
                and loss_t is not None
                and c.capture_t < float(loss_t) - 1e-9
            ):
                saw_pre_episode = True
                return
            tier = sharpness_tier(c.sharpness)
            if not LOCAL_UNGATED_ACQUIRE:
                if tier == "reject":
                    saw_quality_fail = True
                    quality_reject = (
                        "insufficient_sharpness",
                        c.sharpness,
                        float(REF_SHARP_SECONDARY),
                    )
                    return
                if tier == "secondary" and not allow_secondary:
                    saw_quality_fail = True
                    quality_reject = (
                        "candidate_blur_preferred_required",
                        c.sharpness,
                        float(REF_SHARP_PREFERRED),
                    )
                    return
                if c.feature_count < LOCAL_MIN_FEATURES:
                    saw_quality_fail = True
                    quality_reject = (
                        "insufficient_features",
                        float(c.feature_count),
                        float(LOCAL_MIN_FEATURES),
                    )
                    return
            eligible += 1
            recency = self._recency_weight(age)
            # Relative-match evidence boosts selection but does not skip validation.
            rel_boost = 1.0 + 0.35 * min(1.5, float(getattr(c, "relative_support", 0.0) or 0.0))
            # Prefer sharper (preferred-tier) candidates when scores are close.
            tier_boost = 1.15 if tier == "preferred" else 1.0
            # Ungated: newest frame wins (recency dominates).
            final = (
                float(c.capture_t)
                if LOCAL_UNGATED_ACQUIRE
                else float(c.score) * recency * rel_boost * tier_boost
            )
            better = False
            if best is None:
                better = True
            elif final > best_final + 1e-9:
                better = True
            elif abs(final - best_final) <= 1e-9 and c.sharpness > best.sharpness + 1e-6:
                better = True
            elif abs(final - best_final) <= 1e-9 and abs(c.sharpness - best.sharpness) <= 1e-6 and c.capture_t > best.capture_t:
                better = True
            if better:
                best = c
                best_quality = float(c.score)
                best_recency = recency
                best_final = final

        for c in self.local_candidates:
            _consider(c)

        self.local_eligible_candidate_count = eligible

        if best is not None:
            self.reference_accept_or_reject_reason = (
                f"local_selected_{sharpness_tier(best.sharpness)}"
            )
            return best, "", None, None, best_quality, best_recency, best_final

        # No prior eligible candidate: optionally park the current frame as pending
        # for validation against a *subsequent* distinct frame (never against itself).
        pending_ok = (
            allow_current_as_pending
            and current_cand is not None
            and current_cand.frame_id == exclude_id
            and current_cand.frame_id not in self.local_failed_candidate_set
            and (
                LOCAL_UNGATED_ACQUIRE
                or current_cand.feature_count >= LOCAL_MIN_FEATURES
            )
        )
        if pending_ok:
            ctier = sharpness_tier(current_cand.sharpness)
            if LOCAL_UNGATED_ACQUIRE or ctier == "preferred" or (
                ctier == "secondary" and allow_secondary
            ):
                recency = 1.0
                self.reference_accept_or_reject_reason = f"local_pending_{ctier}"
                return (
                    current_cand,
                    "",
                    None,
                    None,
                    float(current_cand.score),
                    recency,
                    float(current_cand.score),
                )

        if saw_old and not saw_pre_episode and not saw_failed and not saw_quality_fail:
            return None, "candidate_too_old", float(LOCAL_MAX_CANDIDATE_AGE_MS), float(LOCAL_MAX_CANDIDATE_AGE_MS), 0.0, 0.0, 0.0
        if saw_pre_episode and not saw_failed and not saw_quality_fail:
            return None, "candidate_precedes_current_episode", None, None, 0.0, 0.0, 0.0
        if saw_failed and not saw_quality_fail:
            return None, "candidate_previously_failed", None, None, 0.0, 0.0, 0.0
        if saw_quality_fail:
            return None, quality_reject[0], quality_reject[1], quality_reject[2], 0.0, 0.0, 0.0
        if not self.local_candidates:
            return None, "no_recent_candidate", 0.0, 1.0, 0.0, 0.0, 0.0
        return None, "no_eligible_candidate", 0.0, 1.0, 0.0, 0.0, 0.0

    def _local_hit_ok(
        self,
        hit: Optional[Dict[str, Any]],
        *,
        require_full_xy: bool = True,
    ) -> Tuple[bool, str, Optional[float], Optional[float]]:
        if hit is None:
            return False, "matching_failed", None, None
        n = int(hit["n"])
        nmin = self._method_min_inliers(hit, LOCAL_MIN_INLIERS)
        if n < nmin:
            return False, "insufficient_inliers", float(n), float(nmin)
        method = str(hit.get("method") or "")
        # New references / acquisition still require a full xy lock.
        # Active local tracking may use clear per-axis hits for control.
        if require_full_xy and not self._hit_full_xy(hit):
            return False, "partial_axes_only", None, None
        cov = float(hit["coverage"])
        cov_floor = (
            0.02
            if method.startswith("gradient") or method.startswith("joint_gradient")
            else LOCAL_MIN_COVERAGE
        )
        if cov < cov_floor:
            return False, "insufficient_spatial_coverage", cov, cov_floor
        reproj = float(hit["reproj"])
        if reproj > LOCAL_MAX_REPROJ_PX:
            return False, "excessive_reprojection_error", reproj, LOCAL_MAX_REPROJ_PX
        theta = abs(float(np.degrees(hit["pose"].theta)))
        if theta > LOCAL_MAX_ABS_THETA_DEG:
            return False, "excessive_rotation", theta, LOCAL_MAX_ABS_THETA_DEG
        if hit.get("scale_available", True) and hit.get("scale_valid", True):
            scale_dev = abs(float(hit["s"]) - 1.0)
            if scale_dev > LOCAL_MAX_SCALE_DEV:
                return False, "excessive_scale_change", scale_dev, LOCAL_MAX_SCALE_DEV
        conf_floor = 0.20 if bool(hit.get("soft_overlap")) else 0.30
        if float(hit["conf_track"]) < conf_floor:
            return False, "matching_failed", float(hit["conf_track"]), conf_floor
        return True, "ok", None, None

    @staticmethod
    def _overlap_failure_immediate_replace(why: str) -> bool:
        """True when failure is an overlap reject (rekey on this frame, no 3-strike wait)."""
        return "joint_overlap" in str(why or "").lower()

    @staticmethod
    def _local_failure_counts_toward_replace(why: str) -> bool:
        """Hard local-ref replace for too-small overlap, direction disagreement, etc.

        Soft competitor/profile ambiguity (same-direction peaks, partial axes while
        tracking, low margin without opposing signs) keeps the current local ref.
        Overlap failures also rekey immediately (see _overlap_failure_immediate_replace).
        """
        w = str(why or "").lower()
        if not w:
            return False
        if "joint_overlap" in w:
            return True
        if "opposing_competitor" in w:
            return True
        # Soft: competitor/profile ambiguity and partial-axis tracking rejects.
        soft_tokens = (
            "partial_axes",
            "dx_profile_ambiguous",
            "dy_profile_ambiguous",
            "dx_margin",
            "dy_margin",
            "scale_peak_ambiguous",
            "scale_margin",
            "scale_translation_coupled",
            "scale_indistinguishable",
            "scale_boundary",
        )
        if any(tok in w for tok in soft_tokens):
            return False
        # Genuine match infrastructure failures still trigger reacquisition.
        return True

    def _record_validation_metrics(self, hit: Optional[Dict[str, Any]]) -> None:
        if hit is None:
            self.local_validation_inliers = None
            self.local_validation_inlier_ratio = None
            self.local_validation_reprojection_error = None
            self.local_validation_rotation = None
            self.local_validation_translation = None
            self.local_validation_scale = None
            return
        n = int(hit["n"])
        self.local_validation_inliers = n
        # Matcher does not expose gross feature count → leave ratio unevaluated.
        self.local_validation_inlier_ratio = None
        self.local_validation_reprojection_error = float(hit["reproj"])
        self.local_validation_rotation = float(np.degrees(hit["pose"].theta))
        self.local_validation_translation = float(max(abs(hit["x"]), abs(hit["y"])))
        # Translation-only ECC does not estimate scale — leave unset.
        self.local_validation_scale = (
            None if not hit.get("scale_available", True) else float(hit["s"])
        )

    def _compose_local_pose(self, hit_pose: SimilarityPose) -> SimilarityPose:
        """Express a match vs the current LOCAL ref in the linked LOCAL coordinate origin."""
        return self.local_pose_to_anchor.compose(hit_pose)

    def _set_local_seed(self, x: float, y: float, s: float, *, carry: bool) -> None:
        sx = float(x)
        sy = float(y)
        ss = float(s) if np.isfinite(float(s)) and float(s) > 1e-6 else 1.0
        self.local_seed_x = sx
        self.local_seed_y = sy
        self.local_seed_s = ss
        self.local_pose_to_anchor = SimilarityPose(sx, sy, ss, 0.0)
        self.carry_seed_active = bool(carry)

    def _remember_local_pub(self, x: float, y: float, s: float) -> None:
        self.last_local_pub_x = float(x)
        self.last_local_pub_y = float(y)
        self.last_local_pub_s = (
            float(s) if np.isfinite(float(s)) and float(s) > 1e-6 else 1.0
        )

    def _current_control_scale(self) -> float:
        """Latest published control scale (not a historical archived-ref scale)."""
        for raw in (
            self.last_local_pub_s,
            getattr(self.last_valid, "s", None) if self.last_valid is not None else None,
            self.local_seed_s,
        ):
            try:
                v = float(raw)
            except (TypeError, ValueError):
                continue
            if np.isfinite(v) and v > 1e-6:
                return float(v)
        return 1.0

    def _current_pose_for_archive(self) -> Tuple[float, float, float]:
        """Best estimate of published control pose at the moment of ref change."""
        pub_s = (
            float(self.last_local_pub_s)
            if np.isfinite(float(self.last_local_pub_s)) and float(self.last_local_pub_s) > 1e-6
            else 1.0
        )
        pub = (
            float(self.last_local_pub_x),
            float(self.last_local_pub_y),
            pub_s,
        )
        # Prefer sticky local publish when it has left identity (local seed/pub).
        if abs(pub[0]) > 1e-3 or abs(pub[1]) > 1e-3 or abs(pub[2] - 1.0) > 1e-3:
            return pub
        if self.last_valid is not None and bool(getattr(self.last_valid, "valid", True)):
            try:
                s = float(self.last_valid.s)
            except (TypeError, ValueError, AttributeError):
                s = float("nan")
            if not np.isfinite(s) or s <= 1e-6:
                s = 1.0
            return (float(self.last_valid.x), float(self.last_valid.y), float(s))
        return pub

    def _archive_outgoing_primary(self) -> None:
        """Push the active primary (local or absolute) into the last-5 rematch ring."""
        if (
            self.local_active
            and int(self.local_ref_id) >= 0
            and self.local_ref_gray is not None
        ):
            ax, ay, a_s = self._current_pose_for_archive()
            self._archive_local_ref(
                frame_id=int(self.local_ref_id),
                capture_t=float(self.local_ref_t),
                gray=self.local_ref_gray,
                x=ax,
                y=ay,
                s=a_s,
            )
            return
        if int(self.current_ref_id) >= 0 and self.current_ref_gray is not None:
            ax, ay, a_s = self._current_pose_for_archive()
            self._archive_local_ref(
                frame_id=int(self.current_ref_id),
                capture_t=float(self.current_ref_t),
                gray=self.current_ref_gray,
                x=ax,
                y=ay,
                s=a_s,
            )

    def _mint_current_frame_as_ref(
        self,
        *,
        gray: np.ndarray,
        frame_id: int,
        capture_t: float,
        pose_to_origin: Optional[SimilarityPose] = None,
        reason: str,
        as_absolute: bool = False,
    ) -> Tuple[float, float, float]:
        """Archive outgoing primary; install current frame as new ref with carry seed.

        Returns published (x, y, s) after the mint (identity relative to the new ref).
        """
        self._archive_outgoing_primary()
        self._clear_soft_candidate("cleared_for_current_frame_ref", count_reject=False)
        carry = self._pose_for_carry_seed()
        if carry is None:
            cs = float(self._control_scale_for_rekey_seed())
            carry = (0.0, 0.0, cs)
        cx, cy, cs = float(carry[0]), float(carry[1]), float(carry[2])
        if not np.isfinite(cs) or cs <= 1e-6:
            cs = 1.0
        if as_absolute:
            self.absolute_scale_seed = float(cs)
            pose = (
                pose_to_origin
                if pose_to_origin is not None
                else SimilarityPose(float(cx), float(cy), 1.0, 0.0)
            )
            self._set_primary_proven(
                gray=gray,
                frame_id=int(frame_id),
                capture_t=float(capture_t),
                pose_to_origin=pose,
                reason=reason,
                stash_backup=True,
                bump_soft_rekey=False,
                sharpness=float(image_sharpness(gray)),
            )
            self._reset_relative_scale_for_new_ref(gray, int(frame_id), float(capture_t))
            self.ref_change_reason = reason
            self._remember_local_pub(cx, cy, cs)
            return (cx, cy, cs)

        # Sticky local mint — same continuity as carry-seeded local acquire.
        was_local = bool(self.local_active and int(self.local_ref_id) >= 0)
        if was_local:
            self.local_previous_reference_id = int(self.local_ref_id)
            self.local_previous_ref_gray = (
                self.local_ref_gray.copy() if self.local_ref_gray is not None else None
            )
            self.local_previous_ref_t = float(self.local_ref_t)
            self.local_reference_generation += 1
        self._set_local_seed(cx, cy, cs, carry=True)
        self._remember_local_pub(cx, cy, cs)
        self.pending_carry_seed = None
        self.local_active = True
        self.stay_on_local = True
        self.local_ref_gray = gray.copy()
        self.local_ref_id = int(frame_id)
        self.local_ref_t = float(capture_t)
        self.local_ref_score = 1.0
        self.local_coordinate_reset = False
        self.local_tracking_state = LocalTrackingState.LOCAL_TRACKING.value
        self.local_acquisition_state = "TRACKING_LOCAL"
        self.local_consecutive_failures = 0
        self.local_last_success_fid = int(frame_id)
        self.local_last_success_capture_t = float(capture_t)
        self.local_replacement_reference_id = int(frame_id)
        self.local_replacement_linked_to_previous = bool(was_local)
        self.local_reacquisition_started = False
        self.local_reset_count += 1
        self.local_last_reset_t = time.monotonic()
        self.local_last_reset_capture_t = float(capture_t)
        self.diag_local_acquisitions += 1
        self._reset_relative_scale_for_new_ref(gray, int(frame_id), float(capture_t))
        self.ref_change_reason = reason
        self._queue_local_event(
            {
                "event": "current_frame_ref_minted",
                "t_mono": time.monotonic(),
                "frame_id": int(frame_id),
                "x": float(cx),
                "y": float(cy),
                "s": float(cs),
                "reason": reason,
                "as_absolute": False,
                "archived_count": len(self.archived_refs),
            }
        )
        return (cx, cy, cs)

    def _pose_for_carry_seed(self) -> Optional[Tuple[float, float, float]]:
        """Last published control pose to keep across a new LOCAL ref (abs→local or reacq)."""
        if self.pending_carry_seed is not None:
            return (
                float(self.pending_carry_seed[0]),
                float(self.pending_carry_seed[1]),
                float(self.pending_carry_seed[2]),
            )
        if self.last_valid is not None:
            try:
                x = float(self.last_valid.x)
                y = float(self.last_valid.y)
                s = float(self.last_valid.s)
                if np.isfinite(x) and np.isfinite(y) and np.isfinite(s) and s > 1e-6:
                    return (x, y, s)
            except (TypeError, ValueError, AttributeError):
                pass
        if self.archived_refs:
            last = self.archived_refs[-1]
            return (float(last.x), float(last.y), float(last.s))
        sx = float(self.last_local_pub_x)
        sy = float(self.last_local_pub_y)
        ss = (
            float(self.last_local_pub_s)
            if np.isfinite(float(self.last_local_pub_s)) and float(self.last_local_pub_s) > 1e-6
            else 1.0
        )
        if abs(sx) > 1e-3 or abs(sy) > 1e-3 or abs(ss - 1.0) > 1e-3:
            return (sx, sy, ss)
        return None

    def _archive_local_ref(
        self,
        *,
        frame_id: int,
        capture_t: float,
        gray: Optional[np.ndarray],
        x: float,
        y: float,
        s: float,
    ) -> None:
        if not self.allow_ref_archive:
            return
        if gray is None or int(frame_id) < 0:
            return
        # Avoid duplicate consecutive archives of the same id.
        if self.archived_refs and int(self.archived_refs[-1].frame_id) == int(frame_id):
            return
        arch_s = float(s) if np.isfinite(float(s)) and float(s) > 1e-6 else 1.0
        self.archived_refs.append(
            ArchivedRef(
                frame_id=int(frame_id),
                capture_t=float(capture_t),
                gray=gray.copy(),
                x=float(x),
                y=float(y),
                s=arch_s,
            )
        )
        # Do not clobber a stronger pending carry with an identity archive pose
        # (abs→local after local loss already parked the real seed).
        new_seed = (float(x), float(y), float(arch_s))
        identity_seed = (
            abs(new_seed[0]) <= 1e-3
            and abs(new_seed[1]) <= 1e-3
            and abs(new_seed[2] - 1.0) <= 1e-3
        )
        if self.pending_carry_seed is None or not identity_seed:
            self.pending_carry_seed = new_seed
        self._queue_local_event(
            {
                "event": "ref_archived",
                "t_mono": time.monotonic(),
                "frame_id": int(frame_id),
                "x": float(x),
                "y": float(y),
                "s": float(s),
                "archived_count": len(self.archived_refs),
            }
        )

    def _control_seed_s(self) -> float:
        """Absolute scale seed for LOCAL publish (carry continuity vs new-ref relative).

        hit.s / matcher._last_control_scale are *relative to the active ref*.
        Published Measurement.s must be seed × relative — never the relative alone
        after a carry-seeded rekey (20261218-111050: edge ~1.02 published as 1.018).
        """
        seed = float(self.local_seed_s)
        if not np.isfinite(seed) or seed <= 1e-6:
            seed = 1.0
        # Repair desync: carry still active but seed collapsed to identity while we
        # still have a non-identity published control scale.
        if (
            bool(self.carry_seed_active)
            and abs(seed - 1.0) <= 1e-6
        ):
            held_pub = float(self.last_local_pub_s)
            if np.isfinite(held_pub) and held_pub > 1e-6 and abs(held_pub - 1.0) > 0.02:
                seed = float(held_pub)
                self.local_seed_s = seed
                self.local_pose_to_anchor = SimilarityPose(
                    float(self.local_seed_x),
                    float(self.local_seed_y),
                    seed,
                    0.0,
                )
        return float(seed)

    def _local_xy_s_from_hit(self, hit: Dict[str, Any]) -> Tuple[float, float, float, float]:
        """Carry-seed additive publish: x=seed+dx, y=seed+dy, s=seed*s_rel.

        Returns (x, y, s, conf_s_scale_factor). Integrated ds scale uses hit.s when valid.
        When scale is unavailable, keep last published s — do not collapse to seed*1.0
        (decision #166: 1.079→0.994 with no scene change).
        """
        dx = float(hit.get("x", 0.0) or 0.0)
        dy = float(hit.get("y", 0.0) or 0.0)
        pose = hit.get("pose")
        if pose is not None:
            try:
                dx = float(pose.tx)
                dy = float(pose.ty)
            except Exception:
                pass
        s_rel = float(hit.get("s") or 1.0)
        if not np.isfinite(s_rel) or s_rel <= 1e-6:
            s_rel = 1.0
        seed_s = float(self._control_seed_s())
        x = float(self.local_seed_x) + dx
        y = float(self.local_seed_y) + dy
        s = float(seed_s) * s_rel
        edge_used = bool((hit.get("edge_normal_diag") or {}).get("edge_normal_used"))
        # Synthetic identity acquire: no scale observation yet — hold published s.
        conf_factor = 1.0 if edge_used else 0.5
        if hit.get("scale_valid") and hit.get("s") is not None:
            try:
                s = float(seed_s) * float(hit["s"])
            except (TypeError, ValueError):
                pass
        elif not hit.get("scale_available", True):
            held_pub = float(self.last_local_pub_s)
            if np.isfinite(held_pub) and held_pub > 1e-6:
                s = held_pub
            else:
                held = getattr(self.matcher, "_last_control_scale", None)
                try:
                    held_f = float(held) if held is not None else None
                except (TypeError, ValueError):
                    held_f = None
                if held_f is not None and np.isfinite(held_f) and held_f > 1e-6:
                    s = float(seed_s) * held_f
                else:
                    s = float(seed_s)
            conf_factor = 0.0
        # LK-sourced s only: rate-limit |Δs|/s to ±2%. Edge-normal owns its own gate.
        if not edge_used and conf_factor > 0.0:
            from edge_normal_async import clamp_lk_scale_step

            raw_s = float(s)
            s = float(clamp_lk_scale_step(self.last_local_pub_s, raw_s))
            if abs(s - raw_s) > 1e-9:
                diag = hit.get("lk_sim2_diag")
                if not isinstance(diag, dict):
                    diag = {}
                    hit["lk_sim2_diag"] = diag
                diag["lk_scale_step_raw"] = float(raw_s)
                diag["lk_scale_step_clamped"] = float(s)
        return x, y, s, conf_factor

    def _harvest_edge_scale_after_lk_fail(
        self,
        g: np.ndarray,
        fid: int,
        capture_t: float,
        *,
        base_hit: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """When LK-vs-ref fails, still submit/poll edge-normal and keep s live for pitch.

        Edge owns scale only — never clear LK/coast conf_x/conf_y. Roll/alt keep
        using coasted (or last) XY when those confs are >0.
        """
        if self.local_ref_gray is None or int(self.local_ref_id) < 0:
            return None
        if not bool(EDGE_NORMAL_SCALE_ENABLE):
            return None
        hit: Optional[Dict[str, Any]] = None
        if base_hit is not None:
            try:
                if (
                    bool(base_hit.get("scale_valid"))
                    and float(base_hit.get("conf_s") or 0.0) > 0.0
                ):
                    out = dict(base_hit)
                    # Keep whatever XY conf the LK/coast path already had.
                    meth = str(out.get("method") or "lk_sim2")
                    if "edge_scale_hold" not in meth:
                        out["method"] = meth + "+edge_scale_hold"
                    return out
            except (TypeError, ValueError):
                pass
            hit = dict(base_hit)
        # Preserve XY conf across the edge apply (edge must not clobber lateral).
        xy_conf_x = float(hit.get("conf_x") or 0.0) if hit is not None else 0.0
        xy_conf_y = float(hit.get("conf_y") or 0.0) if hit is not None else 0.0
        xy_dx_ok = bool(hit.get("dx_valid", True)) if hit is not None else False
        xy_dy_ok = bool(hit.get("dy_valid", True)) if hit is not None else False
        if hit is None:
            coasted = _coast_xy_from_last_hop(
                self.matcher,
                cur_gray=g,
                frame_id=fid,
                capture_t=capture_t,
                n_det=0,
            )
            if coasted is not None:
                hit = coasted
                xy_conf_x = float(hit.get("conf_x") or 0.0)
                xy_conf_y = float(hit.get("conf_y") or 0.0)
                xy_dx_ok = bool(hit.get("dx_valid", True))
                xy_dy_ok = bool(hit.get("dy_valid", True))
            else:
                # No XY evidence: hold last published XY via conf=0; edge may still
                # refresh s for pitch.
                held = getattr(self.matcher, "_last_control_scale", None)
                try:
                    held_f = float(held) if held is not None else 1.0
                except (TypeError, ValueError):
                    held_f = 1.0
                if not np.isfinite(held_f) or held_f <= 1e-6:
                    held_f = 1.0
                hit = {
                    "x": 0.0,
                    "y": 0.0,
                    "s": float(held_f),
                    "raw_s": float(held_f),
                    "n": 0,
                    "method": "edge_scale_hold",
                    "coverage": 0.0,
                    "reproj": 0.0,
                    "conf_x": 0.0,
                    "conf_y": 0.0,
                    "conf_s": 0.0,
                    "conf_track": 0.3,
                    "pose": SimilarityPose(0.0, 0.0, float(held_f), 0.0),
                    "scale_available": False,
                    "scale_valid": False,
                    "dx_valid": False,
                    "dy_valid": False,
                    "translation_valid": False,
                    "soft_overlap": False,
                    "edge_normal_diag": _empty_edge_normal_diag(),
                }
                xy_conf_x = xy_conf_y = 0.0
                xy_dx_ok = xy_dy_ok = False
        max_age_ms = 250.0
        try:
            import drone_config as _dc_en

            max_age_ms = float(
                getattr(_dc_en, "LK_SIM2_EDGE_ASYNC_MAX_AGE_MS", 250.0) or 250.0
            )
        except Exception:
            try:
                max_age_ms = float(
                    os.environ.get("WIFI8K_LK_SIM2_EDGE_ASYNC_MAX_AGE_MS", "250") or 250
                )
            except ValueError:
                max_age_ms = 250.0
        hit = _apply_async_edge_normal_scale(
            self.matcher,
            hit,
            self.local_ref_gray,
            g,
            frame_id=fid,
            ref_id=int(self.local_ref_id),
            capture_t=capture_t,
            max_age_ms=float(max_age_ms),
        )
        try:
            conf = float(hit.get("conf_s") or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        if not (bool(hit.get("scale_valid")) and conf > 0.0):
            return None
        # Restore LK/coast XY confidence — edge must not suppress roll/alt.
        hit["conf_x"] = float(xy_conf_x)
        hit["conf_y"] = float(xy_conf_y)
        hit["dx_valid"] = bool(xy_dx_ok)
        hit["dy_valid"] = bool(xy_dy_ok)
        meth = str(hit.get("method") or "edge_scale_hold")
        if "edge_scale_hold" not in meth:
            hit["method"] = meth + "+edge_scale_hold"
        return hit

    def _lk_oneshot_usable(self, res: Any) -> bool:
        if res is None or not bool(getattr(res, "ok", False)):
            return False
        n = int(getattr(res, "n_inliers", 0) or 0)
        return n >= 4

    def _try_archived_ref_rematch(
        self,
        g: np.ndarray,
        fid: int,
        capture_t: float,
        budget_deadline: float,
        cand_log: List[Dict[str, Any]],
        breakdown: Dict[str, float],
    ) -> Optional[Dict[str, Any]]:
        """Newest-first oneshot LK vs archived refs; on hit restore pose + sync edge s.

        Returns a rematch hit dict (ready for Measurement) or None.
        """
        if not ARCHIVED_REF_REMATCH_ENABLED:
            return None
        if not self.archived_refs:
            return None
        if self._freshness_deadline_exceeded(capture_t):
            return None
        from lk_sim2_estimator import estimate_lk_sim2
        from edge_normal_scale import estimate_edge_normal_scale, edge_normal_conf_s, edge_normal_diag_dict

        t0 = time.monotonic()
        probed = 0
        # Newest first.
        for arch in reversed(list(self.archived_refs)):
            if probed >= int(ARCHIVED_REF_PROBE_MAX_PER_FRAME):
                break
            if not self._budget_remaining(budget_deadline):
                break
            if self._freshness_deadline_exceeded(capture_t):
                break
            if int(arch.frame_id) == int(self.local_ref_id):
                continue
            if (
                not self.local_active
                and int(self.current_ref_id) >= 0
                and int(arch.frame_id) == int(self.current_ref_id)
            ):
                continue
            probed += 1
            res = estimate_lk_sim2(arch.gray, g)
            if not self._lk_oneshot_usable(res):
                cand_log.append(
                    {
                        "ref_id": int(arch.frame_id),
                        "method": "archive_lk_rematch",
                        "decision": f"lk_fail_n={getattr(res, 'n_inliers', 0)}",
                    }
                )
                continue
            dx = float(getattr(res, "ctrl_dx", res.dx))
            dy = float(getattr(res, "ctrl_dy", res.dy))
            # Sync edge-normal just for rematch scale (not on the probe gate).
            s_edge = 1.0
            edge_valid = False
            conf_s = 0.0
            edge_diag = _empty_edge_normal_diag()
            try:
                est = estimate_edge_normal_scale(
                    arch.gray,
                    g,
                    init_tx=float(dx),
                    init_ty=float(dy),
                    init_theta_deg=float(res.theta_deg) if bool(res.rotation_valid) else 0.0,
                    init_scale=1.0,
                )
                try:
                    edge_diag = edge_normal_diag_dict(est)
                except Exception:
                    edge_diag = _empty_edge_normal_diag()
                if est is not None and bool(getattr(est, "scale_valid", False)):
                    s_edge = float(est.scale)
                    edge_valid = True
                    try:
                        conf_s = float(edge_normal_conf_s(est))
                    except Exception:
                        conf_s = 0.7
                    edge_diag["edge_normal_used"] = 1
                    edge_diag["scale_source"] = "edge_normal_rematch"
                else:
                    edge_diag["edge_normal_used"] = 0
                    edge_diag["scale_source"] = "hold_s_loss"
                    edge_diag["edge_normal_rejection_reason"] = str(
                        getattr(est, "scale_rejection_reason", "") or "edge_normal_invalid"
                    )
            except Exception as exc:
                edge_diag["edge_normal_rejection_reason"] = f"rematch_edge_error:{exc}"
                edge_diag["edge_normal_used"] = 0

            x_out = float(arch.x) + dx
            y_out = float(arch.y) + dy
            # Scale continuity: keep the *current* published control s, then apply
            # rematch edge as a relative update. Never snap to historical arch.s
            # (20261218-110304 f240/f247: arch.s=1.15 while live s=0.891 → jump).
            #
            # Gate the relative step the same way as async edge. Edge vs a stale
            # archive (often seconds old) is a large absolute re-estimate, not a
            # one-frame hop — applying it yanked control s and tripped the 10%
            # abort (20261218-114020: rematch_s_edge≈0.90 → 1.007→0.887).
            cur_s = float(self._current_control_scale())
            s_edge_raw = float(s_edge) if edge_valid else float("nan")
            if edge_valid and not _edge_rel_step_ok(1.0, float(s_edge)):
                edge_diag["edge_normal_used"] = 0
                edge_diag["scale_source"] = "hold_rematch_rel_step"
                edge_diag["edge_normal_rejection_reason"] = (
                    f"rematch_rel_step={float(s_edge):.4f}>1±{float(EDGE_ASYNC_MAX_REL_STEP):.2f}"
                )
                edge_diag["rematch_s_edge_raw"] = f"{float(s_edge):.6f}"
                edge_valid = False
                conf_s = 0.0
                s_edge = 1.0
            s_out = float(cur_s) * float(s_edge) if edge_valid else float(cur_s)
            if not edge_valid:
                conf_s = 0.0

            # A was replaced by interim B; rematch restored A. Drop B (and any
            # newer archived interims) from the rematch candidate pool — do not
            # re-archive the displaced live interim.
            restored_id = int(arch.frame_id)
            displaced_id = -1
            if (
                self.local_active
                and int(self.local_ref_id) >= 0
                and int(self.local_ref_id) != restored_id
            ):
                displaced_id = int(self.local_ref_id)
            elif (
                (not self.local_active)
                and int(self.current_ref_id) >= 0
                and int(self.current_ref_id) != restored_id
            ):
                displaced_id = int(self.current_ref_id)
            purged_ids = [
                int(a.frame_id)
                for a in self.archived_refs
                if int(a.frame_id) > restored_id
            ]
            if displaced_id >= 0 and displaced_id not in purged_ids:
                purged_ids.append(int(displaced_id))
            drop_ids = {restored_id, *purged_ids}
            self.archived_refs = deque(
                [a for a in self.archived_refs if int(a.frame_id) not in drop_ids],
                maxlen=int(ARCHIVED_REF_MAX),
            )
            if purged_ids:
                self._queue_local_event(
                    {
                        "event": "displaced_refs_purged_on_rematch",
                        "t_mono": time.monotonic(),
                        "frame_id": int(fid),
                        "restored_ref_id": restored_id,
                        "purged_ref_ids": list(purged_ids),
                        "archived_count": len(self.archived_refs),
                    }
                )

            self.local_active = True
            self.stay_on_local = True
            self.local_ref_gray = arch.gray.copy()
            self.local_ref_id = int(arch.frame_id)
            self.local_ref_t = float(arch.capture_t)
            self.local_ref_score = 1.0
            # Seed absolute control s at the rematch publish value; relative hold = 1.
            self._set_local_seed(float(arch.x), float(arch.y), float(s_out), carry=True)
            self.local_coordinate_reset = False
            self.pending_carry_seed = None
            self.local_tracking_state = LocalTrackingState.LOCAL_TRACKING.value
            self.local_acquisition_state = "TRACKING_LOCAL"
            self.local_consecutive_failures = 0
            self.local_last_success_fid = int(fid)
            self.local_last_success_capture_t = float(capture_t)
            self.local_replacement_reference_id = int(arch.frame_id)
            self.local_replacement_linked_to_previous = True
            self.local_reacquisition_started = False
            self._reset_relative_scale_for_new_ref(
                arch.gray, int(arch.frame_id), float(arch.capture_t)
            )
            # Bridge tracker so next incremental hop starts from rematch translation.
            try:
                if self.lk_sim2 is not None:
                    h, w = g.shape[:2]
                    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
                    self.lk_sim2.bridge_absolute_xy(dx, dy, cx=cx, cy=cy, replace_ctrl=True)
                    self.lk_sim2.prev_gray = g.copy()
                    self.lk_sim2.prev_frame_id = int(fid)
                    self.lk_sim2.prev_capture_t = float(capture_t)
            except Exception:
                pass

            self.rematch_ref_id = int(arch.frame_id)
            self.rematch_dx = float(dx)
            self.rematch_dy = float(dy)
            # Keep raw edge in diagnostics even when the rel-step gate held s.
            self.rematch_s_edge = (
                float(s_edge_raw)
                if np.isfinite(float(s_edge_raw)) and float(s_edge_raw) > 1e-6
                else float("nan")
            )
            breakdown["archive_rematch_ms"] = breakdown.get("archive_rematch_ms", 0.0) + (
                1000.0 * (time.monotonic() - t0)
            )
            cand_log.append(
                {
                    "ref_id": int(arch.frame_id),
                    "method": "archive_lk_rematch",
                    "decision": "rematch_ok",
                    "dx": float(dx),
                    "dy": float(dy),
                    "s_edge": float(s_edge_raw)
                    if np.isfinite(float(s_edge_raw))
                    else None,
                    "s_edge_applied": bool(edge_valid),
                }
            )
            self._queue_local_event(
                {
                    "event": "archived_ref_rematch",
                    "t_mono": time.monotonic(),
                    "frame_id": int(fid),
                    "rematch_ref_id": int(arch.frame_id),
                    "dx": float(dx),
                    "dy": float(dy),
                    "s_edge": float(s_edge_raw)
                    if np.isfinite(float(s_edge_raw))
                    else None,
                    "s_edge_applied": bool(edge_valid),
                    "x": float(x_out),
                    "y": float(y_out),
                    "s": float(s_out),
                }
            )
            conf_track = float(
                np.clip(
                    0.35 * min(1.0, int(res.n_inliers) / 30.0)
                    + 0.35 * min(1.0, float(getattr(res, "inlier_ratio", 0.5) or 0.5))
                    + 0.30,
                    0.0,
                    1.0,
                )
            )
            return {
                "x": float(x_out),
                "y": float(y_out),
                "s": float(s_out),
                "n": int(res.n_inliers),
                "n_detected": int(getattr(res, "n_tracked", 0) or 0),
                "coverage": float(getattr(res, "inlier_ratio", 0.0) or 0.0),
                "reproj": float(res.median_reproj)
                if np.isfinite(float(res.median_reproj))
                else 0.0,
                "conf_x": float(res.conf_x) if bool(res.dx_valid) else 0.5,
                "conf_y": float(res.conf_y) if bool(res.dy_valid) else 0.5,
                "conf_s": float(conf_s),
                "conf_track": conf_track,
                "pose": SimilarityPose(float(x_out), float(y_out), float(s_out), 0.0),
                "method": "lk_sim2+archived_ref_rematch",
                "scale_available": True,
                "scale_valid": bool(edge_valid),
                "edge_normal_diag": edge_diag,
                "rematch": True,
                "rematch_ref_id": int(arch.frame_id),
            }
        breakdown["archive_rematch_ms"] = breakdown.get("archive_rematch_ms", 0.0) + (
            1000.0 * (time.monotonic() - t0)
        )
        return None

    def _try_link_to_previous_local(
        self,
        cand: LocalCandidate,
        budget_deadline: float,
        cand_log: Optional[List[Dict[str, Any]]] = None,
        breakdown: Optional[Dict[str, float]] = None,
    ) -> Tuple[bool, Optional[SimilarityPose]]:
        """Return (ok, T_prev←cand) when replacement links into the previous LOCAL frame."""
        if self.local_previous_ref_gray is None or self.local_previous_reference_id < 0:
            return False, None
        if int(cand.frame_id) == int(self.local_previous_reference_id):
            return False, None
        log = cand_log if cand_log is not None else []
        br = breakdown if breakdown is not None else {}
        hit, _a = self._try_match(
            self.local_previous_ref_gray,
            cand.gray,
            allow_wide=False,
            ref_id=self.local_previous_reference_id,
            method="local_link_prev_lk",
            budget_deadline=budget_deadline,
            cand_log=log,
            breakdown=br,
            breakdown_key="local_link_prev_ms",
        )
        ok, _why, _v, _t = self._local_hit_ok(hit)
        if not ok or hit is None:
            return False, None
        return True, hit["pose"]

    def _accept_local_reference(
        self,
        cand: LocalCandidate,
        frame_bgr: np.ndarray,
        validate_gray: np.ndarray,
        *,
        validate_capture_t: float,
        validate_fid: int,
        budget_deadline: float,
        cand_log: Optional[List[Dict[str, Any]]] = None,
        breakdown: Optional[Dict[str, float]] = None,
    ) -> bool:
        """Activate a validated LOCAL reference. Returns False if safety limits block activation."""
        ok_act, block = self._local_activation_allowed(now_capture_t=float(validate_capture_t))
        if not ok_act:
            self.local_replacement_block_reason = block
            self.local_acquisition_state = (
                "BLOCKED_BY_RESET_LIMIT" if block == "maximum_resets_reached" else "BLOCKED_BY_RESET_INTERVAL"
            )
            self.local_tracking_state = LocalTrackingState.LOCAL_VALIDATING.value
            self._queue_local_event(
                {
                    "event": "local_activation_blocked",
                    "t_mono": time.monotonic(),
                    "reason": block,
                    "candidate_id": int(cand.frame_id),
                    "cooldown_ms": self._local_reset_cooldown_remaining_ms(
                        now_capture_t=float(validate_capture_t)
                    ),
                    "reset_count": int(self.local_reset_count),
                }
            )
            return False

        was_reacq = bool(self.local_reacquisition_started)
        linked = False
        link_pose: Optional[SimilarityPose] = None
        if was_reacq:
            linked, link_pose = self._try_link_to_previous_local(
                cand, budget_deadline, cand_log=cand_log, breakdown=breakdown
            )
        self.local_replacement_linked_to_previous = bool(linked)
        # Archive the outgoing primary before installing this current-frame local ref.
        self._archive_outgoing_primary()
        # Carry-seed: keep control pose continuous across ANY new LOCAL ref (abs→local
        # and local→local). Never publish a synthetic (0,0,1) when we still have the
        # last absolute/local pose (decision #76 / frame 172 on 195955).
        carry = self._pose_for_carry_seed()
        if carry is not None:
            self._set_local_seed(carry[0], carry[1], carry[2], carry=True)
            # Lock published continuity before the first match/edge vs the new ref.
            self._remember_local_pub(carry[0], carry[1], carry[2])
            self.local_coordinate_reset = False
            self.pending_carry_seed = None
            if linked and link_pose is not None:
                # Optional link still recorded; published pose uses additive seed+hit.
                self.local_replacement_linked_to_previous = True
        elif linked and link_pose is not None:
            # T_origin←new = T_origin←prev ∘ T_prev←new  (supports chained linked replacements).
            self.local_pose_to_anchor = self.local_pose_to_anchor.compose(link_pose)
            sx, sy, ss = self.local_pose_to_anchor.as_xy_s()
            self._set_local_seed(sx, sy, ss, carry=False)
            self._remember_local_pub(sx, sy, ss)
            self.local_coordinate_reset = False
        else:
            # No prior pose available (pre-flight / cold start) → independent LOCAL origin.
            self._set_local_seed(0.0, 0.0, 1.0, carry=False)
            self._remember_local_pub(0.0, 0.0, 1.0)
            self.local_coordinate_reset = bool(was_reacq and not linked)
        self.local_active = True
        self.stay_on_local = True  # sticky: never return to absolute / old refs
        self.local_ref_gray = cand.gray.copy()
        self.local_ref_id = cand.frame_id
        self.local_ref_t = cand.capture_t  # reference age uses candidate capture time
        self.local_ref_score = cand.score
        self.local_reset_count += 1
        self.local_last_reset_t = time.monotonic()
        self.local_last_reset_capture_t = float(validate_capture_t)
        self.local_validation_streak = self._local_validate_required()
        self.local_pending = None
        self.local_pending_last_fid = -1
        self.local_rejection_reason = ""
        self.local_rejection_value = None
        self.local_rejection_threshold = None
        self.local_replacement_block_reason = ""
        self.local_replacement_reference_id = int(cand.frame_id)
        self.local_acquisition_state = "ACQUIRED"
        self.local_tracking_state = LocalTrackingState.LOCAL_TRACKING.value
        self.local_consecutive_failures = 0
        # Tracking-failure tolerance starts at the final validation frame, not candidate age.
        self.local_last_success_fid = int(validate_fid)
        self.local_last_success_capture_t = float(validate_capture_t)
        self.local_last_failure_fid = -1
        self.local_accept_generation = int(self.local_reference_generation)
        self.absolute_recovery_streak = 0
        self.diag_local_acquisitions += 1
        # Carry seed keeps absolute s; relative edge/LK state must restart at identity.
        self._reset_relative_scale_for_new_ref(
            cand.gray, int(cand.frame_id), float(cand.capture_t)
        )
        if was_reacq:
            self.local_reacquisition_success_count += 1
            self.local_reacquisition_started = False
        if self.diag_t_local_acquired is None:
            self.diag_t_local_acquired = time.monotonic()
        ref_img = (
            frame_bgr.copy()
            if frame_bgr.ndim == 3
            else cv2.cvtColor(cand.gray, cv2.COLOR_GRAY2BGR)
        )
        self._queue_local_ref_image(ref_img)
        if self.carry_seed_active:
            if was_reacq and linked:
                self.ref_change_reason = (
                    f"local_reference_reacquired_linked_carry_{cand.frame_id}"
                )
            elif was_reacq:
                self.ref_change_reason = (
                    f"local_reference_reacquired_carry_seed_{cand.frame_id}"
                )
            else:
                self.ref_change_reason = (
                    f"local_reference_acquired_carry_seed_{cand.frame_id}"
                )
            acquire_reason = "local_reference_acquired_carry_seed"
        elif was_reacq and linked:
            self.ref_change_reason = f"local_reference_reacquired_linked_{cand.frame_id}"
            acquire_reason = "local_reference_reacquired_linked"
        elif was_reacq:
            self.ref_change_reason = f"local_reference_reacquired_independent_{cand.frame_id}"
            acquire_reason = "local_reference_acquired"  # triggers controller coordinate reset
        else:
            self.ref_change_reason = f"local_reference_acquired_{cand.frame_id}"
            acquire_reason = "local_reference_acquired"
        # Diagnostic images for the acquisition episode (async-recorded by runtime).
        self._queue_diag_image(f"local_cand_f{cand.frame_id}_t{cand.capture_t:.2f}", cand.gray)
        self._queue_diag_image(f"local_validate_f{validate_fid}_t{validate_capture_t:.2f}", validate_gray)
        self._queue_local_event(
            {
                "event": "local_reference_acquired",
                "t_mono": time.monotonic(),
                "local_reference_id": cand.frame_id,
                "score": cand.score,
                "reset_count": self.local_reset_count,
                "reason": acquire_reason,
                "linked_to_previous": linked,
                "previous_local_id": int(self.local_previous_reference_id),
                "coordinate_reset": bool(self.local_coordinate_reset),
                "generation": int(self.local_reference_generation),
                "validate_frame_id": int(validate_fid),
                "validate_capture_t": float(validate_capture_t),
            }
        )
        return True

    def _validate_pending_against_frame(
        self,
        pending: LocalCandidate,
        g: np.ndarray,
        fid: int,
        capture_t: float,
        frame_bgr: np.ndarray,
        budget_deadline: float,
        cand_log: List[Dict[str, Any]],
        breakdown: Dict[str, float],
        *,
        immediate: bool,
    ) -> Tuple[Optional[Dict[str, Any]], int, str]:
        """Run one validation match of pending vs current frame.

        Returns (hit_or_none, match_attempts, status) where status is:
        ok | failed | budget_skip | need_distinct_frame
        """
        if pending.frame_id == fid or fid == self.local_pending_last_fid:
            self.local_acquisition_state = "VALIDATING"
            return None, 0, "need_distinct_frame"
        if self._budget_left_ms(budget_deadline) < MIN_LK_BUDGET_MS:
            self.local_acquisition_state = "BLOCKED_BY_BUDGET"
            self.local_skipped_due_to_budget = True
            self.diag_budget_skips += 1
            self._note_rejection(
                "insufficient_validation_budget",
                self._budget_left_ms(budget_deadline),
                float(MIN_LK_BUDGET_MS),
            )
            return None, 0, "budget_skip"

        self.local_acquisition_attempted = True
        self.local_validation_attempted = True
        self.local_immediate_validation = bool(immediate)
        self.local_acquisition_attempt_count += 1
        self.diag_local_acquire_attempts += 1
        self.diag_local_validation_executed += 1
        if self.diag_t_first_local_attempt is None:
            self.diag_t_first_local_attempt = time.monotonic()

        age = self._candidate_age_ms(pending, capture_t)
        recency = self._recency_weight(age)
        self._set_selected_candidate_diag(
            pending,
            capture_t,
            quality=float(pending.score),
            recency=recency,
            final=float(pending.score) * recency,
        )

        t_v0 = time.monotonic()
        hit, a = self._try_match(
            pending.gray,
            g,
            allow_wide=False,
            ref_id=pending.frame_id,
            method="local_validate_lk",
            budget_deadline=budget_deadline,
            cand_log=cand_log,
            breakdown=breakdown,
            breakdown_key="local_validate_ms",
        )
        self.local_validation_duration_ms = (
            (self.local_validation_duration_ms or 0.0) + 1000.0 * (time.monotonic() - t_v0)
        )
        self.local_pending_last_fid = fid
        self._record_validation_metrics(hit)
        if hit is not None:
            self.local_candidate_spatial_coverage = float(hit.get("coverage", float("nan")))

        if a == 0 and hit is None and (
            not self._budget_remaining(budget_deadline)
            or self._budget_left_ms(budget_deadline) < MIN_LK_BUDGET_MS
        ):
            # Budget skip — do NOT blacklist the candidate.
            self.local_acquisition_state = "BLOCKED_BY_BUDGET"
            self.local_skipped_due_to_budget = True
            self.diag_budget_skips += 1
            self.diag_local_validation_executed = max(0, self.diag_local_validation_executed - 1)
            self.local_acquisition_attempt_count = max(0, self.local_acquisition_attempt_count - 1)
            self.diag_local_acquire_attempts = max(0, self.diag_local_acquire_attempts - 1)
            self.local_acquisition_attempted = False
            self.local_validation_attempted = False
            self._note_rejection(
                "insufficient_validation_budget",
                self._budget_left_ms(budget_deadline),
                float(MIN_LK_BUDGET_MS),
            )
            return None, 0, "budget_skip"

        ok, why, val, thr = self._local_hit_ok(hit)
        if not ok:
            failed_id = pending.frame_id
            self.local_validation_streak = 0
            self.local_pending = None
            self.local_pending_last_fid = -1
            self.local_acquisition_state = "VALIDATION_FAILED"
            self._blacklist_failed_candidate(failed_id)
            self._note_rejection(
                "validation_streak_reset" if why == "ok" else why,
                val,
                thr,
            )
            self._queue_diag_image(f"local_valfail_f{fid}_t{capture_t:.2f}", g)
            return None, a, "failed"

        self.local_validation_streak += 1
        self.diag_max_validation_streak = max(
            self.diag_max_validation_streak, self.local_validation_streak
        )
        self.local_acquisition_state = "VALIDATING"
        required = self._local_validate_required()
        if self.local_validation_streak < required:
            self.local_rejection_reason = ""
            self.local_rejection_value = float(self.local_validation_streak)
            self.local_rejection_threshold = float(required)
            return hit, a, "ok"

        was_deadline = bool(self.force_immediate_local) or (
            "deadline" in (self.immediate_local_reason or "")
        )
        accepted = self._accept_local_reference(
            pending,
            frame_bgr,
            g,
            validate_capture_t=float(capture_t),
            validate_fid=int(fid),
            budget_deadline=budget_deadline,
            cand_log=cand_log,
            breakdown=breakdown,
        )
        if not accepted:
            # Streak/validation succeeded but activation blocked by safety reset limits.
            self.local_tracking_state = LocalTrackingState.LOCAL_VALIDATING.value
            return hit, a, "blocked_activation"
        if was_deadline:
            self.diag_deadline_local_acquisitions += 1
        self.force_immediate_local = False
        self.immediate_local_reason = ""
        if hit is not None:
            vis = g.copy()
            if vis.ndim == 2:
                vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
            cv2.putText(
                vis,
                f"LOCAL ok n={hit['n']} reproj={hit['reproj']:.1f}",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            self._queue_diag_image(f"local_inliers_f{fid}_t{capture_t:.2f}", vis)
        return hit, a, "ok"

    def _select_pending_candidate(
        self,
        fid: int,
        capture_t: float,
        current_cand: Optional[LocalCandidate],
    ) -> Tuple[Optional[LocalCandidate], bool]:
        """Select a pending LOCAL candidate. Returns (pending, is_current_seed)."""
        t_sel0 = time.monotonic()
        best, why, val, thr, quality, recency, final = self._best_local_candidate(
            exclude_id=fid,
            now_capture_t=capture_t,
            allow_current_as_pending=True,
            current_cand=current_cand,
        )
        self.local_candidate_selection_duration_ms = 1000.0 * (time.monotonic() - t_sel0)
        if best is None:
            self.local_acquisition_state = "SEARCHING"
            self._note_rejection(why or "no_eligible_candidate", val, thr)
            self._queue_local_event(
                {
                    "event": "local_candidate_rejected",
                    "t_mono": time.monotonic(),
                    "episode_id": self.local_recovery_episode_id,
                    "reason": why or "no_eligible_candidate",
                    "value": val,
                    "threshold": thr,
                }
            )
            return None, False

        is_current_seed = best.frame_id == fid
        self.local_pending = best
        self.local_validation_streak = 0
        # Seed pending against itself must wait for a later distinct frame.
        self.local_pending_last_fid = fid if is_current_seed else -1
        self._set_selected_candidate_diag(
            best, capture_t, quality=quality, recency=recency, final=final
        )
        self.local_candidate_spatial_coverage = None
        self.local_acquisition_state = "CANDIDATE_SELECTED"
        self.diag_candidates_selected += 1
        self.local_rejection_reason = ""
        self.local_rejection_value = None
        self.local_rejection_threshold = None
        self._queue_local_event(
            {
                "event": "local_candidate_selected",
                "t_mono": time.monotonic(),
                "episode_id": self.local_recovery_episode_id,
                "frame_id": best.frame_id,
                "age_ms": self.local_candidate_age_ms,
                "quality_score": quality,
                "recency_weight": recency,
                "final_score": final,
                "from_current_episode": self.local_candidate_from_current_episode,
                "current_seed": is_current_seed,
            }
        )
        return best, is_current_seed

    def _identity_local_acquire_hit(self) -> Dict[str, Any]:
        """Synthetic measurement for ungated acquire (new LOCAL origin at current frame).

        Scale is *relative identity* vs the new ref, not a fresh absolute observation.
        Leave scale_valid=False so conf_s stays 0 and the controller holds last_obs_s
        until a real edge result arrives (seed × edge_rel). Claiming scale_valid with
        s=1.0 made post-rekey relative edges look like absolute control scale
        (20261218-111050: 0.916→1.018).
        """
        return {
            "x": 0.0,
            "y": 0.0,
            "s": 1.0,
            "n": 0,
            "n_detected": 0,
            "coverage": 1.0,
            "reproj": 0.0,
            "conf_x": 1.0,
            "conf_y": 1.0,
            "conf_s": 0.0,
            "conf_track": 1.0,
            "pose": SimilarityPose(),
            "method": "local_ref_acquire",
            "scale_available": False,
            "scale_valid": False,
            "edge_normal_diag": {
                "scale_source": "identity_acquire_hold",
                "edge_normal_used": 0,
            },
        }

    def _try_advance_local_acquisition(
        self,
        g: np.ndarray,
        fid: int,
        capture_t: float,
        frame_bgr: np.ndarray,
        budget_deadline: float,
        cand_log: List[Dict[str, Any]],
        breakdown: Dict[str, float],
        current_cand: Optional[LocalCandidate] = None,
    ) -> Tuple[Optional[Dict[str, Any]], int]:
        """Select/validate LOCAL reference with age limits, exclusions, and immediate validate.

        Budget-skipped work is NOT counted as an executed validation attempt and does
        not blacklist candidates.
        """
        attempts = 0
        self.local_immediate_validation = False
        self.local_validation_attempted = False

        self._prune_expired_candidates(capture_t)
        self._expire_pending_if_needed(capture_t)

        # Hard gate: never activate a new LOCAL while pre-takeoff suppress is on.
        if not self.allow_local_acquisition:
            self.force_immediate_local = False
            self.local_acquisition_state = "SUPPRESSED_PRE_TAKEOFF"
            self._note_rejection("suppressed_pre_takeoff", None, None)
            return None, 0

        if not self._budget_remaining(budget_deadline):
            self.local_acquisition_state = "BLOCKED_BY_BUDGET"
            self.local_skipped_due_to_budget = True
            self.diag_budget_skips += 1
            self._note_rejection("insufficient_validation_budget", 0.0, float(LOCAL_RESERVED_BUDGET_MS))
            return None, 0

        # Reset limits block ACTIVATION only — still search/validate so diagnostics show
        # when a candidate would qualify but cannot become the active LOCAL origin yet.
        _ok_act, act_block = self._local_activation_allowed(now_capture_t=float(capture_t))
        if act_block:
            self.local_replacement_block_reason = act_block

        if LOCAL_UNGATED_ACQUIRE:
            # Take the current frame (else newest buffered) as LOCAL immediately.
            self.local_acquisition_attempted = True
            self.local_immediate_validation = True
            if self.diag_t_first_local_attempt is None:
                self.diag_t_first_local_attempt = time.monotonic()
            self.local_acquisition_attempt_count += 1
            self.diag_local_acquire_attempts += 1
            cand = None
            if (
                current_cand is not None
                and current_cand.frame_id not in self.local_failed_candidate_set
            ):
                cand = current_cand
                self.reference_accept_or_reject_reason = "local_ungated_current"
            if cand is None:
                cand, why, val, thr, quality, recency, final = self._best_local_candidate(
                    exclude_id=-1,
                    now_capture_t=capture_t,
                    allow_current_as_pending=True,
                    current_cand=current_cand,
                )
                if cand is None:
                    self._note_rejection(why or "no_eligible_candidate", val, thr)
                    return None, 0
                self._set_selected_candidate_diag(
                    cand, capture_t, quality=quality, recency=recency, final=final
                )
            else:
                self._set_selected_candidate_diag(
                    cand,
                    capture_t,
                    quality=float(cand.score),
                    recency=1.0,
                    final=float(cand.score),
                )
            if act_block:
                self.local_acquisition_state = (
                    "BLOCKED_BY_RESET_LIMIT"
                    if act_block == "maximum_resets_reached"
                    else "BLOCKED_BY_RESET_INTERVAL"
                )
                return None, 0
            accepted = self._accept_local_reference(
                cand,
                frame_bgr,
                g,
                validate_capture_t=float(capture_t),
                validate_fid=int(fid),
                budget_deadline=budget_deadline,
                cand_log=cand_log,
                breakdown=breakdown,
            )
            if not accepted:
                return None, 0
            self.force_immediate_local = False
            self.immediate_local_reason = ""
            self.local_pending = None
            self.local_pending_last_fid = -1
            return self._identity_local_acquire_hit(), 0

        tries = 0
        while tries < LOCAL_MAX_VALIDATE_TRIES_PER_FRAME:
            tries += 1
            newly_selected = False
            is_current_seed = False

            if self.local_pending is None:
                self.local_acquisition_attempted = True
                if self.diag_t_first_local_attempt is None:
                    self.diag_t_first_local_attempt = time.monotonic()
                pending, is_current_seed = self._select_pending_candidate(fid, capture_t, current_cand)
                newly_selected = True
                if pending is None:
                    return None, attempts
                if is_current_seed:
                    # Current frame seeded as pending — wait for a later distinct frame.
                    return None, attempts
            else:
                pending = self.local_pending
                age = self._candidate_age_ms(pending, capture_t)
                recency = self._recency_weight(age)
                self._set_selected_candidate_diag(
                    pending,
                    capture_t,
                    quality=float(pending.score),
                    recency=recency,
                    final=float(pending.score) * recency,
                )

            immediate = bool(newly_selected and pending.frame_id != fid)
            hit, a, status = self._validate_pending_against_frame(
                pending,
                g,
                fid,
                capture_t,
                frame_bgr,
                budget_deadline,
                cand_log,
                breakdown,
                immediate=immediate,
            )
            attempts += a
            if status == "need_distinct_frame":
                return None, attempts
            if status == "budget_skip":
                return None, attempts
            if status == "blocked_activation":
                return hit, attempts
            if status == "failed":
                # Try one additional eligible candidate in this iteration if budget remains.
                if tries < LOCAL_MAX_VALIDATE_TRIES_PER_FRAME and self._budget_left_ms(budget_deadline) >= MIN_LK_BUDGET_MS:
                    continue
                return None, attempts
            # ok
            if self.local_active and hit is not None:
                return hit, attempts
            return hit, attempts

        return None, attempts

    def _match_local_ref(
        self,
        g: np.ndarray,
        budget_deadline: float,
        cand_log: List[Dict[str, Any]],
        breakdown: Dict[str, float],
    ) -> Tuple[Optional[Dict[str, Any]], int]:
        if self.local_ref_gray is None:
            return None, 0
        return self._try_match(
            self.local_ref_gray,
            g,
            allow_wide=False,
            ref_id=self.local_ref_id,
            method="local_ref",
            budget_deadline=budget_deadline,
            cand_log=cand_log,
            breakdown=breakdown,
            breakdown_key="local_ref_ms",
        )

    def _annotate_local_fields(self, m: Measurement, capture_t: float, *, abs_ok: bool = False) -> None:
        m.local_reference_id = self.local_ref_id if self.local_active else -1
        m.local_reference_active = bool(self.local_active)
        m.local_reference_age_ms = (
            1000.0 * max(0.0, capture_t - self.local_ref_t) if self.local_active else 0.0
        )
        m.local_candidate_score = self.local_candidate_score
        m.local_validation_streak = int(self.local_validation_streak)
        m.local_rejection_reason = self.local_rejection_reason
        m.local_rejection_value = self.local_rejection_value
        m.local_rejection_threshold = self.local_rejection_threshold
        m.local_reset_count = int(self.local_reset_count)
        # Prefer wall-clock now so ages keep advancing even if capture_t is stale.
        now_mono = time.monotonic()
        m.time_since_absolute_ms = self._time_since_absolute_ms(now_mono)
        m.time_since_usable_visual_ms = self._time_since_usable_visual_ms(now_mono)
        m.absolute_recovery_attempts = int(self.absolute_recovery_attempts)
        m.absolute_recovery_success = bool(abs_ok)
        m.local_acquisition_attempted = bool(self.local_acquisition_attempted)
        m.local_acquisition_state = self.local_acquisition_state
        m.local_candidate_count = len(self.local_candidates)
        m.local_candidate_frame_id = int(self.local_candidate_frame_id)
        m.local_candidate_age_ms = self.local_candidate_age_ms
        m.local_candidate_sharpness = self.local_candidate_sharpness
        m.local_candidate_feature_count = self.local_candidate_feature_count
        m.local_candidate_spatial_coverage = self.local_candidate_spatial_coverage
        m.local_validation_inliers = self.local_validation_inliers
        m.local_validation_inlier_ratio = self.local_validation_inlier_ratio
        m.local_validation_reprojection_error = self.local_validation_reprojection_error
        m.local_validation_rotation = self.local_validation_rotation
        m.local_validation_translation = self.local_validation_translation
        m.local_validation_scale = self.local_validation_scale
        m.local_validation_required = self._local_validate_required()
        m.frame_processing_budget_ms = self.frame_processing_budget_ms
        m.absolute_matching_duration_ms = self.absolute_matching_duration_ms
        m.absolute_relocalization_duration_ms = self.absolute_relocalization_duration_ms
        m.local_candidate_selection_duration_ms = self.local_candidate_selection_duration_ms
        m.local_validation_duration_ms = self.local_validation_duration_ms
        m.budget_remaining_before_local_ms = self.budget_remaining_before_local_ms
        m.budget_remaining_after_local_ms = self.budget_remaining_after_local_ms
        m.local_skipped_due_to_budget = bool(self.local_skipped_due_to_budget)
        m.local_acquisition_attempt_count = int(self.local_acquisition_attempt_count)
        m.local_budget_allocated_ms = self.local_budget_allocated_ms
        m.local_budget_used_ms = self.local_budget_used_ms
        m.absolute_budget_allocated_ms = self.absolute_budget_allocated_ms
        m.absolute_budget_used_ms = self.absolute_budget_used_ms
        m.recovery_scheduling_mode = self.recovery_scheduling_mode
        m.absolute_skipped_due_to_budget = bool(self.absolute_skipped_due_to_budget)
        m.absolute_matching_attempted = bool(self.absolute_matching_attempted)
        m.absolute_matching_failed = bool(self.absolute_matching_failed)
        m.absolute_matching_skipped = bool(self.absolute_matching_skipped)
        m.wide_matching_skip_reason = str(self.wide_matching_skip_reason or "")
        m.budget_remaining_at_skip_ms = self.budget_remaining_at_skip_ms
        m.frame_budget_overrun_ms = self.frame_budget_overrun_ms
        m.local_processed_before_absolute = bool(self.local_processed_before_absolute)
        m.slowest_matching_operation = self.slowest_matching_operation
        m.slowest_matching_operation_ms = self.slowest_matching_operation_ms
        m.local_recovery_episode_id = int(self.local_recovery_episode_id)
        m.local_loss_start_time = self.local_loss_start_capture_t
        m.local_candidate_quality_score = self.local_candidate_quality_score
        m.local_candidate_recency_weight = self.local_candidate_recency_weight
        m.local_candidate_final_score = self.local_candidate_final_score
        m.local_eligible_candidate_count = int(self.local_eligible_candidate_count)
        m.local_expired_candidate_count = int(self.local_expired_candidate_count)
        m.local_failed_candidate_count = len(self.local_failed_candidate_set)
        m.local_candidate_from_current_episode = bool(self.local_candidate_from_current_episode)
        m.local_pending_age_ms = self.local_pending_age_ms
        m.local_validation_attempted = bool(self.local_validation_attempted)
        m.local_immediate_validation = bool(self.local_immediate_validation)
        m.local_tracking_state = str(self.local_tracking_state)
        m.local_reference_generation = int(self.local_reference_generation)
        m.local_consecutive_failures = int(self.local_consecutive_failures)
        if self.local_last_success_capture_t is not None:
            m.local_last_success_age_ms = 1000.0 * max(
                0.0, float(capture_t) - float(self.local_last_success_capture_t)
            )
        else:
            m.local_last_success_age_ms = None
        m.local_loss_reason = self.local_loss_reason
        m.local_loss_frame_id = int(self.local_loss_frame_id)
        m.local_reacquisition_started = bool(self.local_reacquisition_started)
        m.local_reacquisition_attempt_count = int(self.local_reacquisition_attempt_count)
        m.local_reacquisition_success_count = int(self.local_reacquisition_success_count)
        if self.local_reacquisition_started and self.local_reacquisition_start_capture_t is not None:
            m.local_reacquisition_duration_ms = 1000.0 * max(
                0.0, float(capture_t) - float(self.local_reacquisition_start_capture_t)
            )
        else:
            m.local_reacquisition_duration_ms = None
        m.local_previous_reference_id = int(self.local_previous_reference_id)
        m.local_replacement_reference_id = int(self.local_replacement_reference_id)
        m.local_replacement_linked_to_previous = bool(self.local_replacement_linked_to_previous)
        m.local_replacement_validation_streak = int(self.local_validation_streak) if (
            self.local_reacquisition_started or self.local_pending is not None
        ) else 0
        m.local_replacement_block_reason = self.local_replacement_block_reason
        m.local_reset_cooldown_remaining_ms = self._local_reset_cooldown_remaining_ms(
            now_capture_t=float(capture_t)
        )
        m.absolute_watchdog_remaining_ms = self._absolute_watchdog_remaining_ms(capture_t)
        m.local_coordinate_reset = bool(self.local_coordinate_reset)
        self.local_coordinate_reset = False  # one-shot for controller filter reset
        m.archived_ref_count = len(self.archived_refs)
        m.rematch_ref_id = int(self.rematch_ref_id)
        m.rematch_dx = (
            f"{float(self.rematch_dx):.3f}" if np.isfinite(float(self.rematch_dx)) else ""
        )
        m.rematch_dy = (
            f"{float(self.rematch_dy):.3f}" if np.isfinite(float(self.rematch_dy)) else ""
        )
        m.rematch_s_edge = (
            f"{float(self.rematch_s_edge):.4f}"
            if np.isfinite(float(self.rematch_s_edge))
            else ""
        )
        m.carry_seed_active = int(bool(self.carry_seed_active))
        # One-shot rematch diags (clear after annotate so later frames stay clean).
        self.rematch_ref_id = -1
        self.rematch_dx = float("nan")
        self.rematch_dy = float("nan")
        self.rematch_s_edge = float("nan")
        # Never report healthy LOCAL after loss.
        if not self.local_active and self.local_tracking_state == LocalTrackingState.LOCAL_TRACKING.value:
            self.local_tracking_state = LocalTrackingState.LOCAL_LOST.value
            m.local_tracking_state = self.local_tracking_state
        if m.pose_mode == PoseMode.LOCAL:
            m.local_x, m.local_y, m.local_scale = float(m.x), float(m.y), float(m.s)
        if self.local_active and self.local_acquisition_state in ("ACQUIRED", "VALIDATING", "CANDIDATE_SELECTED"):
            if self.local_acquisition_state == "ACQUIRED":
                self.local_acquisition_state = "TRACKING_LOCAL"
                m.local_acquisition_state = "TRACKING_LOCAL"
        # LOCAL matches use the same joint matcher; copy scale/axis diag onto CSV rows.
        self._annotate_joint_fields(m)

    def _reset_frame_local_diag(self) -> None:
        self.local_acquisition_attempted = False
        self.local_skipped_due_to_budget = False
        self.local_candidate_selection_duration_ms = None
        self.local_validation_duration_ms = None
        self.budget_remaining_before_local_ms = None
        self.budget_remaining_after_local_ms = None
        self.absolute_matching_duration_ms = None
        self.absolute_relocalization_duration_ms = None
        self.local_validation_inliers = None
        self.local_validation_inlier_ratio = None
        self.local_validation_reprojection_error = None
        self.local_validation_rotation = None
        self.local_validation_translation = None
        self.local_validation_scale = None
        self.local_budget_allocated_ms = None
        self.local_budget_used_ms = None
        self.absolute_budget_allocated_ms = None
        self.absolute_budget_used_ms = None
        self.recovery_scheduling_mode = "NORMAL"
        self.absolute_skipped_due_to_budget = False
        self.absolute_matching_attempted = False
        self.absolute_matching_failed = False
        self.absolute_matching_skipped = False
        self.wide_matching_skip_reason = ""
        self.budget_remaining_at_skip_ms = None
        self.frame_budget_overrun_ms = None
        self.local_processed_before_absolute = False
        self.slowest_matching_operation = ""
        self.slowest_matching_operation_ms = None
        self.local_validation_attempted = False
        self.local_immediate_validation = False
        # Per-frame expired count is cumulative within the episode; expose running total.
        # eligible/failed counts are refreshed during selection.

    def _record_slowest_match(self, breakdown: Dict[str, float]) -> None:
        skip = {"total_ms", "budget_left_ms"}
        best_k = ""
        best_v = -1.0
        for k, v in breakdown.items():
            if k in skip or not str(k).endswith("_ms"):
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv > best_v:
                best_v = fv
                best_k = str(k)
        self.slowest_matching_operation = best_k
        self.slowest_matching_operation_ms = None if best_v < 0 else best_v

    def _finalize_frame_budget(self, t_proc0: float, budget_ms: float) -> None:
        used = 1000.0 * max(0.0, time.monotonic() - t_proc0)
        overrun = used - float(budget_ms)
        self.frame_budget_overrun_ms = overrun if overrun > 0.0 else 0.0

    def _process_frame_locked(self, frame: np.ndarray, capture_t: float) -> TrackerSnapshot:
        t_proc0 = time.monotonic()
        self._reset_frame_local_diag()
        abs_lost_ms = self._time_since_absolute_ms(t_proc0)
        # Detect absolute→lost edge for summary (diagnostics only).
        if self.diag_was_absolute and abs_lost_ms > 1.0:
            self.diag_abs_loss_count += 1
            self.diag_was_absolute = False
            self.diag_t_abs_loss = t_proc0
            self.diag_t_first_local_attempt = None
            self.diag_t_local_acquired = None
            loss_t = (
                float(self.last_absolute_capture_t)
                if self.last_absolute_capture_t is not None
                else float(t_proc0) - abs_lost_ms / 1000.0
            )
            self._start_recovery_episode(loss_t)
        # Seek an independent local ref only when absolute is struggling / LOST
        # (delay=0 must not hunt local during healthy absolute tracking).
        # Pre-takeoff (arming/post-arm): never switch to LOCAL — absolute must stay sticky.
        if not self.allow_local_acquisition:
            self.force_immediate_local = False
            if not self.local_active:
                self.local_acquisition_state = "SUPPRESSED_PRE_TAKEOFF"
                self.recovery_scheduling_mode = "ABSOLUTE_ONLY"
        abs_struggle = (
            self._absolute_is_lost()
            or self.state == TrackingState.DEGRADED
            or int(self.consecutive_failures) > 0
            or not self.linked_to_origin
        )
        seeking_local = bool(self.allow_local_acquisition) and (not self.local_active) and (
            self.force_immediate_local
            or self.local_reacquisition_started
            or self._absolute_is_lost()
            or (
                abs_struggle
                and abs_lost_ms >= 1000.0 * LOCAL_ACQUIRE_DELAY_S
            )
        )
        if self.local_active:
            if self.local_tracking_state not in (
                LocalTrackingState.LOCAL_DEGRADED.value,
                LocalTrackingState.LOCAL_LOST.value,
            ):
                self.local_acquisition_state = "TRACKING_LOCAL"
                self.local_tracking_state = LocalTrackingState.LOCAL_TRACKING.value
                self.local_rejection_reason = ""
            self.recovery_scheduling_mode = "LOCAL_TRACK"
        elif (
            abs_struggle
            and (not self.force_immediate_local)
            and (not self.local_reacquisition_started)
            and abs_lost_ms < 1000.0 * LOCAL_ACQUIRE_DELAY_S
            and abs_lost_ms < float("inf")
        ):
            self.local_acquisition_state = "WAITING_FOR_DELAY"
            self.recovery_scheduling_mode = "NORMAL"
            self._note_rejection(
                "insufficient_time_since_absolute_loss",
                abs_lost_ms,
                1000.0 * LOCAL_ACQUIRE_DELAY_S,
                count=False,
            )
        elif seeking_local and self.local_acquisition_state in ("NOT_NEEDED", "WAITING_FOR_DELAY", "LOCAL_LOST"):
            self.local_acquisition_state = "SEARCHING"
            self.recovery_scheduling_mode = "RECOVERY_LOCAL_FIRST"
        elif seeking_local:
            self.recovery_scheduling_mode = "RECOVERY_LOCAL_FIRST"
        elif abs_lost_ms == float("inf") and not self.local_active:
            # Never had absolute after start — still allow state to progress once delay from origin.
            self.recovery_scheduling_mode = "NORMAL"
        else:
            self.recovery_scheduling_mode = "NORMAL"
        if seeking_local and not self.local_recovery_active:
            if self.last_absolute_capture_t is not None:
                loss_t = float(self.last_absolute_capture_t)
            elif abs_lost_ms < float("inf"):
                loss_t = float(capture_t) - abs_lost_ms / 1000.0
            else:
                loss_t = float(capture_t)
            self._start_recovery_episode(loss_t)
        # Budgets: healthy tracking uses match_budget_ms; recovery reserves LOCAL time first.
        if self.local_active:
            budget_ms = float(LOCAL_MATCH_BUDGET_MS)
        elif seeking_local:
            budget_ms = float(RECOVERY_TOTAL_BUDGET_MS)
        else:
            budget_ms = float(self.match_budget_ms)
        self.frame_processing_budget_ms = float(budget_ms)
        budget_deadline = (
            float("inf")
            if self.offline_ignore_match_budget
            else t_proc0 + budget_ms / 1000.0
        )
        # Absolute sub-deadline (may be tightened further in recovery after LOCAL runs).
        abs_deadline = budget_deadline
        local_first_done = False
        self._meas_i += 1
        mid = self._meas_i
        if self._camera_id_hint is not None:
            fid = int(self._camera_id_hint)
            self._frame_i = max(self._frame_i, fid)
        else:
            self._frame_i += 1
            fid = self._frame_i
        g = _gray(frame)
        self.ref_change_reason = ""
        self.candidate_promotion_reason = ""
        attempts = 0
        breakdown: Dict[str, float] = {}
        cand_log: List[Dict[str, Any]] = []
        budget_exhausted = False
        abs_recovery_success = False
        wide_matching_attempted = False
        wide_matching_skipped = False
        wide_matching_duration_ms: Optional[float] = None
        buffered_validation_frames_used = 0
        queue_age_ms = self._capture_age_ms(capture_t, t_proc0)
        deadline_exceeded = False
        immediate_reason = self.immediate_local_reason if self.force_immediate_local else ""
        self._expire_soft_candidate_if_needed(capture_t)
        self.history_match_used = False
        self.history_promotion_attempted = False
        self.history_promotion_blocked = False
        self.history_promotion_block_reason = ""
        self.measurement_reference_status = ""
        # Stash for joint matcher diagnostics (warm-start / frame age / queue wait).
        self._joint_frame_capture_t = float(capture_t)
        self._joint_frame_queue_age_ms = float(queue_age_ms)

        # Fill quality on the matching camera-buffer entry (submitted earlier, no match yet).
        self._fill_camera_buffer_quality(g, capture_t, frame_id=fid)
        self.camera_buffer.note_processed()

        # If already past the hard freshness deadline (queueing), discard for control
        # and force immediate LOCAL on subsequent frames — prefer fresh pixels.
        if self._freshness_deadline_exceeded(capture_t, t_proc0):
            deadline_exceeded = True
            self.vision_deadline_exceeded_count += 1
            self.stale_result_discarded_count += 1
            self._trigger_immediate_local(
                "vision_deadline_exceeded_on_start",
                float(self.last_absolute_capture_t)
                if self.last_absolute_capture_t is not None
                else float(capture_t),
            )
            m = Measurement(
                valid=False,
                capture_t=capture_t,
                process_start=t_proc0,
                process_end=time.monotonic(),
                frame_id=fid,
                measurement_id=mid,
                reason="vision_deadline_exceeded",
                tracking_state=self.state,
                pose_mode=PoseMode.UNKNOWN,
                candidate_log=cand_log,
                vision_deadline_exceeded=True,
                stale_result_discarded=True,
                immediate_local_recovery_triggered=True,
                immediate_local_recovery_reason="vision_deadline_exceeded_on_start",
            )
            self._annotate_freshness_fields(
                m,
                capture_t=capture_t,
                queue_age_ms=queue_age_ms,
                wide_attempted=False,
                wide_skipped=True,
                wide_ms=None,
                buffered_validation_frames_used=0,
                deadline_exceeded=True,
                stale_discarded=True,
                immediate_triggered=True,
                immediate_reason="vision_deadline_exceeded_on_start",
            )
            current_cand = self._push_candidate(fid, capture_t, g)
            self._annotate_local_fields(m, capture_t)
            return self._snap(m)

        # Always score recent frames for possible independent local reference.
        current_cand = self._push_candidate(fid, capture_t, g)
        # Also seed LOCAL buffer from recent camera frames (post-loss / deadline).
        if seeking_local or self.force_immediate_local:
            self._seed_candidates_from_camera_buffer(capture_t, exclude_id=fid)

        if not self.origin_ok or self.current_ref_gray is None:
            self._set_state(TrackingState.WAITING_FOR_REFERENCE, "no_origin")
            m = Measurement(
                valid=False,
                capture_t=capture_t,
                process_start=t_proc0,
                process_end=time.monotonic(),
                frame_id=fid,
                measurement_id=mid,
                reason="no_reference",
                tracking_state=self.state,
                pose_mode=PoseMode.UNKNOWN,
                candidate_log=cand_log,
            )
            return self._snap(m)

        # --- 0) Active LOCAL reference: stay on it (never rematch an older absolute ref) ---
        if self.local_active and self.local_ref_gray is not None:
            hit_l, a_l = self._match_local_ref(g, budget_deadline, cand_log, breakdown)
            attempts += a_l
            # After current-ref LK: probe archived post-takeoff refs (newest first).
            rematch_hit = self._try_archived_ref_rematch(
                g, fid, capture_t, budget_deadline, cand_log, breakdown
            )
            if rematch_hit is not None:
                self._note_local_match_success(fid, capture_t)
                self.consecutive_failures = 0
                self.last_usable_visual_capture_t = capture_t
                self._set_state(TrackingState.DEGRADED, "archived_ref_rematch")
                self._remember_edge_diag_from_hit(rematch_hit)
                x_out = float(rematch_hit["x"])
                y_out = float(rematch_hit["y"])
                s_out = float(rematch_hit["s"])
                self._remember_local_pub(x_out, y_out, s_out)
                t_proc1 = time.monotonic()
                breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
                self._record_slowest_match(breakdown)
                self._finalize_frame_budget(t_proc0, budget_ms)
                m = Measurement(
                    valid=True,
                    x=x_out,
                    y=y_out,
                    s=s_out,
                    n=int(rematch_hit["n"]),
                    capture_t=capture_t,
                    process_start=t_proc0,
                    process_end=t_proc1,
                    frame_id=fid,
                    measurement_id=mid,
                    reference_id=int(self.local_ref_id),
                    reference_age_ms=1000.0 * max(0.0, capture_t - float(self.local_ref_t)),
                    match_method=str(rematch_hit.get("method") or "archived_ref_rematch"),
                    inlier_count=int(rematch_hit["n"]),
                    n_detected=int(rematch_hit.get("n_detected") or 0),
                    spatial_coverage=float(rematch_hit.get("coverage") or 0.0),
                    reprojection_error=float(rematch_hit.get("reproj") or 0.0),
                    conf_x=float(rematch_hit["conf_x"]),
                    conf_y=float(rematch_hit["conf_y"]),
                    conf_s=float(rematch_hit["conf_s"]),
                    conf_track=float(rematch_hit["conf_track"]),
                    absolute_to_origin=False,
                    pose_mode=PoseMode.LOCAL,
                    reason="archived_ref_rematch",
                    tracking_state=self.state,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    candidate_log=cand_log,
                    selected_ref_id=int(self.local_ref_id),
                )
                self.last_valid = m
                self.last_valid_t = capture_t
                self._annotate_local_fields(m, capture_t)
                self._annotate_reference_roles(m, capture_t)
                self.history.append(
                    FrameRecord(
                        frame_id=fid,
                        capture_t=capture_t,
                        gray=g.copy(),
                        pose_from_origin=None,
                        linked_to_origin=False,
                        sharpness=image_sharpness(g),
                        feature_count=int(rematch_hit["n"]),
                        score=float(current_cand.score),
                    )
                )
                return self._snap(m)
            # Tracking may use clear per-axis hits; acquisition still requires full xy.
            ok_l, why_l, _val_l, _thr_l = self._local_hit_ok(
                hit_l, require_full_xy=False
            )
            # Optional absolute recovery is off by default: clearing local to restore
            # origin/current_ref is exactly the "reverted to old reference" failure mode.
            if LOCAL_ALLOW_ABSOLUTE_RECOVERY:
                do_abs = (
                    time.monotonic() - self.last_abs_recovery_attempt_t
                ) >= LOCAL_ABS_RECOVERY_INTERVAL_S
                if do_abs and self._budget_remaining(budget_deadline):
                    self.last_abs_recovery_attempt_t = time.monotonic()
                    self.absolute_recovery_attempts += 1
                    abs_deadline = min(
                        budget_deadline,
                        time.monotonic() + LOCAL_ABS_RELOC_BUDGET_MS / 1000.0,
                    )
                    hit_a, method_a, relative_only_a, a_a, sel_a, pose_base_a = self._relocalize(
                        g, abs_deadline, cand_log, breakdown
                    )
                    attempts += a_a
                    if hit_a is not None and not relative_only_a:
                        ok_q, _why = self._absolute_quality_ok(
                            hit_a, self.chain_uncertainty
                        )
                        if ok_q:
                            self.absolute_recovery_streak += 1
                        else:
                            self.absolute_recovery_streak = 0
                        if self.absolute_recovery_streak >= LOCAL_ABS_RECOVERY_STREAK and ok_q:
                            composed = pose_base_a.compose(hit_a["pose"])
                            self.linked_to_origin = True
                            self.current_ref_linked = True
                            self.pose_to_origin = pose_base_a
                            self.current_ref_gray = (
                                self.origin_gray.copy()
                                if sel_a == self.origin_id and self.origin_gray is not None
                                else self.current_ref_gray
                            )
                            self._clear_local_reference(reason="absolute_recovered")
                            self._end_recovery_episode(reason="absolute_recovered_from_local")
                            abs_recovery_success = True
                            self.last_absolute_capture_t = capture_t
                            self.last_usable_visual_capture_t = capture_t
                            self.consecutive_failures = 0
                            self._set_state(TrackingState.TRACKING, "absolute_recovered_from_local")
                            x_out, y_out, s_out = composed.as_xy_s()
                            t_proc1 = time.monotonic()
                            breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
                            m = Measurement(
                                valid=True,
                                x=float(x_out),
                                y=float(y_out),
                                s=float(s_out),
                                n=int(hit_a["n"]),
                                capture_t=capture_t,
                                process_start=t_proc0,
                                process_end=t_proc1,
                                frame_id=fid,
                                measurement_id=mid,
                                reference_id=sel_a,
                                match_method=f"abs_recovery+{method_a}",
                                inlier_count=int(hit_a["n"]),
                                n_detected=int(hit_a.get("n_detected") or 0),
                                spatial_coverage=float(hit_a["coverage"]),
                                reprojection_error=float(hit_a["reproj"]),
                                conf_x=float(hit_a["conf_x"]),
                                conf_y=float(hit_a["conf_y"]),
                                conf_s=float(hit_a["conf_s"]),
                                conf_track=float(hit_a["conf_track"]),
                                absolute_to_origin=True,
                                pose_mode=PoseMode.ABSOLUTE,
                                reason="absolute_recovered_from_local",
                                tracking_state=self.state,
                                match_attempts=attempts,
                                latency_breakdown_ms=breakdown,
                                theta_rad=float(hit_a["pose"].theta),
                                theta_deg=float(np.degrees(hit_a["pose"].theta)),
                                chain_depth=self.chain_depth,
                                chain_uncertainty=self.chain_uncertainty,
                                candidate_log=cand_log,
                                selected_ref_id=sel_a,
                            )
                            self._annotate_local_fields(m, capture_t, abs_ok=True)
                            self.last_valid = m
                            self.last_valid_t = capture_t
                            self.history.append(
                                FrameRecord(
                                    frame_id=fid,
                                    capture_t=capture_t,
                                    gray=g.copy(),
                                    pose_from_origin=composed,
                                    linked_to_origin=True,
                                    sharpness=float(current_cand.sharpness),
                                    feature_count=int(hit_a["n"]),
                                    score=float(current_cand.score),
                                )
                            )
                            return self._snap(m)
                    else:
                        self.absolute_recovery_streak = 0

            if ok_l and hit_l is not None:
                # Rematch already probed above. Real scale loss → mint current frame.
                if hit_needs_scale_rekey(hit_l):
                    cx, cy, cs = self._mint_current_frame_as_ref(
                        gray=g,
                        frame_id=fid,
                        capture_t=capture_t,
                        reason=f"current_frame_ref_scale_loss_{fid}",
                        as_absolute=False,
                    )
                    self._note_local_match_success(fid, capture_t)
                    self.consecutive_failures = 0
                    self.last_usable_visual_capture_t = capture_t
                    self._set_state(TrackingState.DEGRADED, "current_frame_ref_scale_loss")
                    t_proc1 = time.monotonic()
                    breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
                    self._record_slowest_match(breakdown)
                    self._finalize_frame_budget(t_proc0, budget_ms)
                    m = Measurement(
                        valid=True,
                        x=float(cx),
                        y=float(cy),
                        s=float(cs),
                        n=int(hit_l.get("n") or 0),
                        capture_t=capture_t,
                        process_start=t_proc0,
                        process_end=t_proc1,
                        frame_id=fid,
                        measurement_id=mid,
                        reference_id=int(self.local_ref_id),
                        reference_age_ms=0.0,
                        match_method="current_frame_ref_scale_loss",
                        inlier_count=int(hit_l.get("n") or 0),
                        conf_x=float(hit_l.get("conf_x") or 0.5),
                        conf_y=float(hit_l.get("conf_y") or 0.5),
                        conf_s=0.0,
                        conf_track=float(hit_l.get("conf_track") or 0.5),
                        absolute_to_origin=False,
                        pose_mode=PoseMode.LOCAL,
                        reason="current_frame_ref_scale_loss",
                        tracking_state=self.state,
                        match_attempts=attempts,
                        latency_breakdown_ms=breakdown,
                        candidate_log=cand_log,
                        selected_ref_id=int(self.local_ref_id),
                    )
                    m.reference_change_reason = self.ref_change_reason
                    self.last_valid = m
                    self.last_valid_t = capture_t
                    self._annotate_local_fields(m, capture_t)
                    self._annotate_reference_roles(m, capture_t)
                    self.history.append(
                        FrameRecord(
                            frame_id=fid,
                            capture_t=capture_t,
                            gray=g.copy(),
                            pose_from_origin=None,
                            linked_to_origin=False,
                            sharpness=image_sharpness(g),
                            feature_count=int(hit_l.get("n") or 0),
                            score=float(current_cand.score),
                        )
                    )
                    return self._snap(m)
                # Soft-overlap rekey is joint-only (hit.soft_overlap). Do NOT treat
                # LK spatial hull coverage as joint overlap — that falsely rekeys
                # every frame after a fresh local ref (20261218-123013 f173+).
                soft_overlap = bool(hit_l.get("soft_overlap"))
                cov_l = float(hit_l.get("coverage") or 0.0)
                self._note_local_match_success(fid, capture_t)
                self.consecutive_failures = 0
                self.last_usable_visual_capture_t = capture_t
                self._set_state(TrackingState.DEGRADED, "local_tracking")
                self._remember_edge_diag_from_hit(hit_l)
                # Carry-seed additive: x=seed+dx, y=seed+dy, s=seed*s_rel (edge owns s when valid).
                x_out, y_out, s_out, conf_s_factor = self._local_xy_s_from_hit(hit_l)
                self._remember_local_pub(x_out, y_out, s_out)
                conf_s_out = float(hit_l["conf_s"]) * float(conf_s_factor)
                t_proc1 = time.monotonic()
                breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
                self.local_budget_used_ms = breakdown.get("local_ref_ms")
                self.local_budget_allocated_ms = float(LOCAL_MATCH_BUDGET_MS)
                self._record_slowest_match(breakdown)
                self._finalize_frame_budget(t_proc0, budget_ms)
                # Soft overlap (0.1..0.45): still command from this old-ref match, then
                # rekey immediately so the next frames seek a fresher local reference.
                reason_l = (
                    "local_tracking_soft_overlap_rekey"
                    if soft_overlap
                    else "local_tracking"
                )
                kept_ref_id = int(self.local_ref_id)
                kept_ref_t = float(self.local_ref_t)
                theta_l = float(hit_l["pose"].theta) if hit_l.get("pose") is not None else 0.0
                m = Measurement(
                    valid=True,
                    x=x_out,
                    y=y_out,
                    s=s_out,
                    n=int(hit_l["n"]),
                    capture_t=capture_t,
                    process_start=t_proc0,
                    process_end=t_proc1,
                    frame_id=fid,
                    measurement_id=mid,
                    reference_id=kept_ref_id,
                    reference_age_ms=1000.0 * max(0.0, capture_t - kept_ref_t),
                    match_method=str(hit_l.get("method") or "local_ref"),
                    inlier_count=int(hit_l["n"]),
                    n_detected=int(hit_l.get("n_detected") or 0),
                    spatial_coverage=float(hit_l["coverage"]),
                    reprojection_error=float(hit_l["reproj"]),
                    conf_x=float(hit_l["conf_x"]),
                    conf_y=float(hit_l["conf_y"]),
                    conf_s=float(conf_s_out),
                    conf_track=float(hit_l["conf_track"]),
                    absolute_to_origin=False,
                    pose_mode=PoseMode.LOCAL,
                    reason=reason_l,
                    tracking_state=self.state,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    theta_rad=theta_l,
                    theta_deg=float(np.degrees(theta_l)),
                    chain_depth=0,
                    chain_uncertainty=0.0,
                    candidate_log=cand_log,
                    selected_ref_id=kept_ref_id,
                )
                self.last_valid = m
                self.last_valid_t = capture_t
                self._annotate_local_fields(m, capture_t)
                self._annotate_reference_roles(m, capture_t)
                self.history.append(
                    FrameRecord(
                        frame_id=fid,
                        capture_t=capture_t,
                        gray=g.copy(),
                        pose_from_origin=None,
                        linked_to_origin=False,
                        sharpness=image_sharpness(g),
                        feature_count=int(hit_l["n"]),
                        score=float(current_cand.score),
                    )
                )
                if soft_overlap:
                    self._declare_local_lost(
                        fid,
                        capture_t,
                        reason=f"local_soft_overlap_rekey_{cov_l:.2f}",
                    )
                    if self.allow_local_acquisition:
                        self.recovery_scheduling_mode = "RECOVERY_LOCAL_FIRST"
                return self._snap(m)
            # Budget skip: _try_match returns (None, 0). Only attempted matches count as failures.
            budget_skipped = bool(a_l == 0 and hit_l is None)
            fail_why = str(why_l or "")
            if hit_l is None or fail_why in ("matching_failed", ""):
                match_why = str(
                    getattr(self.matcher, "_last_match_fail_reason", "") or ""
                )
                if match_why:
                    fail_why = match_why
            # LK XY failed, but edge-normal may still complete — keep s live for pitch.
            edge_hold = self._harvest_edge_scale_after_lk_fail(
                g, fid, capture_t, base_hit=hit_l
            )
            if edge_hold is not None:
                self.last_usable_visual_capture_t = capture_t
                self._set_state(TrackingState.DEGRADED, "lk_fail_edge_scale_hold")
                self._remember_edge_diag_from_hit(edge_hold)
                x_out, y_out, s_out, conf_s_factor = self._local_xy_s_from_hit(edge_hold)
                conf_x_out = float(edge_hold.get("conf_x") or 0.0)
                conf_y_out = float(edge_hold.get("conf_y") or 0.0)
                # No XY evidence: hold last published XY. Coast/LK conf keeps moving.
                if abs(conf_x_out) <= 1e-12:
                    x_out = float(self.last_local_pub_x)
                if abs(conf_y_out) <= 1e-12:
                    y_out = float(self.last_local_pub_y)
                self._remember_local_pub(x_out, y_out, s_out)
                conf_s_out = float(edge_hold["conf_s"]) * float(conf_s_factor)
                t_proc1 = time.monotonic()
                breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
                self.local_budget_used_ms = breakdown.get("local_ref_ms")
                self.local_budget_allocated_ms = float(LOCAL_MATCH_BUDGET_MS)
                self._record_slowest_match(breakdown)
                self._finalize_frame_budget(t_proc0, budget_ms)
                m = Measurement(
                    valid=True,
                    x=float(x_out),
                    y=float(y_out),
                    s=float(s_out),
                    n=int(edge_hold.get("n") or 0),
                    capture_t=capture_t,
                    process_start=t_proc0,
                    process_end=t_proc1,
                    frame_id=fid,
                    measurement_id=mid,
                    reference_id=int(self.local_ref_id),
                    reference_age_ms=1000.0
                    * max(0.0, capture_t - float(self.local_ref_t)),
                    match_method=str(
                        edge_hold.get("method") or "lk_fail_edge_scale_hold"
                    ),
                    inlier_count=int(edge_hold.get("n") or 0),
                    conf_x=float(conf_x_out),
                    conf_y=float(conf_y_out),
                    conf_s=float(conf_s_out),
                    conf_track=float(edge_hold.get("conf_track") or 0.3),
                    absolute_to_origin=False,
                    pose_mode=PoseMode.LOCAL,
                    reason="lk_fail_edge_scale_hold",
                    tracking_state=self.state,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    candidate_log=cand_log,
                    selected_ref_id=int(self.local_ref_id),
                )
                self.last_valid = m
                self.last_valid_t = capture_t
                self._annotate_freshness_fields(
                    m,
                    capture_t=capture_t,
                    queue_age_ms=queue_age_ms,
                    wide_attempted=False,
                    wide_skipped=True,
                    wide_ms=None,
                    buffered_validation_frames_used=0,
                    immediate_triggered=bool(self.force_immediate_local),
                    immediate_reason=immediate_reason,
                )
                self._annotate_ecc_fields(m, deadline_exceeded=False)
                # Edge scale is consecutive-frame and does not need this ref.
                # XY loss still counts toward replacing the local picture.
                xy_failed = abs(float(conf_x_out)) <= 1e-12 and abs(float(conf_y_out)) <= 1e-12
                if xy_failed and not budget_skipped:
                    why = str(fail_why or "")
                    if not self._local_failure_counts_toward_replace(why):
                        why = "xy_tracking_failed"
                    lost = self._note_local_match_failure(fid, capture_t, why)
                    if lost and (self.allow_ref_archive or self.allow_local_acquisition):
                        self._mint_current_frame_as_ref(
                            gray=g,
                            frame_id=fid,
                            capture_t=capture_t,
                            reason=f"current_frame_ref_xy_fail_{fid}",
                            as_absolute=False,
                        )
                        self._note_local_match_success(fid, capture_t)
                        self.consecutive_failures = 0
                        m.reference_id = int(self.local_ref_id)
                        m.reference_age_ms = 0.0
                        m.selected_ref_id = int(self.local_ref_id)
                        m.reference_change_reason = self.ref_change_reason
                        self._set_state(TrackingState.DEGRADED, "current_frame_ref_xy_fail")
                        m.tracking_state = self.state
                elif (not xy_failed) and (not budget_skipped):
                    self._note_local_match_success(fid, capture_t)
                self._annotate_local_fields(m, capture_t)
                self._annotate_reference_roles(m, capture_t)
                self.history.append(
                    FrameRecord(
                        frame_id=fid,
                        capture_t=capture_t,
                        gray=g.copy(),
                        pose_from_origin=None,
                        linked_to_origin=False,
                        sharpness=image_sharpness(g),
                        feature_count=int(edge_hold.get("n") or 0),
                        score=float(current_cand.score),
                    )
                )
                return self._snap(m)
            lost = self._note_local_match_failure(
                fid, capture_t, fail_why, budget_skipped=budget_skipped
            )
            if lost:
                # Rematch already missed; mint current frame as the new ref with carry.
                if self.allow_ref_archive or self.allow_local_acquisition:
                    cx, cy, cs = self._mint_current_frame_as_ref(
                        gray=g,
                        frame_id=fid,
                        capture_t=capture_t,
                        reason=f"current_frame_ref_lk_fail_{fid}",
                        as_absolute=False,
                    )
                    self._note_local_match_success(fid, capture_t)
                    self.consecutive_failures = 0
                    self.last_usable_visual_capture_t = capture_t
                    self._set_state(TrackingState.DEGRADED, "current_frame_ref_lk_fail")
                    t_proc1 = time.monotonic()
                    breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
                    self._record_slowest_match(breakdown)
                    self._finalize_frame_budget(t_proc0, budget_ms)
                    m = Measurement(
                        valid=True,
                        x=float(cx),
                        y=float(cy),
                        s=float(cs),
                        n=0,
                        capture_t=capture_t,
                        process_start=t_proc0,
                        process_end=t_proc1,
                        frame_id=fid,
                        measurement_id=mid,
                        reference_id=int(self.local_ref_id),
                        reference_age_ms=0.0,
                        match_method="current_frame_ref_lk_fail",
                        conf_x=0.5,
                        conf_y=0.5,
                        conf_s=0.0,
                        conf_track=0.4,
                        absolute_to_origin=False,
                        pose_mode=PoseMode.LOCAL,
                        reason="current_frame_ref_lk_fail",
                        tracking_state=self.state,
                        match_attempts=attempts,
                        latency_breakdown_ms=breakdown,
                        candidate_log=cand_log,
                        selected_ref_id=int(self.local_ref_id),
                    )
                    m.reference_change_reason = self.ref_change_reason
                    self.last_valid = m
                    self.last_valid_t = capture_t
                    self._annotate_local_fields(m, capture_t)
                    self._annotate_reference_roles(m, capture_t)
                    self.history.append(
                        FrameRecord(
                            frame_id=fid,
                            capture_t=capture_t,
                            gray=g.copy(),
                            pose_from_origin=None,
                            linked_to_origin=False,
                            sharpness=image_sharpness(g),
                            feature_count=count_features(g),
                            score=float(current_cand.score),
                        )
                    )
                    return self._snap(m)
                seeking_local = False
                self.force_immediate_local = False
                self.recovery_scheduling_mode = "ABSOLUTE_ONLY"
            else:
                # Sticky local: failed match stays on this local ref — do not fall
                # through to origin/current absolute matching (old reference).
                t_proc1 = time.monotonic()
                breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
                self.local_budget_used_ms = breakdown.get("local_ref_ms")
                self.local_budget_allocated_ms = float(LOCAL_MATCH_BUDGET_MS)
                self._record_slowest_match(breakdown)
                self._finalize_frame_budget(t_proc0, budget_ms)
                m = Measurement(
                    valid=False,
                    capture_t=capture_t,
                    process_start=t_proc0,
                    process_end=t_proc1,
                    frame_id=fid,
                    measurement_id=mid,
                    reference_id=self.local_ref_id,
                    reference_age_ms=1000.0 * max(0.0, capture_t - self.local_ref_t),
                    match_method=str(
                        getattr(self.matcher, "_last_match_fail_reason", "") or "local_ref_failed"
                    ),
                    reason=f"local_match_failed_{why_l}" if why_l else "local_match_failed",
                    tracking_state=self.state,
                    pose_mode=PoseMode.LOCAL,
                    absolute_to_origin=False,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    candidate_log=cand_log,
                    selected_ref_id=self.local_ref_id,
                )
                self._annotate_freshness_fields(
                    m,
                    capture_t=capture_t,
                    queue_age_ms=queue_age_ms,
                    wide_attempted=False,
                    wide_skipped=True,
                    wide_ms=None,
                    buffered_validation_frames_used=0,
                    immediate_triggered=bool(self.force_immediate_local),
                    immediate_reason=immediate_reason,
                )
                self._annotate_local_fields(m, capture_t)
                self._annotate_reference_roles(m, capture_t)
                self._annotate_ecc_fields(m, deadline_exceeded=False)
                return self._snap(m)

        # --- 0b) Recovery mode: LOCAL acquisition BEFORE expensive absolute matching ---
        if seeking_local and not self.local_active:
            local_first_done = True
            self.local_processed_before_absolute = True
            self.recovery_scheduling_mode = "RECOVERY_LOCAL_FIRST"
            if self.offline_ignore_match_budget:
                local_deadline = float("inf")
                self.local_budget_allocated_ms = float(LOCAL_RESERVED_BUDGET_MS)
            else:
                self.local_budget_allocated_ms = float(LOCAL_RESERVED_BUDGET_MS)
                local_deadline = min(
                    budget_deadline,
                    t_proc0 + float(LOCAL_RESERVED_BUDGET_MS) / 1000.0,
                )
            # Prefer rematching an archived post-takeoff ref over acquiring a new interim.
            rematch_hit = self._try_archived_ref_rematch(
                g, fid, capture_t, local_deadline, cand_log, breakdown
            )
            if rematch_hit is not None:
                self._note_local_match_success(fid, capture_t)
                self.consecutive_failures = 0
                self.last_usable_visual_capture_t = capture_t
                self._set_state(TrackingState.DEGRADED, "archived_ref_rematch")
                self._remember_edge_diag_from_hit(rematch_hit)
                x_out = float(rematch_hit["x"])
                y_out = float(rematch_hit["y"])
                s_out = float(rematch_hit["s"])
                self._remember_local_pub(x_out, y_out, s_out)
                t_proc1 = time.monotonic()
                breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
                self._record_slowest_match(breakdown)
                self._finalize_frame_budget(t_proc0, budget_ms)
                m = Measurement(
                    valid=True,
                    x=x_out,
                    y=y_out,
                    s=s_out,
                    n=int(rematch_hit["n"]),
                    capture_t=capture_t,
                    process_start=t_proc0,
                    process_end=t_proc1,
                    frame_id=fid,
                    measurement_id=mid,
                    reference_id=int(self.local_ref_id),
                    reference_age_ms=1000.0 * max(0.0, capture_t - float(self.local_ref_t)),
                    match_method=str(rematch_hit.get("method") or "archived_ref_rematch"),
                    inlier_count=int(rematch_hit["n"]),
                    n_detected=int(rematch_hit.get("n_detected") or 0),
                    spatial_coverage=float(rematch_hit.get("coverage") or 0.0),
                    reprojection_error=float(rematch_hit.get("reproj") or 0.0),
                    conf_x=float(rematch_hit["conf_x"]),
                    conf_y=float(rematch_hit["conf_y"]),
                    conf_s=float(rematch_hit["conf_s"]),
                    conf_track=float(rematch_hit["conf_track"]),
                    absolute_to_origin=False,
                    pose_mode=PoseMode.LOCAL,
                    reason="archived_ref_rematch",
                    tracking_state=self.state,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    candidate_log=cand_log,
                    selected_ref_id=int(self.local_ref_id),
                )
                self.last_valid = m
                self.last_valid_t = capture_t
                self._annotate_local_fields(m, capture_t)
                self._annotate_reference_roles(m, capture_t)
                self.history.append(
                    FrameRecord(
                        frame_id=fid,
                        capture_t=capture_t,
                        gray=g.copy(),
                        pose_from_origin=None,
                        linked_to_origin=False,
                        sharpness=image_sharpness(g),
                        feature_count=int(rematch_hit["n"]),
                        score=float(current_cand.score),
                    )
                )
                return self._snap(m)
            self.budget_remaining_before_local_ms = self._budget_left_ms(local_deadline)
            t_local0 = time.monotonic()
            hit_loc_early, a_loc_early = self._try_advance_local_acquisition(
                g,
                fid,
                capture_t,
                frame,
                local_deadline,
                cand_log,
                breakdown,
                current_cand=current_cand,
            )
            self.local_budget_used_ms = 1000.0 * (time.monotonic() - t_local0)
            self.budget_remaining_after_local_ms = self._budget_left_ms(local_deadline)
            attempts += a_loc_early
            if self.local_active and hit_loc_early is not None:
                self.consecutive_failures = 0
                self.last_usable_visual_capture_t = capture_t
                self._set_state(TrackingState.DEGRADED, "local_reference_acquired")
                t_proc1 = time.monotonic()
                breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
                self._record_slowest_match(breakdown)
                self._finalize_frame_budget(t_proc0, budget_ms)
                self.absolute_budget_allocated_ms = 0.0
                self.absolute_budget_used_ms = 0.0
                x_acq, y_acq, s_acq, conf_s_factor = self._local_xy_s_from_hit(
                    hit_loc_early
                )
                self._remember_local_pub(x_acq, y_acq, s_acq)
                conf_s_acq = float(hit_loc_early["conf_s"]) * float(conf_s_factor)
                reason_acq = (
                    "local_reference_acquired_carry_seed"
                    if self.carry_seed_active
                    else (
                        "local_reference_reacquired_linked"
                        if self.local_replacement_linked_to_previous
                        else "local_reference_acquired"
                    )
                )
                m = Measurement(
                    valid=True,
                    x=float(x_acq),
                    y=float(y_acq),
                    s=float(s_acq),
                    n=int(hit_loc_early["n"]),
                    capture_t=capture_t,
                    process_start=t_proc0,
                    process_end=t_proc1,
                    frame_id=fid,
                    measurement_id=mid,
                    reference_id=self.local_ref_id,
                    reference_age_ms=1000.0 * max(0.0, capture_t - self.local_ref_t),
                    match_method="local_ref_acquire",
                    inlier_count=int(hit_loc_early["n"]),
                    n_detected=int(hit_loc_early.get("n_detected") or 0),
                    spatial_coverage=float(hit_loc_early["coverage"]),
                    reprojection_error=float(hit_loc_early["reproj"]),
                    conf_x=float(hit_loc_early["conf_x"]),
                    conf_y=float(hit_loc_early["conf_y"]),
                    conf_s=float(conf_s_acq),
                    conf_track=float(hit_loc_early["conf_track"]),
                    absolute_to_origin=False,
                    pose_mode=PoseMode.LOCAL,
                    reason=reason_acq,
                    tracking_state=self.state,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    theta_rad=0.0,
                    theta_deg=0.0,
                    candidate_log=cand_log,
                    selected_ref_id=self.local_ref_id,
                )
                self.last_valid = m
                self.last_valid_t = capture_t
                self._annotate_local_fields(m, capture_t)
                self._annotate_reference_roles(m, capture_t)
                self.history.append(
                    FrameRecord(
                        frame_id=fid,
                        capture_t=capture_t,
                        gray=g.copy(),
                        pose_from_origin=None,
                        linked_to_origin=False,
                        sharpness=image_sharpness(g),
                        feature_count=int(hit_loc_early["n"]),
                        score=float(self.local_ref_score),
                    )
                )
                return self._snap(m)
            # After first LOCAL acquire (stay_on_local), never rematch absolute/old refs.
            # First absolute loss *before* any local still allows absolute rematch so
            # arming can survive a single ECC miss.
            if self.stay_on_local:
                t_proc1 = time.monotonic()
                breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
                self._record_slowest_match(breakdown)
                self._finalize_frame_budget(t_proc0, budget_ms)
                self.absolute_matching_skipped = True
                self.absolute_skipped_due_to_budget = True
                self.wide_matching_skip_reason = (
                    self.wide_matching_skip_reason or "seeking_new_local_skip_old_absolute"
                )
                m = Measurement(
                    valid=False,
                    capture_t=capture_t,
                    process_start=t_proc0,
                    process_end=t_proc1,
                    frame_id=fid,
                    measurement_id=mid,
                    reference_id=-1,
                    match_method="seeking_local",
                    reason="seeking_new_local_no_old_absolute_fallback",
                    tracking_state=self.state,
                    pose_mode=PoseMode.UNKNOWN,
                    absolute_to_origin=False,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    candidate_log=cand_log,
                )
                self._annotate_freshness_fields(
                    m,
                    capture_t=capture_t,
                    queue_age_ms=queue_age_ms,
                    wide_attempted=False,
                    wide_skipped=True,
                    wide_ms=None,
                    buffered_validation_frames_used=buffered_validation_frames_used,
                    immediate_triggered=bool(self.force_immediate_local),
                    immediate_reason=immediate_reason or "seeking_new_local",
                )
                self._annotate_local_fields(m, capture_t)
                self._annotate_reference_roles(m, capture_t)
                self._annotate_ecc_fields(m, deadline_exceeded=False)
                return self._snap(m)
            # First absolute-loss recovery (no local yet): unused LOCAL budget may feed absolute.
            now_after_local = time.monotonic()
            if self.offline_ignore_match_budget:
                abs_deadline = float("inf")
                self.absolute_budget_allocated_ms = float(ABSOLUTE_RECOVERY_BUDGET_MS)
            else:
                unused_local_s = max(0.0, local_deadline - now_after_local)
                total_left_s = max(0.0, budget_deadline - now_after_local)
                abs_budget_s = min(
                    total_left_s,
                    float(ABSOLUTE_RECOVERY_BUDGET_MS) / 1000.0 + unused_local_s,
                )
                self.absolute_budget_allocated_ms = 1000.0 * abs_budget_s
                abs_deadline = now_after_local + abs_budget_s
                if abs_budget_s * 1000.0 < MIN_LK_BUDGET_MS:
                    self.absolute_skipped_due_to_budget = True
                    self.absolute_matching_skipped = True
                    self.budget_remaining_at_skip_ms = 1000.0 * abs_budget_s
                    self.wide_matching_skip_reason = self.wide_matching_skip_reason or (
                        "insufficient_absolute_budget_after_local"
                    )

        # --- 1) Current reference LK (cheap) ---
        self.matcher._motion = self._photo_motion
        t_abs_match0 = time.monotonic()
        if self.absolute_skipped_due_to_budget:
            hit, a = None, 0
            self.absolute_matching_skipped = True
        else:
            hit, a = self._try_match(
                self.current_ref_gray,
                g,
                allow_wide=False,
                ref_id=self.current_ref_id,
                method="current_lk",
                budget_deadline=abs_deadline,
                cand_log=cand_log,
                breakdown=breakdown,
                breakdown_key="current_lk_ms",
            )
        attempts += a
        method = "current_ref"
        recovered = False
        relative_only = False
        selected_ref = self.current_ref_id
        pose_base = self.pose_to_origin
        ref_linked = self.current_ref_linked
        self.recovery_last = None
        if self.recovery is not None:
            hit, method, extra_a = self.recovery.consider(
                self, hit, g, abs_deadline, cand_log, breakdown, method
            )
            attempts += extra_a
            self.recovery_last = self.recovery.last

        # History / backup frame reuse is disabled: once a reference is left behind it
        # must not come back as the measurement picture or as primary. Stay on the
        # current reference; origin rematch in _relocalize is the only absolute recovery.

        # Absolute LK counts as an absolute attempt when not budget-gated.
        if not self.absolute_skipped_due_to_budget:
            self.absolute_matching_attempted = True

        # --- 3) Wide matching: live path skips (unbounded OpenCV). Offline replay may run it. ---
        # Skipping wide must NOT mark the whole absolute pipeline as budget-skipped — bounded
        # origin/history relocalize may still run when remaining budget allows.
        if not self._hit_usable(hit) and not self.absolute_skipped_due_to_budget:
            if self._wide_match_allowed() and self._budget_left_ms(abs_deadline) >= MIN_WIDE_BUDGET_MS:
                if self._freshness_deadline_exceeded(capture_t):
                    wide_matching_skipped = True
                    self.wide_matching_skip_reason = "freshness_deadline"
                    self.budget_remaining_at_skip_ms = self._budget_left_ms(abs_deadline)
                    deadline_exceeded = True
                else:
                    wide_matching_attempted = True
                    t_w0 = time.monotonic()
                    h_w, a_w = self._try_match(
                        self.current_ref_gray,
                        g,
                        allow_wide=True,
                        ref_id=self.current_ref_id,
                        method="current_wide",
                        budget_deadline=abs_deadline,
                        cand_log=cand_log,
                        breakdown=breakdown,
                        breakdown_key="current_wide_ms",
                    )
                    wide_matching_duration_ms = 1000.0 * (time.monotonic() - t_w0)
                    attempts += a_w
                    if self._hit_usable(h_w):
                        hit = h_w
                        method = "current_wide"
                        selected_ref = self.current_ref_id
                        pose_base = self.pose_to_origin
                        ref_linked = self.current_ref_linked
            else:
                wide_matching_skipped = True
                self.budget_remaining_at_skip_ms = self._budget_left_ms(abs_deadline)
                if not self._wide_match_allowed():
                    self.wide_matching_skip_reason = "live_wide_disabled"
                elif self._budget_left_ms(abs_deadline) < MIN_WIDE_BUDGET_MS:
                    self.wide_matching_skip_reason = "insufficient_wide_budget"
                else:
                    self.wide_matching_skip_reason = "other"
                # Prefer starting LOCAL acquisition; do not abort absolute reloc for this.
                # Pre-takeoff: _trigger_immediate_local is suppressed — must NOT force
                # seeking_local anyway (that starved the absolute watchdog during arming).
                if not self._hit_usable(hit) and not self.local_active:
                    self._trigger_immediate_local(
                        "wide_matching_skipped_prefer_fresh",
                        float(self.last_absolute_capture_t)
                        if self.last_absolute_capture_t is not None
                        else float(capture_t),
                    )
                    if self.allow_local_acquisition:
                        immediate_reason = "wide_matching_skipped_prefer_fresh"
                        seeking_local = True
                    else:
                        immediate_reason = (
                            self.immediate_local_reason
                            or "suppressed_pre_takeoff:wide_matching_skipped_prefer_fresh"
                        )

        # Abort absolute recovery if hard freshness deadline already exceeded mid-frame.
        if self._freshness_deadline_exceeded(capture_t):
            deadline_exceeded = True

        self.absolute_matching_duration_ms = 1000.0 * (time.monotonic() - t_abs_match0)

        # --- 4) Origin / history relocalize (bounded; skipped if freshness deadline exceeded) ---
        if (
            not self._hit_usable(hit)
            and not self.absolute_skipped_due_to_budget
            and not deadline_exceeded
        ):
            self._set_state(TrackingState.RELOCALIZING, "current_ref_fail")
            t3 = time.monotonic()
            reloc_deadline = abs_deadline
            if seeking_local:
                reloc_deadline = min(
                    abs_deadline,
                    time.monotonic() + LOCAL_ABS_RELOC_BUDGET_MS / 1000.0,
                )
            if self._budget_left_ms(reloc_deadline) < MIN_RELOC_BUDGET_MS:
                budget_exhausted = True
                self.absolute_skipped_due_to_budget = True
                self.absolute_matching_skipped = True
                self.wide_matching_skip_reason = self.wide_matching_skip_reason or "insufficient_reloc_budget"
                self.budget_remaining_at_skip_ms = self._budget_left_ms(reloc_deadline)
            else:
                hit, method, relative_only, a_r, selected_ref, pose_base = self._relocalize(
                    g, reloc_deadline, cand_log, breakdown
                )
                attempts += a_r
                reloc_ms = 1000.0 * (time.monotonic() - t3)
                breakdown["history_ms"] = breakdown.get("history_ms", 0.0) + reloc_ms
                self.absolute_relocalization_duration_ms = reloc_ms
                recovered = hit is not None and not relative_only
                if recovered:
                    self.recovered_matches += 1
                    ref_linked = True
                if not self._budget_remaining(abs_deadline):
                    budget_exhausted = True
                if self._freshness_deadline_exceeded(capture_t):
                    deadline_exceeded = True
        elif deadline_exceeded and not self._hit_usable(hit):
            # Prefer fresh frames — stop further work on this capture. This is a freshness
            # abort, not a true absolute budget skip (unless absolute never started).
            budget_exhausted = True
            if not self.absolute_matching_attempted:
                self.absolute_skipped_due_to_budget = True
                self.absolute_matching_skipped = True
                self.wide_matching_skip_reason = self.wide_matching_skip_reason or "freshness_deadline"
                self.budget_remaining_at_skip_ms = self._budget_left_ms(abs_deadline)

        if self.absolute_skipped_due_to_budget and not self.absolute_matching_attempted:
            self.absolute_matching_skipped = True
        if self.absolute_matching_attempted and not self._hit_usable(hit):
            # Relative-only hits are still a failed absolute recovery for these diagnostics.
            self.absolute_matching_failed = True

        self.absolute_budget_used_ms = 1000.0 * (time.monotonic() - t_abs_match0)
        if self.absolute_budget_allocated_ms is None:
            # Normal / local-track modes: absolute may use the full frame budget.
            self.absolute_budget_allocated_ms = float(budget_ms)

        # --- 5) Legacy LOCAL path only if recovery-first did not already run ---
        if (
            (not self._hit_usable(hit) or relative_only)
            and seeking_local
            and not self.local_active
            and not local_first_done
        ):
            self.budget_remaining_before_local_ms = self._budget_left_ms(budget_deadline)
            hit_loc, a_loc = self._try_advance_local_acquisition(
                g,
                fid,
                capture_t,
                frame,
                budget_deadline,
                cand_log,
                breakdown,
                current_cand=current_cand,
            )
            self.budget_remaining_after_local_ms = self._budget_left_ms(budget_deadline)
            attempts += a_loc
            if self.local_active and hit_loc is not None:
                self.consecutive_failures = 0
                self.last_usable_visual_capture_t = capture_t
                self._set_state(TrackingState.DEGRADED, "local_reference_acquired")
                t_proc1 = time.monotonic()
                breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
                self._record_slowest_match(breakdown)
                self._finalize_frame_budget(t_proc0, budget_ms)
                x_acq, y_acq, s_acq, conf_s_factor = self._local_xy_s_from_hit(hit_loc)
                self._remember_local_pub(x_acq, y_acq, s_acq)
                conf_s_acq = float(hit_loc["conf_s"]) * float(conf_s_factor)
                reason_acq = (
                    "local_reference_acquired_carry_seed"
                    if self.carry_seed_active
                    else (
                        "local_reference_reacquired_linked"
                        if self.local_replacement_linked_to_previous
                        else "local_reference_acquired"
                    )
                )
                m = Measurement(
                    valid=True,
                    x=float(x_acq),
                    y=float(y_acq),
                    s=float(s_acq),
                    n=int(hit_loc["n"]),
                    capture_t=capture_t,
                    process_start=t_proc0,
                    process_end=t_proc1,
                    frame_id=fid,
                    measurement_id=mid,
                    reference_id=self.local_ref_id,
                    reference_age_ms=1000.0 * max(0.0, capture_t - self.local_ref_t),
                    match_method="local_ref_acquire",
                    inlier_count=int(hit_loc["n"]),
                    n_detected=int(hit_loc.get("n_detected") or 0),
                    spatial_coverage=float(hit_loc["coverage"]),
                    reprojection_error=float(hit_loc["reproj"]),
                    conf_x=float(hit_loc["conf_x"]),
                    conf_y=float(hit_loc["conf_y"]),
                    conf_s=float(conf_s_acq),
                    conf_track=float(hit_loc["conf_track"]),
                    absolute_to_origin=False,
                    pose_mode=PoseMode.LOCAL,
                    reason=reason_acq,
                    tracking_state=self.state,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    theta_rad=0.0,
                    theta_deg=0.0,
                    candidate_log=cand_log,
                    selected_ref_id=self.local_ref_id,
                )
                self.last_valid = m
                self.last_valid_t = capture_t
                self._annotate_local_fields(m, capture_t)
                self.history.append(
                    FrameRecord(
                        frame_id=fid,
                        capture_t=capture_t,
                        gray=g.copy(),
                        pose_from_origin=None,
                        linked_to_origin=False,
                        sharpness=image_sharpness(g),
                        feature_count=int(hit_loc["n"]),
                        score=float(self.local_ref_score),
                    )
                )
                return self._snap(m)

        t_proc1 = time.monotonic()
        breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
        breakdown["budget_left_ms"] = self._budget_left_ms(budget_deadline)
        self.last_candidate_log = list(cand_log)
        self._record_slowest_match(breakdown)
        self._finalize_frame_budget(t_proc0, budget_ms)

        if hit is None:
            # Probe archived former refs before minting / declaring lost.
            rematch_hit = self._try_archived_ref_rematch(
                g, fid, capture_t, budget_deadline, cand_log, breakdown
            )
            if rematch_hit is not None:
                self._note_local_match_success(fid, capture_t)
                self.consecutive_failures = 0
                self.last_usable_visual_capture_t = capture_t
                self._set_state(TrackingState.DEGRADED, "archived_ref_rematch")
                self._remember_edge_diag_from_hit(rematch_hit)
                x_out = float(rematch_hit["x"])
                y_out = float(rematch_hit["y"])
                s_out = float(rematch_hit["s"])
                self._remember_local_pub(x_out, y_out, s_out)
                m = Measurement(
                    valid=True,
                    x=x_out,
                    y=y_out,
                    s=s_out,
                    n=int(rematch_hit["n"]),
                    capture_t=capture_t,
                    process_start=t_proc0,
                    process_end=t_proc1,
                    frame_id=fid,
                    measurement_id=mid,
                    reference_id=int(self.local_ref_id),
                    reference_age_ms=1000.0 * max(0.0, capture_t - float(self.local_ref_t)),
                    match_method=str(rematch_hit.get("method") or "archived_ref_rematch"),
                    inlier_count=int(rematch_hit["n"]),
                    n_detected=int(rematch_hit.get("n_detected") or 0),
                    spatial_coverage=float(rematch_hit.get("coverage") or 0.0),
                    reprojection_error=float(rematch_hit.get("reproj") or 0.0),
                    conf_x=float(rematch_hit["conf_x"]),
                    conf_y=float(rematch_hit["conf_y"]),
                    conf_s=float(rematch_hit["conf_s"]),
                    conf_track=float(rematch_hit["conf_track"]),
                    absolute_to_origin=False,
                    pose_mode=PoseMode.LOCAL,
                    reason="archived_ref_rematch",
                    tracking_state=self.state,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    candidate_log=cand_log,
                    selected_ref_id=int(self.local_ref_id),
                )
                self.last_valid = m
                self.last_valid_t = capture_t
                self._annotate_local_fields(m, capture_t)
                self._annotate_reference_roles(m, capture_t)
                self.history.append(
                    FrameRecord(
                        frame_id=fid,
                        capture_t=capture_t,
                        gray=g.copy(),
                        pose_from_origin=None,
                        linked_to_origin=False,
                        sharpness=image_sharpness(g),
                        feature_count=int(rematch_hit["n"]),
                        score=float(current_cand.score),
                    )
                )
                return self._snap(m)
            if self.allow_ref_archive or self.allow_local_acquisition:
                cx, cy, cs = self._mint_current_frame_as_ref(
                    gray=g,
                    frame_id=fid,
                    capture_t=capture_t,
                    reason=f"current_frame_ref_lk_fail_{fid}",
                    as_absolute=False,
                )
                self._note_local_match_success(fid, capture_t)
                self.consecutive_failures = 0
                self.last_usable_visual_capture_t = capture_t
                self._set_state(TrackingState.DEGRADED, "current_frame_ref_lk_fail")
                m = Measurement(
                    valid=True,
                    x=float(cx),
                    y=float(cy),
                    s=float(cs),
                    n=0,
                    capture_t=capture_t,
                    process_start=t_proc0,
                    process_end=t_proc1,
                    frame_id=fid,
                    measurement_id=mid,
                    reference_id=int(self.local_ref_id),
                    reference_age_ms=0.0,
                    match_method="current_frame_ref_lk_fail",
                    conf_x=0.5,
                    conf_y=0.5,
                    conf_s=0.0,
                    conf_track=0.4,
                    absolute_to_origin=False,
                    pose_mode=PoseMode.LOCAL,
                    reason="current_frame_ref_lk_fail",
                    tracking_state=self.state,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    candidate_log=cand_log,
                    selected_ref_id=int(self.local_ref_id),
                )
                m.reference_change_reason = self.ref_change_reason
                self.last_valid = m
                self.last_valid_t = capture_t
                self._annotate_local_fields(m, capture_t)
                self._annotate_reference_roles(m, capture_t)
                self.history.append(
                    FrameRecord(
                        frame_id=fid,
                        capture_t=capture_t,
                        gray=g.copy(),
                        pose_from_origin=None,
                        linked_to_origin=False,
                        sharpness=image_sharpness(g),
                        feature_count=count_features(g),
                        score=float(current_cand.score),
                    )
                )
                return self._snap(m)
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.lost_after_fails:
                self._set_state(TrackingState.LOST, "persistent_match_fail")
                self.linked_to_origin = False
                # Acquire a new local reference immediately — no cooldown / delay.
                self._force_local_reacquire(
                    "absolute_lost_acquire_local", loss_capture_t=float(capture_t)
                )
            else:
                self._set_state(TrackingState.DEGRADED, "match_fail")
            m = Measurement(
                valid=False,
                capture_t=capture_t,
                process_start=t_proc0,
                process_end=t_proc1,
                frame_id=fid,
                measurement_id=mid,
                reference_id=self.current_ref_id,
                reference_age_ms=1000.0 * max(0.0, capture_t - self.current_ref_t),
                match_method=method,
                reason="match_failed_budget" if budget_exhausted else "match_failed",
                tracking_state=self.state,
                pose_mode=PoseMode.UNKNOWN,
                absolute_to_origin=False,
                match_attempts=attempts,
                latency_breakdown_ms=breakdown,
                candidate_log=cand_log,
                budget_exhausted=budget_exhausted,
                selected_ref_id=selected_ref,
                chain_depth=self.chain_depth,
                chain_uncertainty=self.chain_uncertainty,
            )
            if deadline_exceeded or self._freshness_deadline_exceeded(capture_t):
                m = self._discard_for_deadline(
                    m,
                    capture_t,
                    queue_age_ms=queue_age_ms,
                    wide_attempted=wide_matching_attempted,
                    wide_skipped=wide_matching_skipped,
                    wide_ms=wide_matching_duration_ms,
                    buffered_validation_frames_used=buffered_validation_frames_used,
                    immediate_reason=immediate_reason or "vision_deadline_exceeded",
                )
            else:
                self._annotate_freshness_fields(
                    m,
                    capture_t=capture_t,
                    queue_age_ms=queue_age_ms,
                    wide_attempted=wide_matching_attempted,
                    wide_skipped=wide_matching_skipped,
                    wide_ms=wide_matching_duration_ms,
                    buffered_validation_frames_used=buffered_validation_frames_used,
                    immediate_triggered=bool(self.force_immediate_local),
                    immediate_reason=immediate_reason,
                )
            self._annotate_local_fields(m, capture_t)
            self._annotate_reference_roles(m, capture_t)
            self._annotate_ecc_fields(m, deadline_exceeded=bool(deadline_exceeded))
            if m.match_fail_reason and (
                not m.match_method or m.match_method in ("relocalize_failed", "current_ref", "none")
            ):
                m.match_method = m.match_fail_reason
            self.history.append(
                FrameRecord(
                    frame_id=fid,
                    capture_t=capture_t,
                    gray=g.copy(),
                    sharpness=image_sharpness(g),
                    feature_count=count_features(g),
                    score=float(current_cand.score),
                )
            )
            return self._snap(m)

        local_pose: SimilarityPose = hit["pose"]
        self._photo_motion = (float(local_pose.tx), float(local_pose.ty))
        step_u = self._uncertainty_step(hit)
        if relative_only or not ref_linked:
            x_out, y_out, s_out = local_pose.as_xy_s()
            pose_mode = PoseMode.RELATIVE
            absolute = False
            composed = None
            self.linked_to_origin = False
            abs_reason = "relative_only"
            self._boost_relative_support(
                fid,
                inliers=int(hit.get("n", 0)),
                coverage=float(hit.get("coverage", 0.0)),
                reproj=float(hit.get("reproj", 99.0)),
            )
        else:
            composed = pose_base.compose(local_pose)
            ok_q, abs_reason = self._absolute_quality_ok(hit, self.chain_uncertainty)
            if not ok_q:
                # Downgrade — do not claim absolute on sparse geometry.
                x_out, y_out, s_out = local_pose.as_xy_s()
                pose_mode = PoseMode.RELATIVE
                absolute = False
                composed = None
                self.linked_to_origin = False
                relative_only = True
                cand_log.append({"ref_id": selected_ref, "method": method, "decision": abs_reason})
            else:
                self.linked_to_origin = True
                x_out, y_out, s_out = composed.as_xy_s()
                pose_mode = PoseMode.ABSOLUTE
                absolute = True
                # Do not clear an active local to rematch an older absolute reference.

        # Edge-normal owns scale *relative to the active ref*. Absolute publish is
        # absolute_scale_seed × edge (soft-rekey carry-seed), not edge alone —
        # otherwise promoting a new ref replaces e.g. 1.086 with ~1.01 (#78).
        scale_seed = 1.0
        if absolute:
            try:
                scale_seed = float(self.absolute_scale_seed)
            except (TypeError, ValueError, AttributeError):
                scale_seed = 1.0
            if not np.isfinite(scale_seed) or scale_seed <= 1e-6:
                scale_seed = 1.0
        if hit.get("scale_valid") and hit.get("s") is not None:
            try:
                s_rel = float(hit["s"])
                if np.isfinite(s_rel) and s_rel > 1e-6:
                    s_out = float(scale_seed) * s_rel
            except (TypeError, ValueError):
                pass
        elif not hit.get("scale_available", True):
            # Pending/invalid edge: relative hold on hit.s / matcher, times seed.
            s_rel = None
            try:
                s_hit = float(hit.get("s")) if hit.get("s") is not None else None
                if s_hit is not None and np.isfinite(s_hit) and s_hit > 1e-6:
                    s_rel = s_hit
            except (TypeError, ValueError):
                s_rel = None
            if s_rel is None:
                held = getattr(self.matcher, "_last_control_scale", None)
                try:
                    held_f = float(held) if held is not None else None
                except (TypeError, ValueError):
                    held_f = None
                if held_f is not None and np.isfinite(held_f) and held_f > 1e-6:
                    s_rel = held_f
            if s_rel is not None:
                s_out = float(scale_seed) * float(s_rel)

        # Freshness check before mutating control-facing state / references.
        if deadline_exceeded or self._freshness_deadline_exceeded(capture_t):
            m = Measurement(
                valid=False,
                capture_t=capture_t,
                process_start=t_proc0,
                process_end=t_proc1,
                frame_id=fid,
                measurement_id=mid,
                reference_id=selected_ref,
                reference_age_ms=1000.0 * max(0.0, capture_t - self.current_ref_t),
                match_method=hit["method"] + (f"+{method}" if recovered else ""),
                inlier_count=int(hit["n"]),
                n_detected=int(hit.get("n_detected") or 0),
                match_attempts=attempts,
                latency_breakdown_ms=breakdown,
                candidate_log=cand_log,
                budget_exhausted=budget_exhausted,
                tracking_state=self.state,
                pose_mode=PoseMode.UNKNOWN,
                reason="vision_deadline_exceeded",
            )
            m = self._discard_for_deadline(
                m,
                capture_t,
                queue_age_ms=queue_age_ms,
                wide_attempted=wide_matching_attempted,
                wide_skipped=wide_matching_skipped,
                wide_ms=wide_matching_duration_ms,
                buffered_validation_frames_used=buffered_validation_frames_used,
                immediate_reason=immediate_reason or "vision_deadline_exceeded",
            )
            self._annotate_local_fields(m, capture_t)
            self._annotate_reference_roles(m, capture_t)
            self.history.append(
                FrameRecord(
                    frame_id=fid,
                    capture_t=capture_t,
                    gray=g.copy(),
                    pose_from_origin=None,
                    linked_to_origin=False,
                    sharpness=image_sharpness(g),
                    feature_count=int(hit["n"]),
                    score=float(current_cand.score),
                )
            )
            return self._snap(m)

        conf_track = float(hit["conf_track"])
        if not absolute:
            self._set_state(TrackingState.DEGRADED, abs_reason)
        elif conf_track < self.degraded_conf:
            self._set_state(TrackingState.DEGRADED, "low_confidence")
        else:
            self._set_state(TrackingState.TRACKING, "match_ok")

        theta = float(local_pose.theta)
        dtheta = 0.0
        if self._prev_theta_rad is not None:
            dtheta = float(np.degrees(theta - self._prev_theta_rad))
        self._prev_theta_rad = theta

        # Correction-channel suppress notes (diagnostic only; no speculative pitch from rotation).
        suppress = []
        if absolute and abs(float(np.degrees(composed.theta if composed else theta))) > 8.0:
            suppress.append("large_image_rotation_may_mimic_translation")
        # Translation-only ECC does not estimate scale — do not treat s≈1 as "stable depth".
        if hit.get("scale_available", True) and abs(s_out - 1.0) < 0.01 and abs(y_out) > 15:
            suppress.append("y_motion_with_stable_scale_ambiguous_altitude")
        if not hit.get("scale_available", True):
            suppress.append("scale_unavailable")

        self.consecutive_failures = 0
        self.last_usable_visual_capture_t = capture_t
        # Decay uncertainty on strong absolute LK locks; only grow on rekeys (below).
        if absolute and not hit.get("wide") and hit["n"] >= self.soft_rekey_below:
            self.chain_uncertainty = max(0.0, self.chain_uncertainty * 0.85 - 0.05)

        m = Measurement(
            valid=True,
            x=float(x_out),
            y=float(y_out),
            s=float(s_out),
            n=int(hit["n"]),
            capture_t=capture_t,
            process_start=t_proc0,
            process_end=t_proc1,
            frame_id=fid,
            measurement_id=mid,
            reference_id=selected_ref,
            reference_age_ms=1000.0 * max(0.0, capture_t - self.current_ref_t),
            match_method=hit["method"] + (f"+{method}" if recovered or method not in ("current_ref", "current_wide") else ""),
            inlier_count=int(hit["n"]),
            n_detected=int(hit.get("n_detected") or 0),
            spatial_coverage=float(hit["coverage"]),
            reprojection_error=float(hit["reproj"]),
            conf_x=float(hit["conf_x"]),
            conf_y=float(hit["conf_y"]),
            conf_s=(
                0.0
                if not hit.get("scale_available", True)
                else float(hit["conf_s"])
                * (
                    1.0
                    if absolute
                    or bool((hit.get("edge_normal_diag") or {}).get("edge_normal_used"))
                    else 0.3
                )
            ),
            conf_track=conf_track,
            absolute_to_origin=absolute,
            pose_mode=pose_mode,
            reason=("recovered_relative" if relative_only else ("recovered" if recovered else "ok")),
            tracking_state=self.state,
            match_attempts=attempts,
            latency_breakdown_ms=breakdown,
            theta_rad=theta,
            theta_deg=float(np.degrees(theta)),
            dtheta_deg=dtheta,
            chain_depth=self.chain_depth,
            chain_uncertainty=self.chain_uncertainty,
            candidate_log=cand_log,
            budget_exhausted=budget_exhausted,
            selected_ref_id=selected_ref,
            suppress_reasons=",".join(suppress),
        )
        self._remember_edge_diag_from_hit(hit)
        if absolute:
            self.last_valid = m
            self.last_valid_t = capture_t
            self.last_absolute_capture_t = capture_t
            self.diag_was_absolute = True
            self.local_acquisition_state = "NOT_NEEDED"
            self.local_rejection_reason = ""
            self.local_rejection_value = None
            self.local_rejection_threshold = None
            now_fresh = time.monotonic()
            if self.diag_last_fresh_mono is not None:
                self.diag_max_gap_without_fresh_s = max(
                    self.diag_max_gap_without_fresh_s, now_fresh - self.diag_last_fresh_mono
                )
            self.diag_last_fresh_mono = now_fresh
            if (
                self.local_recovery_active
                or self.local_pending is not None
                or self.local_failed_candidate_set
            ):
                self._end_recovery_episode(
                    reason=("absolute_restored" if abs_recovery_success else "absolute_ok")
                )
        elif relative_only:
            # Relative still counts as usable visual for diagnostics, not abs watchdog.
            pass
        self._annotate_freshness_fields(
            m,
            capture_t=capture_t,
            queue_age_ms=queue_age_ms,
            wide_attempted=wide_matching_attempted,
            wide_skipped=wide_matching_skipped,
            wide_ms=wide_matching_duration_ms,
            buffered_validation_frames_used=buffered_validation_frames_used,
            immediate_triggered=bool(self.force_immediate_local),
            immediate_reason=immediate_reason,
        )
        self._annotate_local_fields(m, capture_t, abs_ok=abs_recovery_success)
        self._annotate_ecc_fields(m, deadline_exceeded=bool(deadline_exceeded))

        # Unified ref policy: probe archived former refs every absolute decision;
        # mint current frame only on real scale loss (pending async conf_s=0 does not).
        # Soft-rekey nominate/promote of never-primary frames is disabled.
        if absolute and composed is not None and not hit.get("wide"):
            rematch_hit = self._try_archived_ref_rematch(
                g, fid, capture_t, abs_deadline, cand_log, breakdown
            )
            if rematch_hit is not None:
                self._note_local_match_success(fid, capture_t)
                self.consecutive_failures = 0
                self.last_usable_visual_capture_t = capture_t
                self._set_state(TrackingState.DEGRADED, "archived_ref_rematch")
                self._remember_edge_diag_from_hit(rematch_hit)
                x_rm = float(rematch_hit["x"])
                y_rm = float(rematch_hit["y"])
                s_rm = float(rematch_hit["s"])
                self._remember_local_pub(x_rm, y_rm, s_rm)
                m = Measurement(
                    valid=True,
                    x=x_rm,
                    y=y_rm,
                    s=s_rm,
                    n=int(rematch_hit["n"]),
                    capture_t=capture_t,
                    process_start=t_proc0,
                    process_end=t_proc1,
                    frame_id=fid,
                    measurement_id=mid,
                    reference_id=int(self.local_ref_id),
                    reference_age_ms=1000.0
                    * max(0.0, capture_t - float(self.local_ref_t)),
                    match_method=str(rematch_hit.get("method") or "archived_ref_rematch"),
                    inlier_count=int(rematch_hit["n"]),
                    n_detected=int(rematch_hit.get("n_detected") or 0),
                    spatial_coverage=float(rematch_hit.get("coverage") or 0.0),
                    reprojection_error=float(rematch_hit.get("reproj") or 0.0),
                    conf_x=float(rematch_hit["conf_x"]),
                    conf_y=float(rematch_hit["conf_y"]),
                    conf_s=float(rematch_hit["conf_s"]),
                    conf_track=float(rematch_hit["conf_track"]),
                    absolute_to_origin=False,
                    pose_mode=PoseMode.LOCAL,
                    reason="archived_ref_rematch",
                    tracking_state=self.state,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    candidate_log=cand_log,
                    selected_ref_id=int(self.local_ref_id),
                )
                self.last_valid = m
                self.last_valid_t = capture_t
                self._annotate_local_fields(m, capture_t)
                self._annotate_reference_roles(m, capture_t)
                self.history.append(
                    FrameRecord(
                        frame_id=fid,
                        capture_t=capture_t,
                        gray=g.copy(),
                        pose_from_origin=None,
                        linked_to_origin=False,
                        sharpness=image_sharpness(g),
                        feature_count=int(rematch_hit["n"]),
                        score=float(current_cand.score),
                    )
                )
                return self._snap(m)
            if (
                hit_needs_scale_rekey(hit)
                and conf_track >= self.degraded_conf
                and method in ("current_ref", "current_lk", "history_lk", "backup_lk")
                and selected_ref == self.current_ref_id
            ):
                cx, cy, cs = self._mint_current_frame_as_ref(
                    gray=g,
                    frame_id=fid,
                    capture_t=capture_t,
                    pose_to_origin=composed,
                    reason=f"current_frame_ref_scale_loss_{fid}",
                    as_absolute=True,
                )
                m.x = float(cx)
                m.y = float(cy)
                m.s = float(cs)
                m.conf_s = 0.0
                m.reference_id = int(fid)
                m.selected_ref_id = int(fid)
                m.reference_age_ms = 0.0
                m.reason = "current_frame_ref_scale_loss"
                m.match_method = "current_frame_ref_scale_loss"
                m.reference_change_reason = self.ref_change_reason
                self.last_valid = m
                self.last_valid_t = capture_t
            m.reference_change_reason = self.ref_change_reason
            self._annotate_reference_roles(m, capture_t)

        # Absolute pose success does NOT make this frame a PROVEN reference
        # (except explicit current-frame mint above).
        hist_status = ReferenceStatus.UNVALIDATED
        if fid in self.soft_failed_candidate_set:
            hist_status = ReferenceStatus.REJECTED
        elif int(self.current_ref_id) == int(fid) and absolute:
            hist_status = ReferenceStatus.PROVEN
        self.history.append(
            FrameRecord(
                frame_id=fid,
                capture_t=capture_t,
                gray=g.copy(),
                pose_from_origin=composed if absolute else None,
                linked_to_origin=absolute,
                ref_status=hist_status,
                sharpness=image_sharpness(g),
                feature_count=int(hit["n"]),
                score=float(current_cand.score),
            )
        )
        if absolute and method in ("current_ref", "current_lk") and not self.measurement_reference_status:
            self.measurement_reference_status = self.current_ref_status.value
            self._annotate_reference_roles(m, capture_t)
        return self._snap(m)

    def _relocalize(
        self,
        g: np.ndarray,
        budget_deadline: float,
        cand_log: List[Dict[str, Any]],
        breakdown: Dict[str, float],
    ) -> Tuple[Optional[Dict[str, Any]], str, bool, int, int, SimilarityPose]:
        """Origin rematch only. Old history / backup frames are never reused."""
        attempts = 0
        pose_base = self.pose_to_origin
        # Origin rematch — skip if origin image is identical to current reference.
        origin_is_current = (
            self.origin_gray is not None
            and self.current_ref_gray is not None
            and self.origin_id == self.current_ref_id
        )
        if self.origin_gray is not None and not origin_is_current:
            hit, a = self._try_match(
                self.origin_gray,
                g,
                allow_wide=False,
                ref_id=self.origin_id,
                method="origin_lk",
                budget_deadline=budget_deadline,
                cand_log=cand_log,
                breakdown=breakdown,
                breakdown_key="origin_lk_ms",
            )
            attempts += a
            if hit is not None:
                if not (
                    hit["n"] >= self.min_ok
                    and hit["conf_track"] >= 0.30
                    and abs(hit["x"]) <= 120
                    and abs(hit["y"]) <= 120
                    and 0.5 <= hit["s"] <= 2.0
                ):
                    # Legacy point-count / motion gates applied to ECC cell count too.
                    try:
                        self.matcher._last_match_fail_reason = (
                            f"origin_reject_n={hit['n']}<{self.min_ok}_or_motion"
                            if int(hit["n"]) < int(self.min_ok)
                            else f"origin_reject_motion_or_conf_n={hit['n']}"
                        )
                    except Exception:
                        pass
                else:
                    ok_q, why = self._absolute_quality_ok(hit, 0.0)
                    cand_log[-1]["decision"] = why
                    if ok_q:
                        self._set_primary_proven(
                            gray=self.origin_gray,
                            frame_id=self.origin_id,
                            capture_t=self.origin_t,
                            pose_to_origin=SimilarityPose(),
                            reason="relocalize_via_origin",
                            stash_backup=True,
                            bump_soft_rekey=False,
                        )
                        self.chain_depth = 0
                        self.chain_uncertainty = 0.0
                        self._clear_soft_candidate("cleared_for_origin_reloc", count_reject=False)
                        return hit, "origin_relocalize", False, attempts, self.origin_id, SimilarityPose()
                    try:
                        self.matcher._last_match_fail_reason = f"origin_{why}"
                    except Exception:
                        pass
        elif origin_is_current:
            self._log_attempt(
                cand_log,
                ref_id=self.origin_id,
                method="origin_lk",
                dt_ms=0.0,
                budget_left_ms=self._budget_left_ms(budget_deadline),
                hit=None,
                decision="skipped_origin_eq_current",
            )
        why = str(getattr(self.matcher, "_last_match_fail_reason", "") or "")
        if not why:
            why = str(last_ecc_diag().get("ecc_reject_reason") or "")
        if not why:
            why = "relocalize_failed"
        if why == "relocalize_failed" and origin_is_current:
            why = "relocalize_failed:origin_eq_current_ref"
        return None, why, True, attempts, self.current_ref_id, pose_base

    def clear_origin(self) -> None:
        with self._lock:
            self.origin_ok = False
            self.origin_gray = None
            self.current_ref_gray = None
            self.current_ref_sharpness = None
            self.current_ref_quality_tier = ""
            self.reference_accept_or_reject_reason = "origin_cleared"
            self.last_preferred_ref_gray = None
            self.last_preferred_ref_id = -1
            self.last_preferred_ref_sharpness = None
            self.linked_to_origin = False
            self.current_ref_linked = False
            self.backup_ref_gray = None
            self.backup_ref_id = -1
            self.backup_ref_linked = False
            self._clear_soft_candidate("origin_cleared", count_reject=False)
            self.state = TrackingState.WAITING_FOR_REFERENCE
            self.state_reason = "origin_cleared"

    def _snap(self, m: Measurement) -> TrackerSnapshot:
        now = time.monotonic()
        age = (now - self.last_valid_t) if self.last_valid_t > 0 else float("inf")
        return TrackerSnapshot(
            state=self.state,
            measurement=m,
            last_valid=self.last_valid,
            consecutive_failures=self.consecutive_failures,
            time_since_last_valid=age,
            soft_rekeys=self.soft_rekeys,
            hard_resets=self.hard_resets,
            recovered_matches=self.recovered_matches,
            state_reason=self.state_reason,
            ref_change_reason=self.ref_change_reason,
            origin_ok=self.origin_ok,
            local_reference_active=bool(self.local_active),
            local_reset_count=int(self.local_reset_count),
        )


class LatestFrameQueue:
    def __init__(self):
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._item: Optional[Tuple[int, float, np.ndarray, Optional[int]]] = None
        self._seq = 0
        self.dropped = 0

    def push(
        self,
        frame: np.ndarray,
        capture_t: float,
        *,
        camera_frame_id: Optional[int] = None,
    ) -> int:
        with self._cv:
            if self._item is not None:
                self.dropped += 1
            self._seq += 1
            self._item = (self._seq, capture_t, frame.copy(), camera_frame_id)
            self._cv.notify()
            return self._seq

    def take(self, timeout: float = 0.0) -> Optional[Tuple[int, float, np.ndarray, Optional[int]]]:
        with self._cv:
            if self._item is None and timeout > 0.0:
                self._cv.wait(timeout=float(timeout))
            item = self._item
            self._item = None
            return item

    def wake(self) -> None:
        with self._cv:
            self._cv.notify_all()

    def drain_dropped(self) -> int:
        with self._lock:
            n = int(self.dropped)
            self.dropped = 0
            return n


class VisionWorker:
    def __init__(self, tracker: ReferenceTracker):
        self.tracker = tracker
        self.queue = LatestFrameQueue()
        self._lock = threading.Lock()
        self._latest: Optional[TrackerSnapshot] = None
        self._latest_id: int = -1
        self._stop = threading.Event()
        self._alive = True
        self._thread = threading.Thread(target=self._loop, name="wall_hover_vision", daemon=True)
        self._error: Optional[str] = None
        self._error_traceback: Optional[str] = None
        self.frames_consumed = 0

    def start(self) -> None:
        self._thread.start()

    def stop(self, join_timeout: float = 0.05) -> None:
        """Signal stop; do not block landing on a long join."""
        self._stop.set()
        try:
            self.queue.wake()
        except Exception:
            pass
        self._thread.join(timeout=join_timeout)
        try:
            from edge_normal_async import shutdown_edge_normal_worker

            shutdown_edge_normal_worker()
        except Exception:
            pass

    def submit(
        self,
        frame: np.ndarray,
        capture_t: Optional[float] = None,
        *,
        camera_frame_id: Optional[int] = None,
    ) -> int:
        """Enqueue latest frame only (non-blocking). Dropped frames are counted as skipped."""
        t = time.monotonic() if capture_t is None else float(capture_t)
        # Lightweight buffer ingest without matching (copy + quality metrics).
        try:
            self.tracker.ingest_camera_frame(frame, t, camera_frame_id=camera_frame_id)
        except Exception:
            pass
        seq = self.queue.push(frame, t, camera_frame_id=camera_frame_id)
        skipped = self.queue.drain_dropped()
        if skipped:
            self.tracker.camera_buffer.note_skipped(skipped)
        return seq

    def latest(self) -> Optional[TrackerSnapshot]:
        with self._lock:
            return self._latest

    def take_new(self) -> Optional[TrackerSnapshot]:
        """Return latest snapshot only if not yet consumed (by measurement_id)."""
        with self._lock:
            if self._latest is None:
                return None
            mid = self._latest.measurement.measurement_id
            if mid == self._latest_id:
                return None
            self._latest_id = mid
            return self._latest

    def worker_ok(self) -> bool:
        return self._alive and self._error is None and self._thread.is_alive()

    def worker_error_traceback(self) -> Optional[str]:
        """Full traceback from a crashed vision worker (diagnostics / flight log)."""
        return self._error_traceback

    def lock_origin(
        self,
        frame: np.ndarray,
        capture_t: float,
        *,
        camera_frame_id: Optional[int] = None,
    ) -> Tuple[bool, int]:
        """Synchronized with worker: pause processing overwrite during lock."""
        with self.tracker._lock:
            if camera_frame_id is not None:
                self.tracker._camera_id_hint = int(camera_frame_id)
            try:
                ok, n, m = self.tracker.lock_origin(frame, capture_t)
            finally:
                self.tracker._camera_id_hint = None
            snap = self.tracker._snap(m)
        with self._lock:
            self._latest = snap
            self._latest_id = -1  # force control to see new origin result
        return ok, n

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                item = self.queue.take(timeout=0.05)
                if item is None:
                    continue
                _seq, capture_t, frame, cam_id = item
                self.frames_consumed += 1
                # Skip processing if origin not ready — avoid overwriting failed lock
                if not self.tracker.has_origin():
                    continue
                with self.tracker._lock:
                    gen = self.tracker.origin_generation
                snap = self.tracker.process_frame(
                    frame, capture_t, camera_frame_id=cam_id
                )
                # Discard if lock_origin ran (failed or new) while we processed.
                with self.tracker._lock:
                    still = self.tracker.origin_generation == gen and self.tracker.origin_ok
                if not still:
                    continue
                with self._lock:
                    # Never overwrite a newer published measurement with an older result.
                    if self._latest is not None:
                        prev_cap = float(self._latest.measurement.capture_t)
                        new_cap = float(snap.measurement.capture_t)
                        if new_cap + 1e-9 < prev_cap:
                            self.tracker.stale_result_discarded_count += 1
                            snap.measurement.stale_result_discarded = True
                            snap.measurement.stale_result_discarded_count = (
                                self.tracker.stale_result_discarded_count
                            )
                            continue
                    self._latest = snap
        except Exception as e:
            tb = traceback.format_exc()
            self._alive = False
            self._error = repr(e)
            self._error_traceback = tb
            # Always surface the full traceback in process logs.
            print(f"wall_hover vision worker crashed:\n{tb}", flush=True)
            with self._lock:
                self._latest = TrackerSnapshot(
                    state=TrackingState.LOST,
                    measurement=Measurement(
                        valid=False,
                        reason=f"worker_exception:{e!r}",
                        tracking_state=TrackingState.LOST,
                        pose_mode=PoseMode.UNKNOWN,
                    ),
                    last_valid=None,
                    consecutive_failures=999,
                    time_since_last_valid=float("inf"),
                    soft_rekeys=0,
                    hard_resets=0,
                    recovered_matches=0,
                    state_reason="worker_crash",
                    origin_ok=False,
                )


class OriginalHardRekeyTracker:
    """Baseline: on fail, lock current and report synthetic ok x=0,y=0,s=1."""

    def __init__(self, matcher_path: str, min_ok: int = 8):
        from rise10 import Anchor, PluginRise

        gains = dict(
            target_px=0,
            kp=0.25,
            kv=0.12,
            kp_y=0.5,
            kv_y=0.2,
            ks=160.0,
            kvs=8.0,
            limit=30,
            thr_up=30,
            thr_down=40,
        )
        self.rise = PluginRise(matcher_path, **gains)
        self.anchor = Anchor(self.rise)
        self.min_ok = min_ok
        self.hard_resets = 0
        self.consecutive_failures = 0
        self.max_fail_streak = 0
        self.valid_count = 0
        self.synthetic_count = 0
        self.total = 0
        self.process_ms: List[float] = []

    def lock(self, frame: np.ndarray) -> int:
        return self.anchor.lock(frame)

    def update(self, frame: np.ndarray) -> Dict[str, Any]:
        t0 = time.monotonic()
        self.total += 1
        m = self.anchor.update(frame)
        if not m["ok"]:
            self.consecutive_failures += 1
            self.max_fail_streak = max(self.max_fail_streak, self.consecutive_failures)
            self.hard_resets += 1
            n_re = self.anchor.lock(frame)
            self.synthetic_count += 1
            m = dict(ok=True, x=0.0, y=0.0, s=1.0, n=n_re, synthetic=True)
        else:
            self.consecutive_failures = 0
            self.valid_count += 1
            m = dict(m, synthetic=False)
        self.process_ms.append(1000.0 * (time.monotonic() - t0))
        return m
