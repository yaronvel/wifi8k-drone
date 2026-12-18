"""Wall-hover vision: valid tracking only, bounded fallback, absolute vs relative pose.

Monocular (x,y,s) is image motion, not physical state. Scale may latch onto distant scenery.
Never invents ok measurements. Origin lock requires enough features.
"""
from __future__ import annotations

import importlib.util
import math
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
# Absolute chain quality — reject sparse local locks (e.g. 8 inliers / 4.5% coverage).
MIN_ABS_INLIERS = 12
MIN_ABS_COVERAGE = 0.08
MAX_ABS_REPROJ_PX = 6.0
MAX_CHAIN_UNCERTAINTY = 3.5
DETERIORATE_INLIERS = 20  # below this, try linked history before expensive wide

# Bounded-latency vision: prefer fresh frames over expensive recovery on stale images.
VISION_TARGET_PROCESSING_MS = 35.0
VISION_HARD_DEADLINE_MS = 80.0
# Live realtime path never starts wide matching (unbounded OpenCV). Offline replay may.
LIVE_ALLOW_WIDE_MATCH = False
CAMERA_BUFFER_DURATION_MS = 500.0
CAMERA_BUFFER_MAX_FRAMES = 20

# Independent local-reference recovery (not soft-rekey / not origin-linked).
LOCAL_ACQUIRE_DELAY_S = 0.30
LOCAL_VALIDATE_FRAMES = 3
LOCAL_MIN_FEATURES = 18
LOCAL_MIN_INLIERS = 12
LOCAL_MIN_COVERAGE = 0.08
LOCAL_MAX_REPROJ_PX = 5.0
LOCAL_MAX_ABS_THETA_DEG = 12.0
LOCAL_MIN_SHARPNESS = 35.0
LOCAL_MAX_MOTION_PX = 40.0
LOCAL_MAX_SCALE_DEV = 0.25
LOCAL_CANDIDATE_BUFFER = 8
LOCAL_MAX_RESETS = 3
LOCAL_MIN_RESET_INTERVAL_S = 1.5
# Declare an active LOCAL reference lost after N distinct failed match frames
# or after this many ms without a successful LOCAL measurement (fresh frames arriving).
LOCAL_MAX_CONSECUTIVE_FAILURES = 3
LOCAL_LOST_TIMEOUT_MS = 150.0
# NOTE: LOCAL_MIN_RESET_INTERVAL_S (1.5s) > TRACK_LOST_LAND_S (1.0s absolute watchdog).
# Searching/validating a replacement is allowed during cooldown; ACTIVATING a new
# independent LOCAL origin is blocked until the interval expires — often after land.
LOCAL_ABS_RECOVERY_INTERVAL_S = 0.40
LOCAL_ABS_RELOC_BUDGET_MS = 25.0
LOCAL_MATCH_BUDGET_MS = 45.0
LOCAL_ABS_RECOVERY_STREAK = 2
# Candidate lifecycle: age limits, failed-ID exclusion, recency scoring.
LOCAL_MAX_CANDIDATE_AGE_MS = 250.0
LOCAL_MAX_PENDING_AGE_MS = 500.0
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
SOFT_REKEY_MIN_SHARPNESS = LOCAL_MIN_SHARPNESS
SOFT_REKEY_MIN_FEATURES = LOCAL_MIN_FEATURES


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
    spatial_coverage: float = 0.0
    reprojection_error: float = float("nan")
    conf_x: float = 0.0
    conf_y: float = 0.0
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


def match_pair(
    matcher,
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    allow_wide: bool = True,
) -> Optional[Dict[str, Any]]:
    """Cheap path: LK/homography via fit. When allow_wide=False, skip wide template search."""
    try:
        if allow_wide:
            wide, x, y, H = matcher.fit(ref_gray, cur_gray)
        else:
            # Call track+fit pieces without wide: duplicate narrow path from wall_flow_v3.fit
            pair = matcher.track(ref_gray, cur_gray, False)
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
                    M, mask = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=2)
                    if M is None or mask.sum() < max(6, 0.55 * len(p)):
                        return None
                    x, y = p[mask.ravel() > 0], q[mask.ravel() > 0]
                    wide = False
                else:
                    wide = False
            else:
                M, mask = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=2)
                if M is None or mask.sum() < max(6, 0.55 * len(p)):
                    return None
                x, y = p[mask.ravel() > 0], q[mask.ravel() > 0]
                H = None
                wide = False
    except SystemExit:
        return None
    except Exception:
        return None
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
    )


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
        soft_rekey_below: int = 14,
        degraded_conf: float = 0.45,
        lost_after_fails: int = 3,
        min_origin_features: int = MIN_ORIGIN_FEATURES,
        match_budget_ms: float = MATCH_BUDGET_MS,
        offline_ignore_match_budget: bool = False,
    ):
        self.matcher = _load_matcher(matcher_path)
        self.history: Deque[FrameRecord] = deque(maxlen=history)
        self.min_ok = min_ok
        self.soft_rekey_below = soft_rekey_below
        self.degraded_conf = degraded_conf
        self.lost_after_fails = lost_after_fails
        self.min_origin_features = min_origin_features
        self.match_budget_ms = match_budget_ms
        # Offline/deterministic replay only: skip wall-clock match deadlines (production unchanged).
        self.offline_ignore_match_budget = bool(offline_ignore_match_budget)
        self._lock = threading.RLock()
        self.camera_buffer = CameraFrameBuffer()
        self.force_immediate_local = False
        self.immediate_local_reason = ""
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
        self.pose_to_origin = SimilarityPose()
        self.linked_to_origin = False
        # Whether the *current reference image* sits on an absolute chain to origin.
        # Survives temporary LOST so rematching that ref can restore ABSOLUTE pose.
        self.current_ref_linked = False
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

    def lock_origin(self, frame: np.ndarray, capture_t: float) -> Tuple[bool, int, Measurement]:
        """Acquire origin. Returns (ok, feature_count, measurement). Never fakes TRACKING."""
        with self._lock:
            # Always bump generation so in-flight worker publishes are discarded.
            self.origin_generation += 1
            g = _gray(frame)
            n = count_features(g)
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
            self.linked_to_origin = True
            self.current_ref_linked = True
            self.backup_ref_gray = None
            self.backup_ref_id = -1
            self.backup_ref_t = 0.0
            self.backup_pose_to_origin = SimilarityPose()
            self.backup_ref_linked = False
            self.backup_ref_status = ReferenceStatus.UNVALIDATED
            self._clear_soft_candidate("origin_lock", count_reject=False)
            self.chain_depth = 0
            self.chain_uncertainty = 0.0
            self._prev_theta_rad = None
            self.state = TrackingState.TRACKING
            self.state_reason = "origin_lock"
            self.ref_change_reason = "lock_origin"
            self.consecutive_failures = 0
            self.history.clear()
            sharp = image_sharpness(g)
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
                capture_t=capture_t,
                process_start=capture_t,
                process_end=time.monotonic(),
                frame_id=fid,
                measurement_id=self._meas_i,
                reference_id=fid,
                match_method="origin_lock",
                conf_x=1.0,
                conf_y=1.0,
                conf_s=0.5,
                conf_track=1.0,
                absolute_to_origin=True,
                pose_mode=PoseMode.ABSOLUTE,
                reason="origin_lock",
                tracking_state=TrackingState.TRACKING,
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
        t = time.monotonic() if now is None else float(now)
        return 1000.0 * max(0.0, t - float(capture_t))

    def _freshness_deadline_exceeded(self, capture_t: float, now: Optional[float] = None) -> bool:
        if self.offline_ignore_match_budget:
            return False
        return self._capture_age_ms(capture_t, now) > float(VISION_HARD_DEADLINE_MS)

    def _trigger_immediate_local(self, reason: str, loss_capture_t: float) -> None:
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
    ) -> None:
        """Central guarded promotion: only PROVEN primaries are installed here."""
        if int(frame_id) in self.soft_failed_candidate_set:
            # Hard guard: rejected frames can never become primary.
            self.history_promotion_attempted = True
            self.history_promotion_blocked = True
            self.history_promotion_block_reason = "rejected_frame_blocked"
            self.diag_history_promotions_blocked += 1
            return
        prev_id = int(self.current_ref_id)
        if stash_backup:
            self._stash_primary_as_backup()
        self.current_ref_gray = gray.copy()
        self.current_ref_id = int(frame_id)
        self.current_ref_t = float(capture_t)
        self.current_ref_status = ReferenceStatus.PROVEN
        self.pose_to_origin = pose_to_origin
        self.current_ref_linked = True
        self.linked_to_origin = True
        self.ref_change_reason = reason
        self._mark_history_status(frame_id, ReferenceStatus.PROVEN)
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
                }
            )
        if bump_soft_rekey:
            self.soft_rekeys += 1
            if chain_step > 0.0:
                self.chain_depth += 1
                self.chain_uncertainty = min(
                    MAX_CHAIN_UNCERTAINTY, self.chain_uncertainty + chain_step
                )

    def _candidate_quality_ok(
        self,
        *,
        sharpness: float,
        feature_count: int,
        hit: Dict[str, Any],
    ) -> Tuple[bool, str]:
        if sharpness < float(SOFT_REKEY_MIN_SHARPNESS):
            return False, "candidate_blur"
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
        return True, ""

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
        if fid in self.soft_failed_candidate_set:
            self.candidate_rejection_reason = "previously_failed_candidate"
            return False
        if self.soft_candidate is not None and self.soft_candidate.frame_id == fid:
            return False
        sharp = image_sharpness(gray)
        n_feat = count_features(gray)
        ok_q, why = self._candidate_quality_ok(sharpness=sharp, feature_count=n_feat, hit=hit)
        if not ok_q:
            self.candidate_rejection_reason = why
            if fid not in self.soft_failed_candidate_set:
                self.soft_failed_candidate_ids.append(fid)
                self.soft_failed_candidate_set.add(fid)
                self.diag_soft_candidates_rejected += 1
            self._mark_history_status(fid, ReferenceStatus.REJECTED)
            return False
        # Do not replace an in-progress candidate solely because soft-rekey stays true.
        if self.soft_candidate is not None:
            age = 1000.0 * max(0.0, capture_t - self.soft_candidate.capture_t)
            if age <= float(SOFT_REKEY_MAX_CANDIDATE_AGE_MS):
                self.candidate_rejection_reason = "candidate_already_pending"
                return False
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
        return True

    def _expire_soft_candidate_if_needed(self, capture_t: float) -> None:
        cand = self.soft_candidate
        if cand is None:
            return
        age = 1000.0 * max(0.0, float(capture_t) - float(cand.capture_t))
        if age > float(SOFT_REKEY_MAX_CANDIDATE_AGE_MS):
            self.diag_soft_candidates_expired += 1
            self._clear_soft_candidate("candidate_expired", count_reject=True)

    def _promote_soft_candidate(self, *, step_u: float) -> None:
        cand = self.soft_candidate
        if cand is None:
            return
        if cand.validation_streak < int(SOFT_REKEY_VALIDATION_STREAK):
            return
        self._set_primary_proven(
            gray=cand.gray,
            frame_id=cand.frame_id,
            capture_t=cand.capture_t,
            pose_to_origin=cand.pose_to_origin,
            reason=f"soft_rekey_promoted_{cand.nomination_reason}_{cand.frame_id}",
            stash_backup=True,
            bump_soft_rekey=True,
            chain_step=step_u,
            validation_count=int(cand.validation_streak),
        )
        self.candidate_promotion_reason = self.ref_change_reason
        self.diag_soft_candidates_promoted += 1
        self.soft_candidate = None
        self.candidate_rejection_reason = ""

    def _annotate_reference_roles(self, m: Measurement, capture_t: float) -> None:
        m.primary_reference_id = int(self.current_ref_id)
        m.primary_reference_status = self.current_ref_status.value
        m.backup_reference_id = int(self.backup_ref_id)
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
        ok_q, why = self._absolute_quality_ok(
            hit, self.chain_uncertainty + self._uncertainty_step(hit)
        )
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
        """Inexpensive LK against proven backup reference."""
        if (
            self.backup_ref_gray is None
            or self.backup_ref_id < 0
            or not self.backup_ref_linked
            or self.backup_ref_status != ReferenceStatus.PROVEN
        ):
            return None, self.current_ref_id, self.pose_to_origin
        if self.backup_ref_id == self.current_ref_id:
            return None, self.current_ref_id, self.pose_to_origin
        if self._budget_left_ms(budget_deadline) < MIN_LK_BUDGET_MS:
            return None, self.current_ref_id, self.pose_to_origin
        hit, _a = self._try_match(
            self.backup_ref_gray,
            g,
            allow_wide=False,
            ref_id=self.backup_ref_id,
            method="backup_lk",
            budget_deadline=budget_deadline,
            cand_log=cand_log,
            breakdown=breakdown,
            breakdown_key="backup_lk_ms",
        )
        if not self._hit_usable(hit, min_conf=0.25):
            return None, self.current_ref_id, self.pose_to_origin
        ok_q, why = self._absolute_quality_ok(
            hit, self.chain_uncertainty + self._uncertainty_step(hit)
        )
        if cand_log:
            cand_log[-1]["decision"] = why
        if not ok_q:
            return None, self.current_ref_id, self.pose_to_origin
        self._set_primary_proven(
            gray=self.backup_ref_gray,
            frame_id=self.backup_ref_id,
            capture_t=self.backup_ref_t,
            pose_to_origin=self.backup_pose_to_origin,
            reason=f"backup_recovery_{self.backup_ref_id}",
            stash_backup=False,
            bump_soft_rekey=True,
        )
        self.diag_backup_recoveries += 1
        return hit, self.current_ref_id, self.pose_to_origin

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

    def _hit_usable(self, hit: Optional[Dict[str, Any]], *, min_n: Optional[int] = None, min_conf: float = 0.20) -> bool:
        if hit is None:
            return False
        nmin = self.min_ok if min_n is None else min_n
        return hit["n"] >= nmin and hit["conf_track"] >= min_conf

    def _absolute_quality_ok(self, hit: Dict[str, Any], chain_u: float) -> Tuple[bool, str]:
        """Reject sparse / high-error absolute candidates (frame 43→44 style)."""
        if int(hit["n"]) < MIN_ABS_INLIERS:
            return False, f"reject_abs_inliers={hit['n']}<{MIN_ABS_INLIERS}"
        if float(hit["coverage"]) < MIN_ABS_COVERAGE:
            return False, f"reject_abs_coverage={hit['coverage']:.3f}<{MIN_ABS_COVERAGE}"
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
        hit = match_pair(self.matcher, ref_gray, cur_gray, allow_wide=allow_wide)
        dt = 1000.0 * (time.monotonic() - t0)
        breakdown[breakdown_key] = breakdown.get(breakdown_key, 0.0) + dt
        left = self._budget_left_ms(budget_deadline)
        if hit is None:
            decision = "no_match"
        elif not self._hit_usable(hit):
            decision = "reject_weak"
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

    def _local_activation_allowed(self, now_capture_t: Optional[float] = None) -> Tuple[bool, str]:
        """Whether a validated LOCAL candidate may become the active reference."""
        if self.local_reset_count >= LOCAL_MAX_RESETS:
            return False, "maximum_resets_reached"
        # Prefer capture-time clock so offline replay is independent of wall-clock speed.
        if self.local_last_reset_capture_t is not None and now_capture_t is not None:
            elapsed = float(now_capture_t) - float(self.local_last_reset_capture_t)
            if elapsed < float(LOCAL_MIN_RESET_INTERVAL_S):
                return False, "minimum_reset_interval"
        elif self.local_last_reset_t > 0.0:
            elapsed = time.monotonic() - float(self.local_last_reset_t)
            if elapsed < float(LOCAL_MIN_RESET_INTERVAL_S):
                return False, "minimum_reset_interval"
        return True, ""

    def _local_reset_cooldown_remaining_ms(self, now_capture_t: Optional[float] = None) -> Optional[float]:
        if self.local_last_reset_capture_t is not None and now_capture_t is not None:
            left = float(LOCAL_MIN_RESET_INTERVAL_S) - (
                float(now_capture_t) - float(self.local_last_reset_capture_t)
            )
            return max(0.0, 1000.0 * left)
        if self.local_last_reset_t <= 0.0:
            return 0.0
        left = float(LOCAL_MIN_RESET_INTERVAL_S) - (time.monotonic() - float(self.local_last_reset_t))
        return max(0.0, 1000.0 * left)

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
        """
        age_ms = None
        if self.local_last_success_capture_t is not None:
            age_ms = 1000.0 * max(0.0, float(capture_t) - float(self.local_last_success_capture_t))
        # Budget skips are not matching failures, but elapsed-time loss still applies.
        if budget_skipped:
            if age_ms is not None and age_ms >= float(LOCAL_LOST_TIMEOUT_MS):
                self._declare_local_lost(
                    fid,
                    capture_t,
                    reason=f"local_lost_no_local_success_{age_ms:.0f}ms_budget_skip",
                )
                return True
            return False
        self.local_rejection_reason = f"local_track_fail_{why}"
        if int(fid) == int(self.local_last_failure_fid):
            self.local_tracking_state = LocalTrackingState.LOCAL_DEGRADED.value
            return False
        self.local_last_failure_fid = int(fid)
        self.local_consecutive_failures += 1
        lost = self.local_consecutive_failures >= int(LOCAL_MAX_CONSECUTIVE_FAILURES)
        if age_ms is not None and age_ms >= float(LOCAL_LOST_TIMEOUT_MS):
            lost = True
        if lost:
            detail = (
                f"consecutive_failures_{self.local_consecutive_failures}"
                if self.local_consecutive_failures >= int(LOCAL_MAX_CONSECUTIVE_FAILURES)
                else f"no_local_success_{age_ms:.0f}ms"
            )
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
            if fr.sharpness < LOCAL_MIN_SHARPNESS * 0.5:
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
        """Remove candidates older than LOCAL_MAX_CANDIDATE_AGE_MS. Returns expired count."""
        kept: List[LocalCandidate] = []
        expired = 0
        for c in self.local_candidates:
            age = self._candidate_age_ms(c, now_capture_t)
            if age > LOCAL_MAX_CANDIDATE_AGE_MS:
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
        """Expire pending candidate that is too old. Returns True if expired."""
        pending = self.local_pending
        if pending is None:
            self.local_pending_age_ms = None
            return False
        age = self._candidate_age_ms(pending, now_capture_t)
        self.local_pending_age_ms = age
        if age <= LOCAL_MAX_PENDING_AGE_MS:
            return False
        self.local_pending = None
        self.local_pending_last_fid = -1
        self.local_validation_streak = 0
        self.local_acquisition_state = "SEARCHING"
        self._note_rejection("pending_candidate_expired", age, float(LOCAL_MAX_PENDING_AGE_MS))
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
        # Reject obvious blur / empty frames from the buffer.
        if sharp >= LOCAL_MIN_SHARPNESS * 0.5 and n_feat >= max(8, LOCAL_MIN_FEATURES // 2):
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

        def _consider(c: LocalCandidate) -> None:
            nonlocal best, best_quality, best_recency, best_final, eligible
            nonlocal saw_old, saw_pre_episode, saw_failed, saw_quality_fail, quality_reject
            if c.frame_id == exclude_id:
                return
            if c.frame_id in self.local_failed_candidate_set:
                saw_failed = True
                return
            age = self._candidate_age_ms(c, now_capture_t)
            if age > LOCAL_MAX_CANDIDATE_AGE_MS:
                saw_old = True
                return
            if loss_t is not None and c.capture_t < float(loss_t) - 1e-9:
                saw_pre_episode = True
                return
            if c.sharpness < LOCAL_MIN_SHARPNESS:
                saw_quality_fail = True
                quality_reject = ("insufficient_sharpness", c.sharpness, LOCAL_MIN_SHARPNESS)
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
            final = float(c.score) * recency * rel_boost
            better = False
            if best is None:
                better = True
            elif final > best_final + 1e-9:
                better = True
            elif abs(final - best_final) <= 1e-9 and c.capture_t > best.capture_t:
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
            return best, "", None, None, best_quality, best_recency, best_final

        # No prior eligible candidate: optionally park the current frame as pending
        # for validation against a *subsequent* distinct frame (never against itself).
        if (
            allow_current_as_pending
            and current_cand is not None
            and current_cand.frame_id == exclude_id
            and current_cand.frame_id not in self.local_failed_candidate_set
            and current_cand.sharpness >= LOCAL_MIN_SHARPNESS
            and current_cand.feature_count >= LOCAL_MIN_FEATURES
        ):
            # Age of current vs itself is 0 — eligible as pending seed only.
            recency = 1.0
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
        self, hit: Optional[Dict[str, Any]]
    ) -> Tuple[bool, str, Optional[float], Optional[float]]:
        if hit is None:
            return False, "matching_failed", None, None
        n = int(hit["n"])
        if n < LOCAL_MIN_INLIERS:
            return False, "insufficient_inliers", float(n), float(LOCAL_MIN_INLIERS)
        cov = float(hit["coverage"])
        if cov < LOCAL_MIN_COVERAGE:
            return False, "insufficient_spatial_coverage", cov, LOCAL_MIN_COVERAGE
        reproj = float(hit["reproj"])
        if reproj > LOCAL_MAX_REPROJ_PX:
            return False, "excessive_reprojection_error", reproj, LOCAL_MAX_REPROJ_PX
        theta = abs(float(np.degrees(hit["pose"].theta)))
        if theta > LOCAL_MAX_ABS_THETA_DEG:
            return False, "excessive_rotation", theta, LOCAL_MAX_ABS_THETA_DEG
        trans = max(abs(float(hit["x"])), abs(float(hit["y"])))
        if trans > LOCAL_MAX_MOTION_PX:
            return False, "excessive_translation", trans, float(LOCAL_MAX_MOTION_PX)
        scale_dev = abs(float(hit["s"]) - 1.0)
        if scale_dev > LOCAL_MAX_SCALE_DEV:
            return False, "excessive_scale_change", scale_dev, LOCAL_MAX_SCALE_DEV
        if float(hit["conf_track"]) < 0.30:
            return False, "matching_failed", float(hit["conf_track"]), 0.30
        return True, "ok", None, None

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
        self.local_validation_scale = float(hit["s"])

    def _compose_local_pose(self, hit_pose: SimilarityPose) -> SimilarityPose:
        """Express a match vs the current LOCAL ref in the linked LOCAL coordinate origin."""
        return self.local_pose_to_anchor.compose(hit_pose)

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
        self.local_coordinate_reset = bool(was_reacq and not linked)
        if linked and link_pose is not None:
            # T_origin←new = T_origin←prev ∘ T_prev←new  (supports chained linked replacements).
            self.local_pose_to_anchor = self.local_pose_to_anchor.compose(link_pose)
        else:
            # First acquisition or unlinked replacement → independent LOCAL origin.
            self.local_pose_to_anchor = SimilarityPose()
        self.local_active = True
        self.local_ref_gray = cand.gray.copy()
        self.local_ref_id = cand.frame_id
        self.local_ref_t = cand.capture_t  # reference age uses candidate capture time
        self.local_ref_score = cand.score
        self.local_reset_count += 1
        self.local_last_reset_t = time.monotonic()
        self.local_last_reset_capture_t = float(validate_capture_t)
        self.local_validation_streak = LOCAL_VALIDATE_FRAMES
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
        if was_reacq and linked:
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
        if self.local_validation_streak < LOCAL_VALIDATE_FRAMES:
            self.local_rejection_reason = ""
            self.local_rejection_value = float(self.local_validation_streak)
            self.local_rejection_threshold = float(LOCAL_VALIDATE_FRAMES)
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

        if not self._budget_remaining(budget_deadline):
            self.local_acquisition_state = "BLOCKED_BY_BUDGET"
            self.local_skipped_due_to_budget = True
            self.diag_budget_skips += 1
            self._note_rejection("insufficient_validation_budget", 0.0, float(LOCAL_RESERVED_BUDGET_MS))
            return None, 0

        # Reset limits block ACTIVATION only — still search/validate so diagnostics show
        # when a candidate would qualify but cannot become the active LOCAL origin yet.
        _ok_act, act_block = self._local_activation_allowed()
        if act_block:
            self.local_replacement_block_reason = act_block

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
            method="local_ref_lk",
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
        m.local_validation_required = LOCAL_VALIDATE_FRAMES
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
        seeking_local = (not self.local_active) and (
            abs_lost_ms >= 1000.0 * LOCAL_ACQUIRE_DELAY_S
            or self.force_immediate_local
            or self.local_reacquisition_started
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
            (not self.force_immediate_local)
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

        # --- 0) Active LOCAL reference: stabilize vs independent ref; abs recovery in background ---
        if self.local_active and self.local_ref_gray is not None:
            hit_l, a_l = self._match_local_ref(g, budget_deadline, cand_log, breakdown)
            attempts += a_l
            ok_l, why_l, _val_l, _thr_l = self._local_hit_ok(hit_l)
            # Periodic absolute recovery with a hard sub-budget so it cannot monopolize the frame.
            do_abs = (time.monotonic() - self.last_abs_recovery_attempt_t) >= LOCAL_ABS_RECOVERY_INTERVAL_S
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
                        hit_a, self.chain_uncertainty + self._uncertainty_step(hit_a)
                    )
                    if ok_q:
                        self.absolute_recovery_streak += 1
                    else:
                        self.absolute_recovery_streak = 0
                    if self.absolute_recovery_streak >= LOCAL_ABS_RECOVERY_STREAK and ok_q:
                        # Validated absolute recovery — drop local mode.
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
                self._note_local_match_success(fid, capture_t)
                self.consecutive_failures = 0
                self.last_usable_visual_capture_t = capture_t
                self._set_state(TrackingState.DEGRADED, "local_tracking")
                composed_l = self._compose_local_pose(hit_l["pose"])
                x_out, y_out, s_out = composed_l.as_xy_s()
                t_proc1 = time.monotonic()
                breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)
                self.local_budget_used_ms = breakdown.get("local_ref_ms")
                self.local_budget_allocated_ms = float(LOCAL_MATCH_BUDGET_MS)
                self._record_slowest_match(breakdown)
                self._finalize_frame_budget(t_proc0, budget_ms)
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
                    reference_id=self.local_ref_id,
                    reference_age_ms=1000.0 * max(0.0, capture_t - self.local_ref_t),
                    match_method="local_ref_lk",
                    inlier_count=int(hit_l["n"]),
                    spatial_coverage=float(hit_l["coverage"]),
                    reprojection_error=float(hit_l["reproj"]),
                    conf_x=float(hit_l["conf_x"]),
                    conf_y=float(hit_l["conf_y"]),
                    conf_s=float(hit_l["conf_s"]) * 0.5,
                    conf_track=float(hit_l["conf_track"]),
                    absolute_to_origin=False,
                    pose_mode=PoseMode.LOCAL,
                    reason="local_tracking",
                    tracking_state=self.state,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    theta_rad=float(composed_l.theta),
                    theta_deg=float(np.degrees(composed_l.theta)),
                    chain_depth=0,
                    chain_uncertainty=0.0,
                    candidate_log=cand_log,
                    selected_ref_id=self.local_ref_id,
                )
                self._annotate_local_fields(m, capture_t)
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
                return self._snap(m)
            # Budget skip: _try_match returns (None, 0). Only attempted matches count as failures.
            budget_skipped = bool(a_l == 0 and hit_l is None)
            lost = self._note_local_match_failure(
                fid, capture_t, why_l, budget_skipped=budget_skipped
            )
            if lost:
                seeking_local = True
                self.recovery_scheduling_mode = "RECOVERY_LOCAL_FIRST"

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
                composed_acq = self._compose_local_pose(hit_loc_early["pose"])
                x_acq, y_acq, s_acq = composed_acq.as_xy_s()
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
                    spatial_coverage=float(hit_loc_early["coverage"]),
                    reprojection_error=float(hit_loc_early["reproj"]),
                    conf_x=float(hit_loc_early["conf_x"]),
                    conf_y=float(hit_loc_early["conf_y"]),
                    conf_s=float(hit_loc_early["conf_s"]) * 0.5,
                    conf_track=float(hit_loc_early["conf_track"]),
                    absolute_to_origin=False,
                    pose_mode=PoseMode.LOCAL,
                    reason=(
                        "local_reference_reacquired_linked"
                        if self.local_replacement_linked_to_previous
                        else "local_reference_acquired"
                    ),
                    tracking_state=self.state,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    theta_rad=float(composed_acq.theta),
                    theta_deg=float(np.degrees(composed_acq.theta)),
                    candidate_log=cand_log,
                    selected_ref_id=self.local_ref_id,
                )
                self._annotate_local_fields(m, capture_t)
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
            # Absolute recovery gets its allocation plus any unused LOCAL reserved time.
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

        current_weak = (not self._hit_usable(hit)) or (
            hit is not None
            and (
                hit["n"] < DETERIORATE_INLIERS
                or float(hit["coverage"]) < MIN_ABS_COVERAGE
                or float(hit["conf_track"]) < self.degraded_conf
            )
        )

        # --- 2) Before expensive wide: try recent absolutely-linked history LK ---
        # Measurement may use unvalidated linked history; promotion requires PROVEN only.
        if current_weak and not self.absolute_skipped_due_to_budget:
            for rec in self._linked_history_candidates():
                if rec.frame_id == self.current_ref_id:
                    continue  # equivalent to current ref
                h2, a2 = self._try_match(
                    rec.gray,
                    g,
                    allow_wide=False,
                    ref_id=rec.frame_id,
                    method="history_lk",
                    budget_deadline=abs_deadline,
                    cand_log=cand_log,
                    breakdown=breakdown,
                    breakdown_key="history_lk_ms",
                )
                attempts += a2
                if not self._hit_usable(h2, min_conf=0.25):
                    continue
                ok_q, why = self._absolute_quality_ok(h2, self.chain_uncertainty + self._uncertainty_step(h2))
                cand_log[-1]["decision"] = why
                if not ok_q:
                    continue
                # Prefer history if stronger than current or current unusable.
                if (not self._hit_usable(hit)) or (
                    h2["n"] > (hit["n"] if hit else 0) + 2
                    or float(h2["coverage"]) > (float(hit["coverage"]) if hit else 0) + 0.02
                ):
                    hit = h2
                    method = "history_lk"
                    recovered = True
                    selected_ref = rec.frame_id
                    pose_base = rec.pose_from_origin
                    ref_linked = True
                    self.history_match_used = True
                    self.measurement_reference_status = rec.ref_status.value
                    if rec.ref_status == ReferenceStatus.PROVEN:
                        # Restore a previously proven reference (allowed).
                        self._set_primary_proven(
                            gray=rec.gray,
                            frame_id=rec.frame_id,
                            capture_t=rec.capture_t,
                            pose_to_origin=rec.pose_from_origin,
                            reason=f"restore_proven_history_{rec.frame_id}",
                            stash_backup=True,
                            bump_soft_rekey=True,
                        )
                        # Do not clear pending soft-rekey probation on history measurement.
                    else:
                        # Useful for measurement only — never establish PROVEN / never clear candidate.
                        self.history_promotion_attempted = True
                        self.history_promotion_blocked = True
                        self.history_promotion_block_reason = (
                            f"unvalidated_history_status_{rec.ref_status.value}"
                        )
                        self.diag_history_promotions_blocked += 1
                        cand_log[-1]["decision"] = (
                            f"measure_only_{rec.ref_status.value}_no_primary_promote"
                        )
                    break

        # --- 2b) Proven backup LK when primary/history still weak ---
        if (not self._hit_usable(hit)) and not self.absolute_skipped_due_to_budget:
            h_b, sel_b, pose_b = self._try_backup_lk(g, abs_deadline, cand_log, breakdown)
            if self._hit_usable(h_b):
                hit = h_b
                method = "backup_lk"
                recovered = True
                selected_ref = sel_b
                pose_base = pose_b
                ref_linked = True
                self.measurement_reference_status = ReferenceStatus.PROVEN.value
                # Backup restore already went through _set_primary_proven; keep candidate unless same id.

        # Absolute LK / history / backup counts as an absolute attempt when not budget-gated.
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
                if not self._hit_usable(hit) and not self.local_active:
                    self._trigger_immediate_local(
                        "wide_matching_skipped_prefer_fresh",
                        float(self.last_absolute_capture_t)
                        if self.last_absolute_capture_t is not None
                        else float(capture_t),
                    )
                    immediate_reason = "wide_matching_skipped_prefer_fresh"
                    seeking_local = True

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
                composed_acq = self._compose_local_pose(hit_loc["pose"])
                x_acq, y_acq, s_acq = composed_acq.as_xy_s()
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
                    spatial_coverage=float(hit_loc["coverage"]),
                    reprojection_error=float(hit_loc["reproj"]),
                    conf_x=float(hit_loc["conf_x"]),
                    conf_y=float(hit_loc["conf_y"]),
                    conf_s=float(hit_loc["conf_s"]) * 0.5,
                    conf_track=float(hit_loc["conf_track"]),
                    absolute_to_origin=False,
                    pose_mode=PoseMode.LOCAL,
                    reason=(
                        "local_reference_reacquired_linked"
                        if self.local_replacement_linked_to_previous
                        else "local_reference_acquired"
                    ),
                    tracking_state=self.state,
                    match_attempts=attempts,
                    latency_breakdown_ms=breakdown,
                    theta_rad=float(composed_acq.theta),
                    theta_deg=float(np.degrees(composed_acq.theta)),
                    candidate_log=cand_log,
                    selected_ref_id=self.local_ref_id,
                )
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
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.lost_after_fails:
                self._set_state(TrackingState.LOST, "persistent_match_fail")
                self.linked_to_origin = False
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
            ok_q, abs_reason = self._absolute_quality_ok(hit, self.chain_uncertainty + step_u)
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
                if self.local_active:
                    self._clear_local_reference(reason="absolute_restored")
                    abs_recovery_success = True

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
                match_method=hit["method"] + (f"+{method}" if recovered else ""),
                inlier_count=int(hit["n"]),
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
        if abs(s_out - 1.0) < 0.01 and abs(y_out) > 15:
            suppress.append("y_motion_with_stable_scale_ambiguous_altitude")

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
            spatial_coverage=float(hit["coverage"]),
            reprojection_error=float(hit["reproj"]),
            conf_x=float(hit["conf_x"]),
            conf_y=float(hit["conf_y"]),
            conf_s=float(hit["conf_s"]) * (1.0 if absolute else 0.3),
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

        # Soft rekey: nominate a probationary CANDIDATE instead of replacing PRIMARY.
        # Never soft-rekey onto wide-only matches. Never treat soft-rekey as a LOCAL origin.
        large_motion = abs(local_pose.tx) > 25.0 or abs(local_pose.ty) > 25.0
        if (
            absolute
            and composed is not None
            and conf_track >= self.degraded_conf
            and not hit.get("wide")
            and method in ("current_ref", "current_lk", "history_lk", "backup_lk")
            and selected_ref == self.current_ref_id
            and (hit["n"] < self.soft_rekey_below or large_motion)
        ):
            nom_reason = (
                "soft_rekey_thin_inliers"
                if hit["n"] < self.soft_rekey_below
                else "soft_rekey_large_motion"
            )
            self._nominate_soft_candidate(
                fid=fid,
                capture_t=capture_t,
                gray=g,
                composed=composed,
                hit=hit,
                reason=nom_reason,
            )

        # Validate pending soft-rekey candidate against this later frame (budget permitting).
        if absolute and composed is not None and not hit.get("wide"):
            self._validate_soft_candidate(
                g,
                fid,
                capture_t,
                primary_hit=hit if selected_ref == self.current_ref_id else None,
                primary_composed=composed if selected_ref == self.current_ref_id else None,
                budget_deadline=abs_deadline,
                cand_log=cand_log,
                breakdown=breakdown,
            )
            # Measurement still reflects the primary match; role IDs refreshed via freshness annotate.
            m.reference_change_reason = self.ref_change_reason
            self._annotate_reference_roles(m, capture_t)

        # Absolute pose success does NOT make this frame a PROVEN reference.
        hist_status = ReferenceStatus.UNVALIDATED
        if fid in self.soft_failed_candidate_set:
            hist_status = ReferenceStatus.REJECTED
        elif self.soft_candidate is not None and self.soft_candidate.frame_id == fid:
            hist_status = ReferenceStatus.CANDIDATE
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
        """Origin then linked history. Returns hit, method, relative_only, attempts, ref_id, pose_base."""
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
            if (
                hit is not None
                and hit["n"] >= self.min_ok
                and hit["conf_track"] >= 0.30
                and abs(hit["x"]) <= 120
                and abs(hit["y"]) <= 120
                and 0.5 <= hit["s"] <= 2.0
            ):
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

        recent = list(reversed(self.history))[:HISTORY_FALLBACK_MAX]
        linked = [
            r
            for r in recent
            if r.linked_to_origin
            and r.ref_status != ReferenceStatus.REJECTED
            and r.frame_id not in self.soft_failed_candidate_set
        ]
        proven_linked = [r for r in linked if r.ref_status == ReferenceStatus.PROVEN]
        other_linked = [r for r in linked if r.ref_status != ReferenceStatus.PROVEN]
        unlinked = [r for r in recent if not r.linked_to_origin]
        candidates = proven_linked + other_linked + unlinked
        for rec in candidates:
            if rec.frame_id == self.current_ref_id:
                continue
            hit, a = self._try_match(
                rec.gray,
                g,
                allow_wide=HISTORY_ALLOW_WIDE,
                ref_id=rec.frame_id,
                method="history_reloc_lk",
                budget_deadline=budget_deadline,
                cand_log=cand_log,
                breakdown=breakdown,
                breakdown_key="history_reloc_ms",
            )
            attempts += a
            if hit is None or hit["n"] < self.min_ok or hit["conf_track"] < 0.30:
                continue
            if abs(hit["x"]) > 120 or abs(hit["y"]) > 120 or hit["s"] < 0.5 or hit["s"] > 2.0:
                continue
            if rec.linked_to_origin and rec.pose_from_origin is not None:
                ok_q, why = self._absolute_quality_ok(
                    hit, self.chain_uncertainty + self._uncertainty_step(hit)
                )
                cand_log[-1]["decision"] = why
                if not ok_q:
                    continue
                self.history_match_used = True
                self.measurement_reference_status = rec.ref_status.value
                if rec.ref_status == ReferenceStatus.PROVEN:
                    self._set_primary_proven(
                        gray=rec.gray,
                        frame_id=rec.frame_id,
                        capture_t=rec.capture_t,
                        pose_to_origin=rec.pose_from_origin,
                        reason=f"relocalize_restore_proven_{rec.frame_id}",
                        stash_backup=True,
                        bump_soft_rekey=False,
                    )
                    return hit, "history_relocalize", False, attempts, rec.frame_id, rec.pose_from_origin
                # Absolute measurement via unvalidated history — do not promote or clear candidate.
                self.history_promotion_attempted = True
                self.history_promotion_blocked = True
                self.history_promotion_block_reason = (
                    f"unvalidated_reloc_status_{rec.ref_status.value}"
                )
                self.diag_history_promotions_blocked += 1
                cand_log[-1]["decision"] = "measure_only_no_primary_promote"
                return (
                    hit,
                    "history_measure_unvalidated",
                    False,
                    attempts,
                    rec.frame_id,
                    rec.pose_from_origin,
                )
            self.ref_change_reason = f"relative_only_via_frame_{rec.frame_id}"
            cand_log[-1]["decision"] = "accept_relative_only"
            self._boost_relative_support(
                rec.frame_id,
                inliers=int(hit.get("n", 0)),
                coverage=float(hit.get("coverage", 0.0)),
                reproj=float(hit.get("reproj", 99.0)),
            )
            return hit, "history_relative_only", True, attempts, rec.frame_id, pose_base
        return None, "relocalize_failed", True, attempts, self.current_ref_id, pose_base

    def clear_origin(self) -> None:
        with self._lock:
            self.origin_ok = False
            self.origin_gray = None
            self.current_ref_gray = None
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
