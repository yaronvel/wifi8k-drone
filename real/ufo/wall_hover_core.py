"""Deterministic wall-hover flight core: pure state transitions, no I/O.

Production runtime and offline replay both call FlightCore.tick().
Camera, vision worker, UDP, disk and Git stay outside this module.
"""
from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from statistics import median
from typing import Any, Deque, Dict, List, Optional, Tuple

from wall_hover_vision import PoseMode, TrackingState


# Timing (do not raise to paper over bugs)
CONTROL_PERIOD_S = 0.02
# Default HOLD cap on |throttle change| from one camera frame to the next.
# Override with env MAX_THR_CHANGE (absolute stick units, >= 0).
THR_SLEW_PER_DECISION = 20
MEASUREMENT_STALE_MS = 250.0
TRACK_LOST_LAND_S = 1.0
REF_ACQUIRE_TIMEOUT_S = 8.0
POST_ARM_VALIDATE_S = 1.0  # fresh absolute meas required after arm; same scale as loss watchdog
STOP_CLIMB_Y_LOCK_TIMEOUT_S = 0.2  # fallback Y-lock if y has not settled; no absolute/fresh requirement
STOP_CLIMB_ENABLE_Y_S = 0.5  # clear ignore_y + assume liftoff this long after STOP_CLIMB entry
# Abort when accepted control scale jumps by more than this fraction in one update
# (catches broken local-rematch / carry-seed scale rewrites).
SCALE_JUMP_ABORT_FRAC = 0.10
# Degraded hover: continue LOCAL/RELATIVE stabilization after absolute timeout.
# Independent of TRACK_LOST_LAND_S — do not substitute usable-visual age for absolute age.
DEGRADED_HOVER_VISUAL_LOST_S = 1.0
DEGRADED_HOVER_RELATIVE_ONLY_MAX_S = 4.0
DEGRADED_HOVER_MAX_DISPLACEMENT_PX = 250.0
DEGRADED_HOVER_MAX_UNCERTAINTY = 40.0
DEGRADED_HOVER_MIN_STREAK = 2
DEGRADED_HOVER_UNCERTAINTY_PER_REL = 0.35
DEGRADED_HOVER_UNCERTAINTY_PER_LOCAL_RESET = 2.5
DEGRADED_HOVER_UNCERTAINTY_PER_LOCAL = 0.05
# Exact production arm gesture (wall_hover.arm_motors): thr byte, duration seconds
ARM_STEPS: Tuple[Tuple[int, float], ...] = ((0, 1.0), (255, 0.35), (128, 1.0))
ARM_TOTAL_S = sum(d for _, d in ARM_STEPS)

# Stability: consecutive *new* qualifying measurements (not empty control ticks)
# At 20 FPS, VY_LOCK_STREAK=4 ≈ 0.2s; HOVER_CONFIRM_STREAK=12 ≈ 0.6s
HOVER_CONFIRM_STREAK = 12
# Independent NEW absolute observations with |y|>=LIFT_PX required for liftoff
# (a single peak spike must not permanently satisfy the displacement gate).
LIFT_EVIDENCE_STREAK = 4

# Vertical reversal (signed image-y rate): climb = +vy, descent = −vy.
# Hysteresis avoids counting zero-cross chatter as a sustained climb→descent transition.
VY_REVERSAL_HYST_PX_S = 18.0
VY_REVERSAL_STREAK = 3
# Reject altitude-lock candidates during obvious image rotation (pitch≈altitude ambiguity).
ALT_LOCK_MAX_ABS_DTHETA_DEG = 8.0
ALT_LOCK_Y_HISTORY = 8


class Phase(str, Enum):
    WAITING_FOR_REFERENCE = "wait_ref"
    ARMING = "arming"
    POST_ARM_VALIDATION = "post_arm"
    TAKEOFF = "takeoff"
    TAKEOFF_WALL = "takeoff_wall"
    COAST_CLIMB = "coast_climb"
    STOP_CLIMB = "stop_climb"
    HOLD = "hold"
    DEGRADED_HOVER = "degraded_hover"
    LAND = "land"


# One-way flight progression rank (higher = later). TAKEOFF and TAKEOFF_WALL share a rank.
# STOP_CLIMB / HOLD / DEGRADED_HOVER are peer hover modes (free lateral moves).
_PHASE_RANK = {
    Phase.WAITING_FOR_REFERENCE: 0,
    Phase.ARMING: 1,
    Phase.POST_ARM_VALIDATION: 2,
    Phase.TAKEOFF: 3,
    Phase.TAKEOFF_WALL: 3,
    Phase.COAST_CLIMB: 4,
    Phase.STOP_CLIMB: 5,
    Phase.HOLD: 6,
    Phase.DEGRADED_HOVER: 6,
    Phase.LAND: 7,
}
_HOVER_PEER_PHASES = frozenset({Phase.STOP_CLIMB, Phase.HOLD, Phase.DEGRADED_HOVER})


class MeasEventKind(str, Enum):
    NEW_VALID = "NEW_VALID_MEASUREMENT"
    NEW_INVALID = "NEW_INVALID_MEASUREMENT"
    NO_NEW_BUT_FRESH = "NO_NEW_MEASUREMENT_BUT_PREVIOUS_STILL_FRESH"
    STALE = "STALE_MEASUREMENT"
    WORKER_FAILED = "WORKER_FAILED"
    NONE = "NONE"  # before any measurement


class SafetyAction(str, Enum):
    NONE = "none"
    EMERGENCY = "emergency"
    LAND = "land"


# LAND decisions that are planned endings (user key, flight time over) keep the soft land
# sequence; every other LAND is an abort and cuts the motors at once.
PLANNED_LAND_REASONS = ("key: land", "time is up")


def is_abort_reason(reason) -> bool:
    return str(reason or "") not in PLANNED_LAND_REASONS


@dataclass
class ExternalEvents:
    """Inputs for one control tick (deterministic)."""

    key: Optional[bytes] = None  # b" " emergency, other = land
    new_frame: bool = False
    frame_capture_t: Optional[float] = None
    # Vision: at most one newly consumed measurement this tick
    new_snap: Any = None  # TrackerSnapshot | None
    # Cached latest snap for freshness checks (not re-consumed)
    latest_snap: Any = None
    worker_ok: bool = True
    origin_lock_result: Optional[Tuple[bool, int]] = None  # set when attempting lock this tick


@dataclass
class FlightConfig:
    climb_thr: float = 37.5
    climb_give_up: float = 25.0
    y_climb_px: float = 10.0
    lift_px: float = 20.0
    stop_climb_after_s: float = 0.5
    stop_climb_thr: int = -20
    float_thr: int = 12
    # Hard thr offset bounds outside takeoff (stick units from 128).
    thr_min_after_takeoff: int = -40
    thr_max_after_takeoff: int = 40
    vy_lock_thresh: float = 12.0
    vy_lock_streak: int = 4
    alt_lock_give_up_s: float = 8.0
    close_start: float = 1.05
    close_step: int = 10  # 0.8× prior 12
    close_step_s: float = 0.12
    close_max_extra: int = 204  # 0.8× prior 255
    close_settle_ds: float = 0.04
    close_vs_relief: float = -0.08
    # Velocity-aware release of accumulated close_extra once approach reverses.
    close_release_vs_start: float = -0.03
    close_release_vs_fast: float = -0.20
    close_release_rate_slow: float = 150.0  # stick units / s
    close_release_rate_fast: float = 800.0  # stick units / s
    close_resume_vs: float = 0.05  # hysteresis: clear approach again before re-escalate
    takeoff_roll_gain: float = 1.0
    takeoff_pitch_gain: float = 1.6  # 0.8× prior 2.0
    takeoff_roll_limit: int = 35
    close_roll_limit: int = 12
    takeoff_close_step: int = 19  # 0.8× prior 24
    debug_roll_zero: bool = False
    # Attitude thr compensation (separate from altitude PD); applied in COAST/STOP/HOLD.
    att_thr_boost_max: float = 9.0
    # Relative-only damping while absolute is lost (never for lock/hover).
    rel_damp_kv: float = 0.10
    rel_damp_kvs: float = 24.0  # 0.8× prior 30 (was 10 before 3x)
    rel_damp_min_inliers: int = 15
    rel_damp_max_age_ms: float = 250.0
    rel_damp_min_conf: float = 0.20
    # Kept for log/config compatibility; local PD now uses the same limits as absolute.
    local_pd_limit_scale: float = 1.0
    local_ignore_y: bool = False
    hold_secs: float = 120.0
    want_fly: bool = True
    persist_trim: bool = False
    stale_ms: float = MEASUREMENT_STALE_MS
    track_lost_s: float = TRACK_LOST_LAND_S
    # When False: never land / enter degraded-hover solely because absolute pose
    # to origin went stale (LOCAL/relative continue). Camera-freeze checks remain.
    absolute_watchdog: bool = False
    ref_timeout_s: float = REF_ACQUIRE_TIMEOUT_S
    post_arm_s: float = POST_ARM_VALIDATE_S
    arm_steps: Tuple[Tuple[int, float], ...] = ARM_STEPS
    hover_confirm_streak: int = HOVER_CONFIRM_STREAK
    lift_evidence_streak: int = LIFT_EVIDENCE_STREAK
    # Continuous unreliable vision during takeoff means the aircraft left the reference.
    # After this long, start the climb transition. It does not land.
    unconfirmed_takeoff_abort_s: float = 0.35
    # Jump liftoff: an absolute image jump of >= jump_liftoff_px within jump_liftoff_window_s,
    # followed by visual degradation within jump_liftoff_degrade_s, is the drone leaving the
    # ground with motion blur (20261216-140304: ~11 px in 0.1 s, then LOST). It starts the
    # same climb transition immediately. Slow ground drift (140227: ~4 px/s) is not a jump;
    # sustained vision loss still starts the climb after unconfirmed_takeoff_abort_s.
    jump_liftoff_px: float = 6.0
    jump_liftoff_window_s: float = 0.25
    jump_liftoff_degrade_s: float = 0.3
    # Degraded hover bounds (absolute loss with usable LOCAL/RELATIVE).
    degraded_visual_lost_s: float = DEGRADED_HOVER_VISUAL_LOST_S
    degraded_relative_only_max_s: float = DEGRADED_HOVER_RELATIVE_ONLY_MAX_S
    degraded_max_displacement_px: float = DEGRADED_HOVER_MAX_DISPLACEMENT_PX
    degraded_max_uncertainty: float = DEGRADED_HOVER_MAX_UNCERTAINTY
    degraded_min_streak: int = DEGRADED_HOVER_MIN_STREAK


@dataclass
class FlightState:
    phase: Phase = Phase.WAITING_FOR_REFERENCE
    t0: float = 0.0
    end_mono: float = 0.0
    origin_locked: bool = False
    armed: bool = False
    arm_i: int = 0
    arm_step_t0: float = 0.0
    arm_complete_t: Optional[float] = None
    post_arm_ok: bool = False
    takeoff_t0: Optional[float] = None
    climb_t: Optional[float] = None
    # Irreversible: first exit from TAKEOFF/TAKEOFF_WALL into the climb transition.
    # Never cleared during the same flight (tracking loss, y near zero, sign flip, etc.).
    initial_climb_started: bool = False
    lifted: bool = False  # physical liftoff confirmed (independent of initial_climb_started)
    lift_t: Optional[float] = None
    stopping: bool = False
    hover_thr: Optional[int] = None
    ramp: int = 0
    alt_locked: bool = False
    alt_lock_t: Optional[float] = None
    confirmed_hover: bool = False
    ignore_y: bool = True
    # STOP_CLIMB → Y-lock fallback (timer starts once on first entry; not restarted).
    stop_climb_enter_t: Optional[float] = None
    y_lock_reason: str = ""
    y_lock_timeout_pending: bool = False
    y_lock_timeout_source: str = ""  # "new" | "cached" | ""
    y_lock_timeout_meas_age_ms: float = float("nan")
    y_lock_timeout_frame_id: int = -1
    # Lateral command diagnostics (distinguish saturation / close-roll clamp / tx lag).
    roll_limit_mode: str = ""
    roll_limit_value: int = 0
    roll_saturated: bool = False
    roll_before_limit: int = 0
    cmd_tx_roll_delta: int = 0
    last_invalid_phase_transition: str = ""
    # Separate streaks for alt-lock vs hover confirm (count NEW measurements only)
    alt_lock_meas_streak: int = 0
    hover_confirm_meas_streak: int = 0
    # Altitude-lock diagnostics / helpers (independent of confirmed_hover)
    vertical_reversal_detected: bool = False
    alt_lock_candidate: bool = False
    altitude_lock_rejection_reason: str = ""
    calm_y_samples: List[float] = field(default_factory=list)
    vy_signed_hist: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=24))
    vy_pos_streak: int = 0  # sustained +vy (image down / climb-like)
    vy_neg_streak: int = 0  # sustained −vy (image up / descent-like)
    saw_sustained_pos_vy: bool = False
    close_since: Optional[float] = None
    close_extra: int = 0  # applied integer (synced from close_extra_f)
    close_extra_f: float = 0.0  # fractional accumulator for smooth release
    close_peak_s: float = 1.0
    close_relieved: bool = False
    close_last_step_t: Optional[float] = None
    close_last_decay_t: Optional[float] = None
    close_last_meas_capture_t: Optional[float] = None  # gate escalate to new captures only
    close_release_rate: float = 0.0
    close_release_reason: str = ""
    close_extra_before_release: float = 0.0
    pitch_before_close_extra: int = 0
    pitch_after_close_extra: int = 0
    # Watchdog: capture time of last usable absolute measurement (not read time)
    last_usable_capture_t: Optional[float] = None
    last_usable_mono: Optional[float] = None
    # Require measurements strictly after this capture/mono for post-arm
    min_usable_capture_t: float = 0.0
    # Observation estimates independent of control error
    obs_x: float = 0.0
    obs_y: float = 0.0
    obs_s: float = 1.0
    obs_n: int = 0
    obs_vy: float = 0.0
    obs_vx: float = 0.0
    obs_vs: float = 0.0
    last_obs_x: Optional[float] = None
    last_obs_y: Optional[float] = None
    last_obs_s: Optional[float] = None
    last_obs_capture_t: Optional[float] = None
    scale_jump_abort: bool = False
    scale_jump_abort_detail: str = ""
    y_baseline: float = 0.0
    # Cached *base* PD stick offsets (never include close_extra / phase thr)
    cmd_roll: int = 0
    cmd_pitch: int = 0
    # Last pitch commanded while conf_s > 0; held when edge-normal/scale drops out.
    last_scale_pitch: Optional[int] = None
    cmd_thr_pd: int = 0  # altitude thr correction only (HOLD)
    cmd_thr_att: int = 0  # attitude thr compensation (COAST/STOP/HOLD)
    cmd_info: Dict[str, float] = field(default_factory=dict)
    cmd_fresh: bool = False
    # Freeze last emitted thr/pitch/roll until a successful current≠ref match.
    held_roll: int = 0
    held_pitch: int = 0
    held_thr: int = 0
    # Throttle actually emitted on the previous decision. None until the first one.
    last_decision_thr: Optional[int] = None
    # Latest camera/measurement frame seen by the controller. -1 until one arrives.
    last_meas_frame_id: int = -1
    # Frame id whose throttle window is currently open, and the throttle that
    # window is measured from (the previous frame's emitted throttle).
    thr_limit_frame_id: int = -1
    thr_frame_base: Optional[int] = None
    sticks_hold_active: bool = False
    sticks_hold_reason: str = ""
    relative_damping_active: bool = False
    local_tracking_active: bool = False
    local_just_accepted: bool = False
    last_local_usable_capture_t: Optional[float] = None
    attitude_suppress_reason: str = ""
    thr_phase_base: float = 0.0
    flight_events: List[Dict[str, Any]] = field(default_factory=list)
    # Mirrored local diagnostics for CSV
    local_reference_id: int = -1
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
    local_reference_age_ms: float = 0.0
    # Elapsed-time bases (capture/mono domain used by vision submit).
    diag_last_absolute_capture_t: Optional[float] = None
    diag_last_usable_visual_capture_t: Optional[float] = None
    diag_local_ref_t: Optional[float] = None
    # Extended LOCAL acquisition diagnostics (None = not evaluated).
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
    local_validation_required: int = 3
    frame_processing_budget_ms: Optional[float] = None
    absolute_matching_duration_ms: Optional[float] = None
    absolute_relocalization_duration_ms: Optional[float] = None
    local_candidate_selection_duration_ms: Optional[float] = None
    local_validation_duration_ms: Optional[float] = None
    budget_remaining_before_local_ms: Optional[float] = None
    budget_remaining_after_local_ms: Optional[float] = None
    local_skipped_due_to_budget: bool = False
    local_acquisition_attempt_count: int = 0
    # Relative damping velocity state (independent of absolute obs)
    rel_last_capture_t: Optional[float] = None
    rel_last_x: Optional[float] = None
    rel_last_y: Optional[float] = None
    rel_last_s: Optional[float] = None
    rel_vx: float = 0.0
    rel_vy: float = 0.0
    rel_vs: float = 0.0
    # Climb / liftoff evidence (NEW observations only; not historical peak alone)
    climb_peak_abs_y: float = 0.0
    climb_lift_streak: int = 0
    climb_sign: float = 0.0  # sign of first climb cue; inconsistent signs reset evidence
    t_lift_evidence: Optional[float] = None
    # Unconfirmed takeoff visual-degradation timer (None = healthy / not yet degrading)
    unconfirmed_degrade_t: Optional[float] = None
    jump_hist: List[Tuple[float, float, float]] = field(default_factory=list)  # (now, x, y)
    jump_seen_t: Optional[float] = None
    jump_liftoff: bool = False
    meas_kind: MeasEventKind = MeasEventKind.NONE
    # Camera arrival time in the same clock domain as `now` (receipt / virtual frame time;
    # production typically has no separate sensor-exposure timestamp).
    last_frame_mono: float = 0.0
    reason: Optional[str] = None
    safety: SafetyAction = SafetyAction.NONE
    tick_id: int = 0
    # Bookkeeping for benchmarks
    t_ref: Optional[float] = None
    t_arm_done: Optional[float] = None
    t_post_arm_ok: Optional[float] = None
    t_climb: Optional[float] = None
    t_alt_lock: Optional[float] = None
    t_hover: Optional[float] = None
    t_track_loss: Optional[float] = None
    t_land_decision: Optional[float] = None
    t_safe_abort: Optional[float] = None
    # Degraded hover (LOCAL/RELATIVE stabilization after absolute timeout).
    degraded_hover_active: bool = False
    degraded_hover_enter_t: Optional[float] = None
    degraded_hover_entry_reason: str = ""
    degraded_hover_exit_reason: str = ""
    degraded_hover_duration_ms: float = 0.0
    active_control_source: str = "NONE"  # ABSOLUTE | LOCAL | RELATIVE | NONE
    reliable_visual_streak: int = 0
    last_reliable_visual_capture_t: Optional[float] = None
    last_reliable_visual_id: int = -1
    reliable_visual_age_ms: float = float("inf")
    relative_only_enter_t: Optional[float] = None
    relative_only_duration_ms: float = 0.0
    accumulated_relative_displacement: float = 0.0
    accumulated_tracking_uncertainty: float = 0.0
    landing_trigger_reason: str = ""
    _degraded_prev_rel_xy: Optional[Tuple[float, float]] = None
    _degraded_prev_local_reset_count: int = 0
    _degraded_phase_before: Optional[Phase] = None


@dataclass
class TickDecision:
    phase: Phase
    # Absolute stick bytes 0..255 (production arm + flight use this form)
    stick_bytes: Tuple[int, int, int, int]  # roll, pitch, thr, yaw
    reason: Optional[str]
    safety: SafetyAction
    meas_kind: MeasEventKind
    # Relative offsets for logging (± from 128)
    req_roll: int
    req_pitch: int
    req_thr: int
    m_ok: bool
    obs: Dict[str, float]
    info: Dict[str, float]
    ignore_y: bool
    armed: bool
    hover_thr: Optional[int]
    close_extra: int
    alt_lock_streak: int
    hover_streak: int
    confirmed_hover: bool
    note: Optional[str] = None
    save_reference: bool = False
    save_local_reference: bool = False
    start_arming: bool = False
    # Soft-lock origin was attempted
    try_origin_lock: bool = False


def _meas_usable(meas, now: float, stale_ms: float, min_capture_t: float) -> bool:
    if meas is None:
        return False
    if not meas.usable_for_absolute_pd(now, stale_ms):
        return False
    if meas.capture_t <= min_capture_t:
        return False
    return True


def classify_measurement(
    *,
    now: float,
    new_snap,
    latest_snap,
    worker_ok: bool,
    stale_ms: float,
    min_capture_t: float,
) -> MeasEventKind:
    if not worker_ok:
        return MeasEventKind.WORKER_FAILED
    if new_snap is not None:
        m = new_snap.measurement
        if _meas_usable(m, now, stale_ms, min_capture_t):
            return MeasEventKind.NEW_VALID
        return MeasEventKind.NEW_INVALID
    snap = latest_snap
    if snap is None:
        return MeasEventKind.NONE
    m = snap.measurement
    if _meas_usable(m, now, stale_ms, min_capture_t):
        return MeasEventKind.NO_NEW_BUT_FRESH
    return MeasEventKind.STALE


def is_visual_stability_evidence(snap, st: FlightState, cfg: FlightConfig) -> bool:
    """Fresh absolute or local observation that counts toward visual hover stability."""
    if snap is None:
        return False
    if snap.state != TrackingState.TRACKING:
        return False
    meas = snap.measurement
    if meas is None or not meas.valid:
        return False
    pose = getattr(meas, "pose_mode", None)
    abs_ok = pose == PoseMode.ABSOLUTE and bool(getattr(meas, "absolute_to_origin", False))
    local_ok = pose == PoseMode.LOCAL
    if not abs_ok and not local_ok:
        return False
    return (
        abs(st.obs_vx) <= cfg.vy_lock_thresh
        and abs(st.obs_vy) <= cfg.vy_lock_thresh
        and abs(st.obs_vs) <= 0.15
    )


class FlightCore:
    """Reusable deterministic controller."""

    def __init__(self, ctrl, cfg: FlightConfig, fence_fn=None):
        self.ctrl = ctrl
        self.cfg = cfg
        self.fence_fn = fence_fn
        self.state = FlightState()

    def begin(self, now: float) -> None:
        st = self.state
        st.t0 = now
        st.end_mono = now + self.cfg.ref_timeout_s + ARM_TOTAL_S + self.cfg.climb_give_up + self.cfg.alt_lock_give_up_s + self.cfg.hold_secs
        st.phase = Phase.WAITING_FOR_REFERENCE
        st.stop_climb_enter_t = None
        st.y_lock_reason = ""
        st.y_lock_timeout_pending = False
        st.y_lock_timeout_source = ""
        st.y_lock_timeout_meas_age_ms = float("nan")
        st.y_lock_timeout_frame_id = -1
        st.roll_limit_mode = ""
        st.roll_limit_value = 0
        st.roll_saturated = False
        st.roll_before_limit = 0
        st.cmd_tx_roll_delta = 0
        st.alt_locked = False
        st.y_baseline = 0.0
        st.last_scale_pitch = None
        st.last_decision_thr = None
        st.last_meas_frame_id = -1
        st.thr_limit_frame_id = -1
        st.thr_frame_base = None
        self.ctrl.reset_motion()

    def init_post_arm_for_replay(self, now: float, *, origin_capture_t: Optional[float] = None) -> None:
        """Offline-only: place core in post-arm TAKEOFF. Never used by production runtime."""
        st = self.state
        cap = now if origin_capture_t is None else float(origin_capture_t)
        st.origin_locked = True
        st.armed = True
        st.post_arm_ok = True
        st.phase = Phase.TAKEOFF
        st.takeoff_t0 = now
        st.t_ref = 0.0
        st.t_arm_done = 0.0
        st.t_post_arm_ok = 0.0
        st.last_usable_mono = now
        st.last_usable_capture_t = cap
        st.last_frame_mono = now
        st.min_usable_capture_t = -1.0
        st.end_mono = now + self.cfg.climb_give_up + self.cfg.alt_lock_give_up_s + self.cfg.hold_secs

    def _establish_y_lock(
        self,
        st: FlightState,
        cfg: FlightConfig,
        now: float,
        *,
        y_target: float,
        reason: str,
        sample_note: str,
    ) -> str:
        """Apply altitude/Y lock using the same controller reset path as normal calm lock."""
        st.y_baseline = float(y_target)
        st.alt_locked = True
        st.alt_lock_t = now
        st.t_alt_lock = now - st.t0
        st.ignore_y = False
        st.alt_lock_candidate = False
        st.altitude_lock_rejection_reason = ""
        st.y_lock_reason = reason
        st.y_lock_timeout_pending = False
        if not str(reason).startswith("stop_climb_timeout"):
            st.y_lock_timeout_source = ""
            st.y_lock_timeout_meas_age_ms = float("nan")
            st.y_lock_timeout_frame_id = -1
        # Avoid derivative / PD spikes when y feedback first enables.
        self.ctrl.reset_motion()
        st.obs_vx = st.obs_vy = st.obs_vs = 0.0
        st.last_obs_capture_t = None
        st.last_obs_x = st.last_obs_y = st.last_obs_s = None
        self._prev_pd_capture = None
        st.end_mono = now + cfg.hold_secs
        if st.hover_thr is None:
            st.hover_thr = cfg.float_thr
        bad = self._set_phase(st, Phase.HOLD)
        st.hover_confirm_meas_streak = 0
        st.confirmed_hover = False
        rev = " after vertical reversal" if st.vertical_reversal_detected else ""
        note = (
            f"altitude reference established y_baseline={st.y_baseline:+.1f} "
            f"({sample_note}, reason={reason}){rev}"
        )
        if bad:
            note = note + "; " + bad
        return note

    def _terminate(self, st: FlightState, now: float, reason: str, safety: SafetyAction) -> None:
        st.reason = reason
        st.safety = safety
        st.t_land_decision = now - st.t0
        st.landing_trigger_reason = str(reason or "")
        if safety == SafetyAction.LAND:
            # Land is terminal for the flight controller. The runtime keeps
            # sending the land command; later ticks must not resume hover.
            st.phase = Phase.LAND
        if st.degraded_hover_active and safety == SafetyAction.LAND:
            st.degraded_hover_exit_reason = st.degraded_hover_exit_reason or f"land:{reason}"
        if "no usable" in reason or "tracking" in reason or "measurement" in reason or "reference loss" in reason or "camera freeze" in reason:
            if st.t_track_loss is None:
                st.t_track_loss = now - st.t0

    def _abs_age_s(self, st: FlightState, now: float) -> Optional[float]:
        """Seconds since capture of last usable absolute observation (same clock as now)."""
        if st.last_usable_capture_t is None:
            return None
        return now - st.last_usable_capture_t

    def _watchdog_expired(self, st: FlightState, now: float) -> bool:
        if not bool(getattr(self.cfg, "absolute_watchdog", False)):
            return False
        age = self._abs_age_s(st, now)
        if age is None:
            return False
        return age >= self.cfg.track_lost_s

    def _note_reliable_visual(
        self, st: FlightState, now: float, meas, *, source: str
    ) -> None:
        """Count a fresh quality-validated LOCAL/RELATIVE sample for degraded hover gates."""
        cap = float(getattr(meas, "capture_t", now))
        mid = int(getattr(meas, "measurement_id", -1) or -1)
        # Reject duplicates / out-of-order captures.
        if st.last_reliable_visual_capture_t is not None and cap + 1e-9 < float(
            st.last_reliable_visual_capture_t
        ):
            return
        if mid >= 0 and mid == int(st.last_reliable_visual_id) and source != "ABSOLUTE":
            return
        if st.last_reliable_visual_capture_t is not None and abs(
            cap - float(st.last_reliable_visual_capture_t)
        ) < 1e-9:
            if mid < 0 or mid == int(st.last_reliable_visual_id):
                return
        st.reliable_visual_streak = int(st.reliable_visual_streak) + 1
        st.last_reliable_visual_capture_t = cap
        st.last_reliable_visual_id = mid
        st.diag_last_usable_visual_capture_t = cap
        st.reliable_visual_age_ms = 1000.0 * max(0.0, now - cap)
        if source == "LOCAL":
            st.active_control_source = "LOCAL"
            if st.relative_only_enter_t is not None:
                st.relative_only_enter_t = None
                st.relative_only_duration_ms = 0.0
            # Reference replacements must not erase accumulated motion / uncertainty.
            resets = int(getattr(meas, "local_reset_count", 0) or 0)
            if resets > int(st._degraded_prev_local_reset_count):
                st.accumulated_tracking_uncertainty += float(
                    DEGRADED_HOVER_UNCERTAINTY_PER_LOCAL_RESET
                ) * float(resets - int(st._degraded_prev_local_reset_count))
            st._degraded_prev_local_reset_count = resets
            st.accumulated_tracking_uncertainty += float(DEGRADED_HOVER_UNCERTAINTY_PER_LOCAL)
            st._degraded_prev_rel_xy = None
        elif source == "RELATIVE":
            st.active_control_source = "RELATIVE"
            if st.degraded_hover_active and st.relative_only_enter_t is None:
                st.relative_only_enter_t = now
            x = float(getattr(meas, "x", 0.0) or 0.0)
            y = float(getattr(meas, "y", 0.0) or 0.0)
            if st._degraded_prev_rel_xy is not None:
                dx = x - float(st._degraded_prev_rel_xy[0])
                dy = y - float(st._degraded_prev_rel_xy[1])
                st.accumulated_relative_displacement += float((dx * dx + dy * dy) ** 0.5)
            st._degraded_prev_rel_xy = (x, y)
            st.accumulated_tracking_uncertainty += float(DEGRADED_HOVER_UNCERTAINTY_PER_REL)
        else:
            st.active_control_source = "ABSOLUTE"

    def _clear_reliable_visual_streak(self, st: FlightState) -> None:
        st.reliable_visual_streak = 0

    def _can_enter_degraded_hover(
        self,
        st: FlightState,
        now: float,
        local_meas,
        rel_meas,
    ) -> bool:
        """Enter only after lift with consecutive quality-validated LOCAL/RELATIVE samples."""
        if not (st.armed and st.post_arm_ok and st.lifted and st.stopping):
            return False
        if st.degraded_hover_active:
            return True
        cfg = self.cfg
        have = False
        if local_meas is not None and self._local_pd_ok(local_meas, now, cfg):
            have = True
        elif rel_meas is not None and self._relative_damping_ok(rel_meas, now, cfg):
            have = True
        if not have:
            return False
        if int(st.reliable_visual_streak) < int(cfg.degraded_min_streak):
            return False
        if st.last_reliable_visual_capture_t is None:
            return False
        age_s = now - float(st.last_reliable_visual_capture_t)
        if age_s > float(cfg.stale_ms) / 1000.0:
            return False
        return True

    def _enter_degraded_hover(self, st: FlightState, now: float, reason: str) -> None:
        st._degraded_phase_before = st.phase
        st.degraded_hover_active = True
        st.degraded_hover_enter_t = now
        st.degraded_hover_entry_reason = reason
        st.degraded_hover_exit_reason = ""
        st.degraded_hover_duration_ms = 0.0
        if st.hover_thr is None:
            st.hover_thr = self.cfg.float_thr
        st.stopping = True
        # Avoid derivative spikes on mode switch; do not restart climb / takeoff.
        self.ctrl.reset_motion()
        self._prev_pd_capture = None
        st.obs_vx = st.obs_vy = st.obs_vs = 0.0
        st.last_obs_capture_t = None
        st.last_obs_x = st.last_obs_y = st.last_obs_s = None
        self._set_phase(st, Phase.DEGRADED_HOVER)
        st.flight_events.append(
            {"event": "degraded_hover_enter", "t": now - st.t0, "reason": reason}
        )

    def _declare_jump_liftoff(self, st: FlightState, cfg: FlightConfig, now: float) -> None:
        """Same irreversible climb cue as the y_climb_px path, triggered by a jump + degrade."""
        _, x_old, y_old = st.jump_hist[0] if st.jump_hist else (now, st.obs_x, st.obs_y)
        jump_px = ((st.obs_x - x_old) ** 2 + (st.obs_y - y_old) ** 2) ** 0.5
        st.jump_liftoff = True
        st.climb_t = now
        st.t_climb = now - st.t0
        st.initial_climb_started = True
        st.ramp = cfg.stop_climb_thr
        st.climb_peak_abs_y = abs(st.obs_y)
        st.climb_sign = 1.0 if st.obs_y >= 0.0 else -1.0
        st.climb_lift_streak = 0
        st.unconfirmed_degrade_t = None
        st.flight_events.append(
            {
                "event": "jump_liftoff",
                "t": now - st.t0,
                "jump_px": round(jump_px, 2),
                "x": round(float(st.obs_x), 2),
                "y": round(float(st.obs_y), 2),
                "jump_seen_age_s": round(now - float(st.jump_seen_t or now), 3),
            }
        )

    def _declare_vision_takeoff(self, st: FlightState, cfg: FlightConfig, now: float) -> None:
        """Unreliable vision before the climb cue: takeoff happened, enter the climb transition."""
        st.climb_t = now
        st.t_climb = now - st.t0
        st.initial_climb_started = True
        st.ramp = cfg.stop_climb_thr
        st.climb_peak_abs_y = abs(float(st.obs_y))
        st.climb_sign = 1.0 if st.obs_y >= 0.0 else -1.0
        st.climb_lift_streak = 1 if abs(float(st.obs_y)) >= cfg.lift_px else 0
        st.unconfirmed_degrade_t = None
        st.flight_events.append(
            {
                "event": "vision_takeoff",
                "t": now - st.t0,
                "x": round(float(st.obs_x), 2),
                "y": round(float(st.obs_y), 2),
            }
        )

    def _exit_degraded_hover(self, st: FlightState, now: float, reason: str) -> None:
        if not st.degraded_hover_active:
            return
        st.degraded_hover_active = False
        st.degraded_hover_exit_reason = reason
        if st.degraded_hover_enter_t is not None:
            st.degraded_hover_duration_ms = 1000.0 * max(
                0.0, now - float(st.degraded_hover_enter_t)
            )
        st.relative_only_enter_t = None
        st.relative_only_duration_ms = 0.0
        # Absolute recovery clears episode drift accounting.
        if reason.startswith("absolute"):
            st.accumulated_relative_displacement = 0.0
            st.accumulated_tracking_uncertainty = 0.0
            st._degraded_prev_rel_xy = None
        self.ctrl.reset_motion()
        self._prev_pd_capture = None
        if st.alt_locked:
            self._set_phase(st, Phase.HOLD)
        else:
            # Remain in hover peer STOP_CLIMB so Y-lock fallback can still fire.
            self._set_phase(st, Phase.STOP_CLIMB)
        st.flight_events.append(
            {"event": "degraded_hover_exit", "t": now - st.t0, "reason": reason}
        )

    def _refresh_degraded_diagnostics(self, st: FlightState, now: float) -> None:
        if st.last_reliable_visual_capture_t is not None:
            st.reliable_visual_age_ms = 1000.0 * max(
                0.0, now - float(st.last_reliable_visual_capture_t)
            )
        if st.degraded_hover_active and st.degraded_hover_enter_t is not None:
            st.degraded_hover_duration_ms = 1000.0 * max(
                0.0, now - float(st.degraded_hover_enter_t)
            )
        if st.degraded_hover_active and st.relative_only_enter_t is not None:
            st.relative_only_duration_ms = 1000.0 * max(
                0.0, now - float(st.relative_only_enter_t)
            )
        elif not st.degraded_hover_active:
            st.relative_only_duration_ms = 0.0

    def _degraded_hover_should_land(self, st: FlightState, now: float) -> Optional[str]:
        """Independent visual / drift bounds while absolute is already timed out."""
        cfg = self.cfg
        if st.last_reliable_visual_capture_t is None:
            return "degraded hover: no reliable visual measurement"
        vis_age = now - float(st.last_reliable_visual_capture_t)
        if vis_age >= float(cfg.degraded_visual_lost_s):
            return (
                f"degraded hover: no reliable visual for {cfg.degraded_visual_lost_s:.1f}s "
                f"(visual_age={vis_age:.2f}s)"
            )
        if st.relative_only_enter_t is not None:
            rel_only = now - float(st.relative_only_enter_t)
            if rel_only >= float(cfg.degraded_relative_only_max_s):
                return (
                    f"degraded hover: relative-only exceeded "
                    f"{cfg.degraded_relative_only_max_s:.1f}s"
                )
        if st.accumulated_relative_displacement >= float(cfg.degraded_max_displacement_px):
            return (
                f"degraded hover: accumulated relative displacement "
                f"{st.accumulated_relative_displacement:.1f}px"
            )
        if st.accumulated_tracking_uncertainty >= float(cfg.degraded_max_uncertainty):
            return (
                f"degraded hover: tracking uncertainty "
                f"{st.accumulated_tracking_uncertainty:.1f}"
            )
        return None

    def _revoke_hover(self, st: FlightState) -> None:
        st.hover_confirm_meas_streak = 0
        st.confirmed_hover = False

    def _clear_relative_damping_state(self, st: FlightState) -> None:
        st.rel_last_capture_t = None
        st.rel_last_x = st.rel_last_y = st.rel_last_s = None
        st.rel_vx = st.rel_vy = st.rel_vs = 0.0
        st.relative_damping_active = False

    def _relative_damping_ok(self, meas, now: float, cfg: FlightConfig) -> bool:
        """Fresh relative pose usable for temporary motion damping only."""
        if meas is None or not getattr(meas, "valid", False):
            return False
        if getattr(meas, "pose_mode", None) != PoseMode.RELATIVE:
            return False
        if bool(getattr(meas, "absolute_to_origin", False)):
            return False
        age = float(meas.age_ms(now)) if hasattr(meas, "age_ms") else 1e9
        if age > cfg.rel_damp_max_age_ms:
            return False
        n = int(getattr(meas, "inlier_count", None) or getattr(meas, "n", 0) or 0)
        if n < cfg.rel_damp_min_inliers:
            return False
        conf = float(getattr(meas, "conf_track", 0.0) or 0.0)
        if conf < cfg.rel_damp_min_conf:
            return False
        return True

    def _local_pd_ok(self, meas, now: float, cfg: FlightConfig) -> bool:
        if meas is None:
            return False
        if hasattr(meas, "usable_for_local_pd"):
            return bool(meas.usable_for_local_pd(now, cfg.stale_ms))
        return (
            bool(getattr(meas, "valid", False))
            and getattr(meas, "pose_mode", None) == PoseMode.LOCAL
            and not bool(getattr(meas, "absolute_to_origin", False))
        )

    def _sync_local_diag(self, st: FlightState, meas) -> None:
        """Copy vision LOCAL diagnostics regardless of measurement validity / control eligibility."""
        if meas is None:
            return

        def _opt_float(name: str):
            if not hasattr(meas, name):
                return None
            v = getattr(meas, name)
            if v is None:
                return None
            try:
                fv = float(v)
            except (TypeError, ValueError):
                return None
            if fv != fv:  # NaN
                return None
            return fv

        def _opt_int(name: str):
            v = _opt_float(name)
            return None if v is None else int(v)

        st.local_reference_id = int(getattr(meas, "local_reference_id", -1) or -1)
        st.local_candidate_score = _opt_float("local_candidate_score")
        st.local_validation_streak = int(getattr(meas, "local_validation_streak", 0) or 0)
        st.local_rejection_reason = str(getattr(meas, "local_rejection_reason", "") or "")
        st.local_rejection_value = _opt_float("local_rejection_value")
        st.local_rejection_threshold = _opt_float("local_rejection_threshold")
        st.local_reset_count = int(getattr(meas, "local_reset_count", 0) or 0)
        st.absolute_recovery_attempts = int(getattr(meas, "absolute_recovery_attempts", 0) or 0)
        st.absolute_recovery_success = bool(getattr(meas, "absolute_recovery_success", False))
        st.local_x = float(getattr(meas, "local_x", getattr(meas, "x", 0.0)) or 0.0)
        st.local_y = float(getattr(meas, "local_y", getattr(meas, "y", 0.0)) or 0.0)
        st.local_scale = float(getattr(meas, "local_scale", getattr(meas, "s", 1.0)) or 1.0)
        st.local_acquisition_attempted = bool(getattr(meas, "local_acquisition_attempted", False))
        st.local_acquisition_state = str(getattr(meas, "local_acquisition_state", "NOT_NEEDED") or "NOT_NEEDED")
        st.local_candidate_count = int(getattr(meas, "local_candidate_count", 0) or 0)
        st.local_candidate_frame_id = int(getattr(meas, "local_candidate_frame_id", -1) or -1)
        st.local_candidate_age_ms = _opt_float("local_candidate_age_ms")
        st.local_candidate_sharpness = _opt_float("local_candidate_sharpness")
        st.local_candidate_feature_count = _opt_int("local_candidate_feature_count")
        st.local_candidate_spatial_coverage = _opt_float("local_candidate_spatial_coverage")
        st.local_validation_inliers = _opt_int("local_validation_inliers")
        st.local_validation_inlier_ratio = _opt_float("local_validation_inlier_ratio")
        st.local_validation_reprojection_error = _opt_float("local_validation_reprojection_error")
        st.local_validation_rotation = _opt_float("local_validation_rotation")
        st.local_validation_translation = _opt_float("local_validation_translation")
        st.local_validation_scale = _opt_float("local_validation_scale")
        st.local_validation_required = int(getattr(meas, "local_validation_required", 3) or 3)
        st.frame_processing_budget_ms = _opt_float("frame_processing_budget_ms")
        st.absolute_matching_duration_ms = _opt_float("absolute_matching_duration_ms")
        st.absolute_relocalization_duration_ms = _opt_float("absolute_relocalization_duration_ms")
        st.local_candidate_selection_duration_ms = _opt_float("local_candidate_selection_duration_ms")
        st.local_validation_duration_ms = _opt_float("local_validation_duration_ms")
        st.budget_remaining_before_local_ms = _opt_float("budget_remaining_before_local_ms")
        st.budget_remaining_after_local_ms = _opt_float("budget_remaining_after_local_ms")
        st.local_skipped_due_to_budget = bool(getattr(meas, "local_skipped_due_to_budget", False))
        st.local_acquisition_attempt_count = int(getattr(meas, "local_acquisition_attempt_count", 0) or 0)
        # Update elapsed-time bases from measurement timestamps when present.
        if bool(getattr(meas, "absolute_to_origin", False)) and bool(getattr(meas, "valid", False)):
            st.diag_last_absolute_capture_t = float(meas.capture_t)
            st.diag_last_usable_visual_capture_t = float(meas.capture_t)
        elif getattr(meas, "pose_mode", None) in (PoseMode.LOCAL, PoseMode.RELATIVE) and bool(
            getattr(meas, "valid", False)
        ):
            st.diag_last_usable_visual_capture_t = float(meas.capture_t)
        if bool(getattr(meas, "local_reference_active", False)):
            age = _opt_float("local_reference_age_ms")
            if age is not None:
                st.diag_local_ref_t = float(meas.capture_t) - age / 1000.0

    def _refresh_local_elapsed(self, st: FlightState, now: float) -> None:
        """Advance elapsed-time diagnostics every control tick (independent of new vision)."""
        if st.diag_last_absolute_capture_t is not None:
            st.time_since_absolute_ms = 1000.0 * max(0.0, now - float(st.diag_last_absolute_capture_t))
        if st.diag_last_usable_visual_capture_t is not None:
            st.time_since_usable_visual_ms = 1000.0 * max(
                0.0, now - float(st.diag_last_usable_visual_capture_t)
            )
        if st.local_tracking_active and st.diag_local_ref_t is not None:
            st.local_reference_age_ms = 1000.0 * max(0.0, now - float(st.diag_local_ref_t))
        elif not st.local_tracking_active:
            st.local_reference_age_ms = 0.0

    def _stick_hold_applicable(self, st: FlightState) -> bool:
        """Vision-driven stick hold; never freezes open-loop arm / initial climb."""
        if not st.armed or not st.post_arm_ok:
            return False
        if st.phase == Phase.ARMING:
            return False
        if st.phase in (Phase.WAITING_FOR_REFERENCE, Phase.POST_ARM_VALIDATION):
            return False
        if st.phase in (Phase.TAKEOFF, Phase.TAKEOFF_WALL) and not st.initial_climb_started:
            return False
        return True

    @staticmethod
    def _meas_ref_id(meas) -> int:
        rid = int(getattr(meas, "reference_id", -1) or -1)
        pose = getattr(meas, "pose_mode", None)
        local_active = bool(getattr(meas, "local_reference_active", False))
        if local_active or pose == PoseMode.LOCAL:
            lid = int(getattr(meas, "local_reference_id", -1) or -1)
            if lid >= 0:
                rid = lid
        return rid

    @classmethod
    def _meas_allows_stick_update(cls, meas) -> bool:
        """True when current frame successfully compared to a different reference frame."""
        if meas is None:
            return False
        fid = int(getattr(meas, "frame_id", -1) or -1)
        rid = cls._meas_ref_id(meas)
        # If either id is unknown, allow update (cannot prove current==ref).
        if fid < 0 or rid < 0:
            return True
        return fid != rid

    def _hold_keeps_altitude(self, st: FlightState) -> bool:
        """Identity rekey frames still have a continuous y, so keep the altitude cut.

        ``current_eq_ref`` means the current picture is the new reference, not that
        altitude was lost. Zeroing thr_alt there made one-frame throttle snaps
        (20261219-101027 frame 1021: thr_alt_raw stayed -64 while thr_alt→0).
        """
        return str(st.sticks_hold_reason or "") == "current_eq_ref"

    def _enter_sticks_hold(self, st: FlightState, reason: str) -> None:
        if not self._stick_hold_applicable(st):
            return
        st.sticks_hold_active = True
        st.sticks_hold_reason = str(reason or "hold")
        # Keep last emitted sticks; do not zero attitude.
        st.cmd_fresh = True
        st.cmd_roll = int(st.held_roll)
        st.cmd_pitch = int(st.held_pitch)
        if not self._hold_keeps_altitude(st):
            st.cmd_thr_pd = 0
            st.cmd_thr_att = 0
        st.attitude_suppress_reason = st.sticks_hold_reason

    def _clear_sticks_hold(self, st: FlightState) -> None:
        st.sticks_hold_active = False
        st.sticks_hold_reason = ""

    def _on_local_reference_accepted(self, st: FlightState, now: float, meas) -> None:
        """Reset reference-dependent controller state without restarting takeoff.

        When vision carry-seeds the prior x/y/s onto the new LOCAL ref, keep the
        altitude baseline and scale-pitch evidence so control does not treat the
        continuous pose as a fresh (0,0,1) origin.
        """
        st.local_tracking_active = True
        st.local_just_accepted = True
        st.last_local_usable_capture_t = float(meas.capture_t)
        carry = bool(getattr(meas, "carry_seed_active", 0))
        self.ctrl.reset_motion()
        self._clear_close_state(st)
        self._clear_relative_damping_state(st)
        if not carry:
            st.obs_vx = st.obs_vy = st.obs_vs = 0.0
            st.last_obs_capture_t = None
            st.last_obs_x = st.last_obs_y = st.last_obs_s = None
            st.last_scale_pitch = None
            # Fresh independent LOCAL origin → re-baseline altitude at y=0.
            st.y_baseline = 0.0
        self._prev_pd_capture = None
        st.alt_lock_meas_streak = 0
        st.calm_y_samples.clear()
        # Hold sticks until current≠ref (identity acquire frame must not drive PD).
        self._enter_sticks_hold(st, "new_reference")
        st.flight_events.append(
            {
                "event": "local_reference_accepted",
                "t": now - st.t0,
                "local_reference_id": int(getattr(meas, "local_reference_id", -1)),
                "local_reset_count": int(getattr(meas, "local_reset_count", 0)),
                "carry_seed": int(carry),
            }
        )

    def _on_absolute_restored_from_local(self, st: FlightState, now: float, meas) -> None:
        st.local_tracking_active = False
        st.local_just_accepted = False
        self.ctrl.prev = None
        self.ctrl.vel[:] = 0.0
        self._clear_close_state(st)
        st.flight_events.append(
            {
                "event": "absolute_recovered_from_local",
                "t": now - st.t0,
                "x": float(meas.x),
                "y": float(meas.y),
                "s": float(meas.s),
            }
        )

    def _revoke_climb_evidence(self, st: FlightState) -> None:
        """Clear unconfirmed liftoff-streak credit only — never restarts initial takeoff."""
        st.climb_lift_streak = 0

    def _reset_climb_candidate(self, st: FlightState) -> None:
        """Legacy name: invalidate liftoff evidence without restarting the takeoff sequence.

        Once initial_climb_started / climb_t are set, they must remain for this flight.
        Clearing them previously caused TAKEOFF + climb_thr to run again after |y| dipped.
        """
        self._revoke_climb_evidence(st)
        st.climb_peak_abs_y = 0.0
        # Keep climb_t, climb_sign, initial_climb_started, t_climb.

    def _set_phase(self, st: FlightState, new_phase: Phase) -> Optional[str]:
        """Assign phase; log and refuse illegal backward moves into TAKEOFF after climb started."""
        old = st.phase
        if old == new_phase:
            return None
        # After initial climb has begun, never return to TAKEOFF / TAKEOFF_WALL.
        if st.initial_climb_started and new_phase in (Phase.TAKEOFF, Phase.TAKEOFF_WALL):
            msg = f"invalid backward phase {old.value}→{new_phase.value} blocked (initial_climb_started)"
            st.last_invalid_phase_transition = msg
            return msg
        # STOP_CLIMB / HOLD / DEGRADED_HOVER are peer modes — allow free lateral moves.
        if old in _HOVER_PEER_PHASES and new_phase in _HOVER_PEER_PHASES:
            st.phase = new_phase
            return None
        old_rank = _PHASE_RANK.get(old, -1)
        new_rank = _PHASE_RANK.get(new_phase, -1)
        if new_rank < old_rank and not (
            old in (Phase.TAKEOFF, Phase.TAKEOFF_WALL) and new_phase in (Phase.TAKEOFF, Phase.TAKEOFF_WALL)
        ):
            msg = f"invalid backward phase {old.value}→{new_phase.value}"
            st.last_invalid_phase_transition = msg
            # Still allow non-TAKEOFF regressions only if explicitly needed? Spec: never back to TAKEOFF.
            # Refuse any backward move once past POST_ARM except TAKEOFF↔TAKEOFF_WALL.
            if old_rank >= _PHASE_RANK[Phase.COAST_CLIMB]:
                return msg
        st.phase = new_phase
        return None

    def _reset_reversal_progress(self, st: FlightState) -> None:
        """Drop in-progress reversal evidence across gaps; keep latched detection."""
        st.vy_pos_streak = 0
        st.vy_neg_streak = 0
        st.saw_sustained_pos_vy = False
        st.vy_signed_hist.clear()

    def _update_vertical_reversal(self, st: FlightState, meas, *, reliable: bool) -> Optional[str]:
        """Track signed obs_vy; latch sustained +vy → −vy. Returns note when first detected."""
        if not reliable:
            self._reset_reversal_progress(st)
            return None
        cap = float(meas.capture_t)
        st.vy_signed_hist.append((cap, float(st.obs_vy)))
        vy = float(st.obs_vy)
        if vy >= VY_REVERSAL_HYST_PX_S:
            st.vy_pos_streak += 1
            st.vy_neg_streak = 0
            if st.vy_pos_streak >= VY_REVERSAL_STREAK:
                st.saw_sustained_pos_vy = True
        elif vy <= -VY_REVERSAL_HYST_PX_S:
            st.vy_neg_streak += 1
            st.vy_pos_streak = 0
            if (
                st.saw_sustained_pos_vy
                and st.vy_neg_streak >= VY_REVERSAL_STREAK
                and not st.vertical_reversal_detected
            ):
                st.vertical_reversal_detected = True
                return (
                    f"vertical reversal detected (+vy→−vy, hyst={VY_REVERSAL_HYST_PX_S:.0f}px/s, "
                    f"streak={VY_REVERSAL_STREAK})"
                )
        else:
            # Deadband: decay progress so chatter near zero does not latch.
            st.vy_pos_streak = max(0, st.vy_pos_streak - 1)
            st.vy_neg_streak = max(0, st.vy_neg_streak - 1)
        return None

    def _altitude_lock_rejection(self, st: FlightState, cfg: FlightConfig, snap, meas) -> str:
        """Why a would-be altitude-lock sample is rejected (empty = acceptable calm sample)."""
        if snap is None or meas is None:
            return "no_measurement"
        if snap.state != TrackingState.TRACKING:
            return f"tracking_state={snap.state.value if hasattr(snap.state, 'value') else snap.state}"
        if not meas.valid:
            return "measurement_invalid"
        pose = getattr(meas, "pose_mode", None)
        abs_ok = pose == PoseMode.ABSOLUTE and bool(getattr(meas, "absolute_to_origin", False))
        local_ok = pose == PoseMode.LOCAL
        if not abs_ok and not local_ok:
            return "not_absolute_to_origin"
        dtheta = abs(float(getattr(meas, "dtheta_deg", 0.0) or 0.0))
        if dtheta > ALT_LOCK_MAX_ABS_DTHETA_DEG:
            return f"camera_rotation_dtheta={dtheta:.1f}"
        suppress = str(getattr(meas, "suppress_reasons", "") or "")
        if "large_image_rotation_may_mimic_translation" in suppress:
            return "rotation_ambiguous_translation"
        if abs(float(st.obs_vy)) > cfg.vy_lock_thresh:
            return f"|obs_vy|={st.obs_vy:.2f}>thresh={cfg.vy_lock_thresh:.0f}"
        # Horizontal velocity is intentionally NOT required for altitude lock.
        return ""

    def tick(self, now: float, ev: ExternalEvents) -> TickDecision:
        st = self.state
        cfg = self.cfg
        st.tick_id += 1
        note = None
        save_ref = False
        try_lock = False

        # --- emergency / key every tick ---
        if ev.key == b" ":
            self._terminate(st, now, "stop", SafetyAction.EMERGENCY)
            return self._decision(st, now, note="SPACE")
        if st.safety == SafetyAction.LAND and st.reason:
            # Stay in land. A later key or measurement must not resume hover.
            st.phase = Phase.LAND
            return self._decision(st, now)
        if ev.key is not None:
            self._terminate(st, now, "key: land", SafetyAction.LAND)
            return self._decision(st, now)

        if not ev.worker_ok:
            self._terminate(st, now, "vision worker failed", SafetyAction.LAND)
            return self._decision(st, now)

        # Camera arrival only (never refresh on control ticks alone).
        if ev.new_frame:
            # Prefer capture/receipt time from the event; fall back to controller now.
            st.last_frame_mono = (
                float(ev.frame_capture_t) if ev.frame_capture_t is not None else now
            )

        # --- origin acquisition ---
        if not st.origin_locked:
            st.phase = Phase.WAITING_FOR_REFERENCE
            if ev.new_frame:
                try_lock = True
            if ev.origin_lock_result is not None:
                ok, n = ev.origin_lock_result
                if ok:
                    st.origin_locked = True
                    st.t_ref = now - st.t0
                    st.last_usable_mono = now
                    st.last_usable_capture_t = (
                        float(ev.frame_capture_t) if ev.frame_capture_t is not None else now
                    )
                    st.diag_last_absolute_capture_t = st.last_usable_capture_t
                    st.diag_last_usable_visual_capture_t = st.last_usable_capture_t
                    st.min_usable_capture_t = 0.0
                    save_ref = True
                    note = f"t0 reference on {n} features"
                    if cfg.want_fly:
                        st.phase = Phase.ARMING
                        st.arm_i = 0
                        st.arm_step_t0 = now
                        st.armed = False
                        note = (note or "") + "; enter ARMING"
                    else:
                        st.lifted = True
                        st.lift_t = now
                        st.phase = Phase.HOLD
                        st.post_arm_ok = True
                elif (now - st.t0) >= cfg.ref_timeout_s:
                    self._terminate(
                        st, now, f"no usable reference in {cfg.ref_timeout_s:.0f}s (features={n})", SafetyAction.NONE
                    )
            elif (now - st.t0) >= cfg.ref_timeout_s:
                self._terminate(st, now, f"no usable reference in {cfg.ref_timeout_s:.0f}s", SafetyAction.NONE)
            return self._decision(st, now, note=note, save_reference=save_ref, try_origin_lock=try_lock)

        # Classify measurement event (uses original capture timestamps for age)
        kind = classify_measurement(
            now=now,
            new_snap=ev.new_snap,
            latest_snap=ev.latest_snap,
            worker_ok=ev.worker_ok,
            stale_ms=cfg.stale_ms,
            min_capture_t=st.min_usable_capture_t,
        )
        st.meas_kind = kind

        new_valid = kind == MeasEventKind.NEW_VALID
        usable_now = kind in (MeasEventKind.NEW_VALID, MeasEventKind.NO_NEW_BUT_FRESH)
        new_invalid = kind == MeasEventKind.NEW_INVALID
        stale = kind == MeasEventKind.STALE

        snap = ev.new_snap if ev.new_snap is not None else ev.latest_snap
        meas = snap.measurement if snap is not None else None
        if meas is not None:
            fid = int(getattr(meas, "frame_id", -1) or -1)
            if fid < 0:
                fid = int(getattr(meas, "camera_frame_id", -1) or -1)
            if fid >= 0:
                st.last_meas_frame_id = fid

        if new_valid and meas is not None:
            # Reject future / out-of-order captures for watchdog freshness.
            cap = float(meas.capture_t)
            if cap > now + 1e-6:
                new_valid = False
                kind = MeasEventKind.NEW_INVALID
                st.meas_kind = kind
                new_invalid = True
                usable_now = False
            elif st.last_usable_capture_t is not None and cap + 1e-9 < st.last_usable_capture_t:
                # Older than last usable — do not move watchdog backward; treat as non-fresh update.
                new_valid = False
                kind = MeasEventKind.NEW_INVALID
                st.meas_kind = kind
                new_invalid = True
                usable_now = False

        # Relative / local candidates (classified NEW_INVALID for absolute watchdog).
        rel_meas = None
        local_meas = None
        if ev.new_snap is not None and getattr(ev.new_snap, "measurement", None) is not None:
            cand = ev.new_snap.measurement
            # Diagnostics for EVERY newly processed measurement (valid or not).
            self._sync_local_diag(st, cand)
            if self._local_pd_ok(cand, now, cfg):
                local_meas = cand
            elif self._relative_damping_ok(cand, now, cfg):
                rel_meas = cand
        # Elapsed times keep advancing on the control clock even without a new snap.
        self._refresh_local_elapsed(st, now)

        save_local_ref = False
        if new_valid and meas is not None:
            was_rel = st.relative_damping_active
            was_local = st.local_tracking_active
            self._update_obs(st, meas)
            if st.scale_jump_abort:
                self._terminate(
                    st,
                    now,
                    f"scale jump >{100.0 * SCALE_JUMP_ABORT_FRAC:.0f}% "
                    f"({st.scale_jump_abort_detail})",
                    SafetyAction.LAND,
                )
                return self._decision(st, now)
            # Stability / hover revoke BEFORE PD so trim cannot use stale confirmation.
            if st.alt_locked:
                if is_visual_stability_evidence(snap, st, cfg):
                    st.hover_confirm_meas_streak += 1
                    if st.hover_confirm_meas_streak >= cfg.hover_confirm_streak:
                        if not st.confirmed_hover:
                            st.t_hover = now - st.t0
                        st.confirmed_hover = True
                else:
                    # DEGRADED, unstable TRACKING, etc. — every NEW obs advances or invalidates.
                    self._revoke_hover(st)
            st.last_usable_mono = now
            st.last_usable_capture_t = float(meas.capture_t)
            st.diag_last_absolute_capture_t = float(meas.capture_t)
            st.diag_last_usable_visual_capture_t = float(meas.capture_t)
            self._note_reliable_visual(st, now, meas, source="ABSOLUTE")
            self._clear_relative_damping_state(st)
            # Avoid a derivative spike when absolute returns after relative/local tracking.
            if was_rel or was_local or st.degraded_hover_active:
                self.ctrl.prev = None
                self.ctrl.vel[:] = 0.0
            if st.degraded_hover_active:
                self._exit_degraded_hover(st, now, "absolute_recovered")
                note = ((note + "; ") if note else "") + "degraded hover exit: absolute recovered"
            if was_local:
                self._on_absolute_restored_from_local(st, now, meas)
                note = ((note + "; ") if note else "") + "absolute recovered from local"
            st.local_tracking_active = False
            if self._meas_allows_stick_update(meas):
                self._apply_pd(st, cfg, meas, now)
                self._clear_sticks_hold(st)
                st.cmd_fresh = True
                st.attitude_suppress_reason = ""
            else:
                # Same frame as reference (or unknown denied) — freeze last sticks.
                self._enter_sticks_hold(st, "current_eq_ref")
            st.relative_damping_active = False
        elif local_meas is not None:
            # LOCAL PD: same stick/altitude behavior as absolute; does not refresh abs watchdog.
            first_local = not st.local_tracking_active
            reason_l = str(getattr(local_meas, "reason", "") or "")
            need_coord_reset = bool(getattr(local_meas, "local_coordinate_reset", False))
            new_local_ref = (
                first_local
                or reason_l == "local_reference_acquired"
                or need_coord_reset
            )
            if new_local_ref:
                self._on_local_reference_accepted(st, now, local_meas)
                save_local_ref = True
                note = ((note + "; ") if note else "") + (
                    f"local reference acquired id={getattr(local_meas, 'local_reference_id', -1)}"
                )
            self._update_obs(st, local_meas)
            if st.scale_jump_abort:
                self._terminate(
                    st,
                    now,
                    f"scale jump >{100.0 * SCALE_JUMP_ABORT_FRAC:.0f}% "
                    f"({st.scale_jump_abort_detail})",
                    SafetyAction.LAND,
                )
                return self._decision(st, now)
            if st.alt_locked and not new_local_ref:
                if is_visual_stability_evidence(ev.new_snap, st, cfg):
                    st.hover_confirm_meas_streak += 1
                    if st.hover_confirm_meas_streak >= cfg.hover_confirm_streak:
                        if not st.confirmed_hover:
                            st.t_hover = now - st.t0
                        st.confirmed_hover = True
                else:
                    self._revoke_hover(st)
            st.last_local_usable_capture_t = float(local_meas.capture_t)
            st.diag_local_ref_t = float(
                getattr(local_meas, "capture_t", now)
            ) - float(getattr(local_meas, "local_reference_age_ms", 0.0) or 0.0) / 1000.0
            self._clear_relative_damping_state(st)
            self._note_reliable_visual(st, now, local_meas, source="LOCAL")
            # New reference acquisition never updates sticks; need a later current≠ref match.
            if new_local_ref:
                self._enter_sticks_hold(st, "new_reference")
            elif self._meas_allows_stick_update(local_meas):
                self._apply_pd(st, cfg, local_meas, now)
                self._clear_sticks_hold(st)
                st.cmd_fresh = True
                st.attitude_suppress_reason = ""
            else:
                self._enter_sticks_hold(st, "current_eq_ref")
            st.relative_damping_active = False
            st.local_tracking_active = True
            st.local_just_accepted = False
        elif rel_meas is not None:
            # Relative is not a ref compare — do not unlock or rewrite sticks.
            self._note_reliable_visual(st, now, rel_meas, source="RELATIVE")
            st.relative_damping_active = True
            if st.sticks_hold_active or self._stick_hold_applicable(st):
                self._enter_sticks_hold(st, "relative_only_no_ref_match")
            else:
                # Pre-hover: keep prior relative damping behavior for continuity.
                self._apply_relative_damping(st, cfg, rel_meas, now)
                st.cmd_fresh = True
                st.attitude_suppress_reason = ""
            self._revoke_hover(st)
            if not st.alt_locked:
                st.alt_lock_meas_streak = 0
                st.calm_y_samples.clear()
                st.alt_lock_candidate = False
                st.altitude_lock_rejection_reason = "relative_only_no_altitude_lock"
        elif new_invalid or stale:
            # Control runs faster than vision: hold last LOCAL while still fresh.
            # Only hold when there is no newer snap this tick — a new failed match must win.
            local_hold = False
            if ev.new_snap is None and st.local_tracking_active:
                latest_m = (
                    getattr(ev.latest_snap, "measurement", None)
                    if ev.latest_snap is not None
                    else None
                )
                if self._local_pd_ok(latest_m, now, cfg):
                    local_hold = True
                    # Keep previous LOCAL sticks (already cmd_*); still under hold policy.
                    if st.sticks_hold_active:
                        self._enter_sticks_hold(st, st.sticks_hold_reason or "local_measurement_hold")
                    else:
                        st.cmd_fresh = True
                        st.attitude_suppress_reason = ""
                    st.active_control_source = "LOCAL"
                    st.reliable_visual_age_ms = float(latest_m.age_ms(now))
                    st.diag_last_usable_visual_capture_t = float(latest_m.capture_t)
            if not local_hold:
                # Invalid/stale picture: freeze last thr/pitch/roll (do not zero attitude).
                self._enter_sticks_hold(st, "no_usable_absolute_or_relative")
                st.active_control_source = "NONE"
                self._clear_reliable_visual_streak(st)
                self.ctrl.reset_motion()
                st.last_obs_capture_t = None
                st.last_obs_x = st.last_obs_y = st.last_obs_s = None
                self._clear_relative_damping_state(st)
            self._revoke_hover(st)
            self._revoke_climb_evidence(st)
            self._reset_reversal_progress(st)
            if not st.alt_locked:
                st.alt_lock_meas_streak = 0
                st.calm_y_samples.clear()
                st.alt_lock_candidate = False
                if local_hold:
                    st.altitude_lock_rejection_reason = "local_measurement_hold"
                else:
                    st.altitude_lock_rejection_reason = "tracking_gap_or_invalid"
        # NO_NEW_BUT_FRESH: keep cmd_* and streaks; do not re-step PD; do not refresh watchdog.
        self._refresh_degraded_diagnostics(st, now)

        # --- ARMING (non-blocking schedule; vision/watchdog continue) ---
        if st.phase == Phase.ARMING:
            if st.last_frame_mono is not None and (now - st.last_frame_mono) >= cfg.track_lost_s:
                self._terminate(st, now, f"camera freeze during arming ({cfg.track_lost_s:.1f}s)", SafetyAction.LAND)
                return self._decision(st, now, note=note)
            # Capture-time watchdog (processing latency must not extend the timeout).
            if self._watchdog_expired(st, now):
                self._terminate(st, now, "reference loss during arming", SafetyAction.LAND)
                return self._decision(st, now, note=note)

            thr_byte, step_dur = cfg.arm_steps[st.arm_i]
            if now - st.arm_step_t0 >= step_dur:
                st.arm_i += 1
                st.arm_step_t0 = now
                if st.arm_i >= len(cfg.arm_steps):
                    st.arm_complete_t = now
                    st.t_arm_done = now - st.t0
                    st.armed = True
                    st.phase = Phase.POST_ARM_VALIDATION
                    st.post_arm_ok = False
                    st.min_usable_capture_t = now
                    st.last_usable_mono = None
                    st.last_usable_capture_t = None
                    st.cmd_fresh = False
                    st.cmd_roll = 0
                    st.cmd_pitch = int(self.ctrl.pitch_bias)
                    st.cmd_thr_pd = 0
                    note = "arm complete → POST_ARM_VALIDATION"
            return self._decision(st, now, note=note, save_reference=save_ref)

        # --- POST_ARM_VALIDATION ---
        if st.phase == Phase.POST_ARM_VALIDATION:
            if new_valid:
                st.post_arm_ok = True
                st.t_post_arm_ok = now - st.t0
                st.phase = Phase.TAKEOFF
                st.takeoff_t0 = now
                st.end_mono = now + cfg.climb_give_up + cfg.alt_lock_give_up_s + cfg.hold_secs
                note = "post-arm valid → TAKEOFF"
            elif st.arm_complete_t is not None and (now - st.arm_complete_t) >= cfg.post_arm_s:
                self._terminate(
                    st,
                    now,
                    f"no usable absolute measurement after arming in {cfg.post_arm_s:.1f}s",
                    SafetyAction.LAND,
                )
            elif (now - st.last_frame_mono) >= cfg.track_lost_s:
                self._terminate(st, now, "camera freeze after arming", SafetyAction.LAND)
            return self._decision(st, now, note=note)

        # --- Flight phases: absolute capture watchdog, with degraded-hover escape ---
        if st.armed and st.post_arm_ok and bool(getattr(cfg, "absolute_watchdog", False)):
            if st.last_usable_capture_t is None:
                t_takeoff = st.takeoff_t0 if st.takeoff_t0 is not None else st.t0
                if (now - t_takeoff) >= cfg.track_lost_s:
                    self._terminate(st, now, "no usable absolute measurement after takeoff start", SafetyAction.LAND)
                    return self._decision(st, now)
            elif self._watchdog_expired(st, now):
                cam_age = now - st.last_frame_mono
                abs_reason = (
                    f"no usable absolute measurement for {cfg.track_lost_s:.1f}s "
                    f"(camera_age={cam_age:.2f}s)"
                )
                if st.degraded_hover_active:
                    land_why = self._degraded_hover_should_land(st, now)
                    if land_why:
                        self._terminate(st, now, land_why, SafetyAction.LAND)
                        return self._decision(st, now, note=note)
                    # Stay in degraded hover; absolute recovery continues in vision.
                elif self._can_enter_degraded_hover(st, now, local_meas, rel_meas):
                    self._enter_degraded_hover(st, now, abs_reason)
                    note = ((note + "; ") if note else "") + "enter degraded hover"
                    land_why = self._degraded_hover_should_land(st, now)
                    if land_why:
                        self._terminate(st, now, land_why, SafetyAction.LAND)
                        return self._decision(st, now, note=note)
                else:
                    # Absolute capture stale: do NOT land for that alone — LOCAL (or
                    # continued climb/hover without absolute) is an accepted mode.
                    note = ((note + "; ") if note else "") + (
                        abs_reason + "; continue without absolute"
                    )

        if (
            st.armed
            and st.post_arm_ok
            and not st.lifted
            and not st.initial_climb_started
            and new_valid
            and meas is not None
            and getattr(meas, "absolute_to_origin", False)
        ):
            st.jump_hist.append((now, float(st.obs_x), float(st.obs_y)))
            st.jump_hist = [p for p in st.jump_hist if now - p[0] <= cfg.jump_liftoff_window_s]
            _, x_old, y_old = st.jump_hist[0]
            if ((st.obs_x - x_old) ** 2 + (st.obs_y - y_old) ** 2) ** 0.5 >= cfg.jump_liftoff_px:
                st.jump_seen_t = now

        # Unconfirmed takeoff: early safe-abort when visual feedback is unreliable.
        # Relative-only / invalid / stale / DEGRADED must not be treated as healthy hover.
        if st.armed and st.post_arm_ok and not st.lifted and not st.jump_liftoff:
            degrade = False
            if new_invalid or stale:
                degrade = True
            elif new_valid and snap is not None and snap.state in (
                TrackingState.DEGRADED,
                TrackingState.LOST,
                TrackingState.RELOCALIZING,
            ):
                degrade = True
            elif new_valid and meas is not None and not getattr(meas, "absolute_to_origin", False):
                # Relative-only must never refresh absolute health during takeoff.
                degrade = True
            if (
                degrade
                and not st.initial_climb_started
                and st.jump_seen_t is not None
                and (now - st.jump_seen_t) <= cfg.jump_liftoff_degrade_s
            ):
                self._declare_jump_liftoff(st, cfg, now)
                note = ((note + "; ") if note else "") + (
                    f"jump liftoff: image jump then visual degrade (climb cue, "
                    f"climb_t={st.t_climb:.2f}s)"
                )
            elif degrade and not st.initial_climb_started:
                if st.unconfirmed_degrade_t is None:
                    st.unconfirmed_degrade_t = now
                    note = (note or "") + "; unconfirmed takeoff visual degrade"
                elif (now - st.unconfirmed_degrade_t) >= cfg.unconfirmed_takeoff_abort_s:
                    self._declare_vision_takeoff(st, cfg, now)
                    note = ((note + "; ") if note else "") + (
                        f"unreliable vision for {cfg.unconfirmed_takeoff_abort_s:.2f}s "
                        f"→ takeoff executed, enter climb"
                    )
            elif new_valid and snap is not None and snap.state == TrackingState.TRACKING:
                st.unconfirmed_degrade_t = None

        # Climb / liftoff: only NEW independent absolute observations count as evidence.
        # initial_climb_started / climb_t are irreversible for this flight; liftoff is separate.
        if st.armed and st.post_arm_ok and not st.lifted and new_valid:
            y_cue = st.obs_y
            abs_y = abs(y_cue)
            sign = 1.0 if y_cue >= 0.0 else -1.0
            if st.climb_t is None and not st.initial_climb_started and abs_y >= cfg.y_climb_px:
                st.climb_t = now
                st.t_climb = now - st.t0
                st.initial_climb_started = True
                st.ramp = cfg.stop_climb_thr
                st.climb_peak_abs_y = abs_y
                st.climb_sign = sign
                st.climb_lift_streak = 1 if abs_y >= cfg.lift_px else 0
                note = (
                    f"climb seen y={y_cue:+.1f}; irreversible exit from TAKEOFF "
                    f"(initial_climb_started, climb_t={st.t_climb:.2f}s)"
                )
            elif st.climb_t is not None or st.initial_climb_started:
                # Preserve original climb_t — never restart the coast timer.
                st.climb_peak_abs_y = max(st.climb_peak_abs_y, abs_y)
                if abs_y < cfg.y_climb_px:
                    # Near baseline: drop liftoff streak credit only — do NOT clear climb_t.
                    self._reset_climb_candidate(st)
                elif st.climb_sign != 0.0 and sign != st.climb_sign:
                    # Alternating signs: revoke liftoff credit; keep climb_t / coast timing.
                    self._revoke_climb_evidence(st)
                    st.climb_sign = sign
                elif abs_y >= cfg.lift_px:
                    st.climb_lift_streak += 1
                    if (
                        st.climb_lift_streak >= cfg.lift_evidence_streak
                        and now >= st.climb_t + cfg.stop_climb_after_s
                    ):
                        st.lifted = True
                        st.lift_t = now
                        st.t_lift_evidence = now - st.t0
                        st.stopping = True
                        st.hover_thr = cfg.float_thr
                        note = (
                            f"liftoff confirmed streak={st.climb_lift_streak} "
                            f"|y|={abs_y:.1f}"
                        )
                else:
                    # Between climb cue and LIFT_PX — do not accumulate peak-only credit.
                    self._revoke_climb_evidence(st)

        # Vertical reversal + altitude lock (decoupled from horizontal velocity).
        # confirmed_hover still requires multi-axis calm via is_visual_stability_evidence.
        if new_valid and meas is not None:
            rev_reliable = (
                snap is not None
                and snap.state == TrackingState.TRACKING
                and meas.valid
                and meas.pose_mode == PoseMode.ABSOLUTE
                and bool(getattr(meas, "absolute_to_origin", False))
            )
            rev_note = self._update_vertical_reversal(st, meas, reliable=rev_reliable)
            if rev_note:
                note = ((note + "; ") if note else "") + rev_note

        st.alt_lock_candidate = False
        # Absolute or local PD samples both count toward altitude lock.
        alt_lock_meas = None
        alt_lock_snap = snap
        if new_valid and meas is not None:
            alt_lock_meas = meas
        elif (
            local_meas is not None
            and st.lifted
            and st.stopping
            and not st.sticks_hold_active
            and self._meas_allows_stick_update(local_meas)
        ):
            alt_lock_meas = local_meas
            alt_lock_snap = ev.new_snap if ev.new_snap is not None else snap
        if not st.alt_locked and st.lifted and st.stopping and alt_lock_meas is not None:
            st.alt_lock_candidate = True
            reject = self._altitude_lock_rejection(st, cfg, alt_lock_snap, alt_lock_meas)
            st.altitude_lock_rejection_reason = reject
            if not reject:
                st.alt_lock_meas_streak += 1
                st.calm_y_samples.append(float(st.obs_y))
                if len(st.calm_y_samples) > ALT_LOCK_Y_HISTORY:
                    st.calm_y_samples = st.calm_y_samples[-ALT_LOCK_Y_HISTORY:]
            else:
                if st.alt_lock_meas_streak > 0:
                    note = ((note + "; ") if note else "") + (
                        f"altitude-lock candidate rejected: {reject} "
                        f"(streak was {st.alt_lock_meas_streak})"
                    )
                st.alt_lock_meas_streak = 0
                st.calm_y_samples.clear()
        elif new_valid or new_invalid or stale:
            if not st.alt_locked:
                if st.alt_lock_candidate and st.altitude_lock_rejection_reason:
                    pass  # already recorded this tick
                st.alt_lock_meas_streak = 0
                st.calm_y_samples.clear()
                if new_invalid or stale:
                    st.altitude_lock_rejection_reason = "tracking_gap_or_invalid"
                st.alt_lock_candidate = bool(st.lifted and st.stopping and new_valid)

        if (
            not st.alt_locked
            and st.lifted
            and st.stopping
            and st.alt_lock_meas_streak >= cfg.vy_lock_streak
            and new_valid
            and not st.altitude_lock_rejection_reason
        ):
            ys = st.calm_y_samples[-cfg.vy_lock_streak :] or [float(st.obs_y)]
            note_lock = self._establish_y_lock(
                st,
                cfg,
                now,
                y_target=float(median(ys)),
                reason="normal",
                sample_note=f"median of {len(ys)} calm samples",
            )
            save_ref = True
            note = ((note + "; ") if note else "") + note_lock
        elif (
            not st.alt_locked
            and st.stopping
            and st.phase == Phase.STOP_CLIMB
            and st.stop_climb_enter_t is not None
            and (now - float(st.stop_climb_enter_t)) >= float(STOP_CLIMB_Y_LOCK_TIMEOUT_S)
            and (
                st.lifted
                # Unconfirmed climb: still off-baseline and vertically calm (not a sign-flip blip).
                or (
                    abs(float(st.obs_y)) >= float(cfg.y_climb_px)
                    and abs(float(st.obs_vy)) <= float(cfg.vy_lock_thresh)
                )
            )
        ):
            # Fallback: lock Y after STOP_CLIMB timeout using last observed y.
            # Does not require absolute / fresh vision — LOCAL/DEGRADED/stale still lock.
            # Does not require the 20 px liftoff streak when a calm climb cue remains.
            if not st.lifted:
                st.lifted = True
                st.lift_t = now
                st.t_lift_evidence = now - st.t0
            used_cached = kind == MeasEventKind.NO_NEW_BUT_FRESH
            if meas is not None:
                age_ms = float(meas.age_ms(now)) if hasattr(meas, "age_ms") else float("nan")
                fid_lock = int(
                    getattr(meas, "frame_id", getattr(meas, "camera_frame_id", -1)) or -1
                )
                st.y_lock_timeout_source = "cached" if used_cached else "new"
            else:
                age_ms = float("nan")
                fid_lock = -1
                st.y_lock_timeout_source = "obs"
            st.y_lock_timeout_meas_age_ms = age_ms
            st.y_lock_timeout_frame_id = fid_lock
            reason = (
                "stop_climb_timeout_cached"
                if used_cached
                else ("stop_climb_timeout_obs" if meas is None else "stop_climb_timeout")
            )
            note_lock = self._establish_y_lock(
                st,
                cfg,
                now,
                y_target=float(st.obs_y),
                reason=reason,
                sample_note=(
                    f"STOP_CLIMB timeout fallback ({st.y_lock_timeout_source} "
                    f"age_ms={age_ms:.1f} frame_id={fid_lock})"
                ),
            )
            save_ref = True
            note = ((note + "; ") if note else "") + note_lock
        elif st.lifted and not st.alt_locked and st.lift_t is not None and (now - st.lift_t) >= cfg.alt_lock_give_up_s:
            self._terminate(
                st, now, f"no calm altitude lock in {cfg.alt_lock_give_up_s:.0f}s after liftoff", SafetyAction.LAND
            )
            return self._decision(st, now)

        # Close escalate / velocity-aware release (fractional close_extra_f).
        self._update_close_extra(
            st,
            cfg,
            now=now,
            new_valid=new_valid,
            new_invalid=new_invalid,
            stale=stale,
            usable_now=usable_now,
            meas=meas,
        )

        # Phase bookkeeping only — final sticks computed once in _decision from base PD.
        # One-way: TAKEOFF → COAST_CLIMB → STOP_CLIMB → HOLD. Never back to TAKEOFF.
        # DEGRADED_HOVER is a peer hover mode; do not force STOP_CLIMB over it.
        closing_hard = st.close_since is not None and not st.close_relieved
        if st.armed and st.post_arm_ok and not st.alt_locked and not st.degraded_hover_active:
            if not st.initial_climb_started:
                want = Phase.TAKEOFF_WALL if closing_hard else Phase.TAKEOFF
                bad = self._set_phase(st, want)
                if bad:
                    note = ((note + "; ") if note else "") + bad
                t0 = st.takeoff_t0 if st.takeoff_t0 is not None else st.t0
                if (now - t0) >= cfg.climb_give_up:
                    self._terminate(st, now, f"no y-change liftoff in {cfg.climb_give_up:.0f}s", SafetyAction.LAND)
                    return self._decision(st, now)
            elif st.climb_t is not None and now < st.climb_t + cfg.stop_climb_after_s:
                bad = self._set_phase(st, Phase.COAST_CLIMB)
                if bad:
                    note = ((note + "; ") if note else "") + bad
            else:
                # Coast thr-cut finished → STOP_CLIMB (awaiting liftoff and/or altitude lock).
                # Never label this wait as TAKEOFF.
                st.hover_thr = cfg.float_thr
                st.stopping = True
                if st.stop_climb_enter_t is None:
                    st.stop_climb_enter_t = now
                bad = self._set_phase(st, Phase.STOP_CLIMB)
                if bad:
                    note = ((note + "; ") if note else "") + bad
                if not st.lifted:
                    t0 = st.takeoff_t0 if st.takeoff_t0 is not None else st.t0
                    if (now - t0) >= cfg.climb_give_up:
                        self._terminate(
                            st,
                            now,
                            f"no confirmed liftoff (LIFT_PX) in {cfg.climb_give_up:.0f}s "
                            f"(initial climb was not retried)",
                            SafetyAction.LAND,
                        )
                        return self._decision(st, now)
            # After a short settle in STOP_CLIMB, enable altitude PD and treat as lifted
            # even if the |y|≥LIFT_PX streak never completed (common when absolute is lost).
            if (
                st.phase == Phase.STOP_CLIMB
                and st.stop_climb_enter_t is not None
                and (now - float(st.stop_climb_enter_t)) >= float(STOP_CLIMB_ENABLE_Y_S)
                and (st.ignore_y or not st.lifted)
            ):
                enabled_y = bool(st.ignore_y)
                st.ignore_y = False
                if not st.lifted:
                    st.lifted = True
                    st.lift_t = now
                    st.t_lift_evidence = now - st.t0
                    st.stopping = True
                    if st.hover_thr is None:
                        st.hover_thr = cfg.float_thr
                if enabled_y:
                    # Avoid a derivative spike when y feedback first enables.
                    self.ctrl.reset_motion()
                    st.obs_vx = st.obs_vy = st.obs_vs = 0.0
                    st.last_obs_capture_t = None
                    st.last_obs_x = st.last_obs_y = st.last_obs_s = None
                    self._prev_pd_capture = None
                note = ((note + "; ") if note else "") + (
                    f"STOP_CLIMB +{STOP_CLIMB_ENABLE_Y_S:.1f}s: enable y / liftoff assumed"
                )
        elif st.armed and st.alt_locked and not st.degraded_hover_active:
            bad = self._set_phase(st, Phase.HOLD)
            if bad:
                note = ((note + "; ") if note else "") + bad

        if st.alt_locked and usable_now and st.confirmed_hover and self.fence_fn is not None:
            fr = self.fence_fn(
                dict(ok=True, x=st.obs_x, y=st.obs_y - st.y_baseline, s=st.obs_s, n=st.obs_n),
                8,
            )
            if fr:
                self._terminate(st, now, fr, SafetyAction.LAND)
                return self._decision(st, now)

        if now >= st.end_mono and st.reason is None:
            self._terminate(st, now, "time is up", SafetyAction.LAND if st.armed else SafetyAction.NONE)

        return self._decision(
            st, now, note=note, save_reference=save_ref, save_local_reference=save_local_ref
        )

    def _update_obs(self, st: FlightState, meas) -> None:
        # Ambiguous axes (conf≈0) hold last observation so rates are not poisoned by zeros.
        conf_x = float(getattr(meas, "conf_x", 1.0) or 0.0)
        conf_y = float(getattr(meas, "conf_y", 1.0) or 0.0)
        conf_s = float(getattr(meas, "conf_s", 1.0) or 0.0)
        x = float(meas.x) if conf_x > 0.0 else (
            float(st.last_obs_x) if st.last_obs_x is not None else float(meas.x)
        )
        y = float(meas.y) if conf_y > 0.0 else (
            float(st.last_obs_y) if st.last_obs_y is not None else float(meas.y)
        )
        s = float(meas.s) if conf_s > 0.0 else (
            float(st.last_obs_s) if st.last_obs_s is not None else float(meas.s)
        )
        # Accepted scale step >10% → abort (broken rematch/carry must not keep flying).
        if (
            conf_s > 0.0
            and st.last_obs_s is not None
            and float(st.last_obs_s) > 1e-6
            and math.isfinite(float(s))
            and float(s) > 1e-6
        ):
            prev_s = float(st.last_obs_s)
            ratio = float(s) / prev_s
            if abs(ratio - 1.0) > float(SCALE_JUMP_ABORT_FRAC) + 1e-12:
                st.scale_jump_abort = True
                st.scale_jump_abort_detail = (
                    f"s {prev_s:.3f}->{float(s):.3f} "
                    f"({100.0 * (ratio - 1.0):+.1f}%)"
                )
        cap = float(meas.capture_t)
        # Detect reference / estimator discontinuities — do not differentiate across them.
        ref_id = int(getattr(meas, "reference_id", -1) or -1)
        method = str(getattr(meas, "match_method", "") or "")
        prev_ref = getattr(st, "_obs_prev_ref_id", None)
        prev_method = getattr(st, "_obs_prev_method", None)
        est_switch = bool(getattr(meas, "estimator_switch", False)) or (
            prev_method is not None
            and method
            and (prev_method.startswith("lk_sim2") != method.startswith("lk_sim2"))
        )
        ref_disc = prev_ref is not None and ref_id >= 0 and int(prev_ref) != ref_id
        discontinuity = bool(getattr(meas, "discontinuity", False)) or ref_disc or est_switch
        try:
            import drone_config as _dc_v

            jump_px = float(getattr(_dc_v, "VISUAL_VX_JUMP_REJECT_PX", 40.0) or 40.0)
        except Exception:
            jump_px = 40.0
        # Per-axis evidence capture times (held values must not refresh their own age).
        if not hasattr(st, "x_evidence_capture_t"):
            st.x_evidence_capture_t = None
            st.y_evidence_capture_t = None
            st.s_evidence_capture_t = None
        vel_reject = ""
        raw_vx = raw_vy = raw_vs = 0.0
        # Explicit None checks — 0.0 is a valid coordinate (P0.2).
        if (
            st.last_obs_capture_t is not None
            and st.last_obs_x is not None
            and st.last_obs_y is not None
            and st.last_obs_s is not None
            and cap > st.last_obs_capture_t
            and not discontinuity
        ):
            dt = max(1e-3, cap - st.last_obs_capture_t)
            if conf_x > 0.0:
                dx = x - float(st.last_obs_x)
                if abs(dx) > jump_px:
                    vel_reject = f"vx_jump_|dx|={abs(dx):.1f}"
                    raw_vx = 0.0
                    # Treat as position correction, not velocity.
                else:
                    raw_vx = dx / dt
                    st.obs_vx = 0.6 * st.obs_vx + 0.4 * raw_vx
            if conf_y > 0.0:
                dy = y - float(st.last_obs_y)
                if abs(dy) > jump_px * 2.0:
                    vel_reject = (vel_reject + "+vy_jump").strip("+")
                    raw_vy = 0.0
                else:
                    raw_vy = dy / dt
                    st.obs_vy = 0.6 * st.obs_vy + 0.4 * raw_vy
            if conf_s > 0.0:
                raw_vs = (s - float(st.last_obs_s)) / dt
                st.obs_vs = 0.6 * st.obs_vs + 0.4 * raw_vs
        elif discontinuity:
            st.obs_vx = st.obs_vy = st.obs_vs = 0.0
            vel_reject = vel_reject or (
                "ref_discontinuity" if ref_disc else "estimator_switch"
            )
        elif st.last_obs_capture_t is None:
            # First sample after gap/init — no derivative across unknown interval
            st.obs_vx = st.obs_vy = st.obs_vs = 0.0
        prev_cap_for_dt = st.last_obs_capture_t
        if conf_x > 0.0:
            st.last_obs_x = x
            st.x_evidence_capture_t = cap
        if conf_y > 0.0:
            st.last_obs_y = y
            st.y_evidence_capture_t = cap
        if conf_s > 0.0:
            st.last_obs_s = s
            st.s_evidence_capture_t = cap
        if st.last_obs_x is None:
            st.last_obs_x = float(meas.x)
        if st.last_obs_y is None:
            st.last_obs_y = float(meas.y)
        if st.last_obs_s is None:
            st.last_obs_s = float(meas.s)
        st.last_obs_capture_t = cap
        st._obs_prev_ref_id = ref_id
        st._obs_prev_method = method
        st.obs_x, st.obs_y, st.obs_s, st.obs_n = (
            float(st.last_obs_x),
            float(st.last_obs_y),
            float(st.last_obs_s),
            int(meas.n),
        )
        capture_dt_ms = (
            1000.0 * max(0.0, cap - float(prev_cap_for_dt))
            if prev_cap_for_dt is not None
            else ""
        )
        # Diagnostics for CSV / replay (attached onto next cmd_info by runtime if present).
        st._vel_diag = {
            "raw_vx": float(raw_vx),
            "raw_vy": float(raw_vy),
            "filtered_vx": float(st.obs_vx),
            "filtered_vy": float(st.obs_vy),
            "velocity_source": "capture_dt",
            "velocity_valid": int(not bool(vel_reject)),
            "velocity_rejection_reason": vel_reject,
            "reference_discontinuity": int(ref_disc),
            "estimator_switch": int(est_switch),
            "position_correction": int(bool(vel_reject) and "jump" in vel_reject),
            "capture_dt_ms": capture_dt_ms,
            "x_evidence_age_ms": (
                1000.0 * max(0.0, cap - float(st.x_evidence_capture_t))
                if st.x_evidence_capture_t is not None
                else ""
            ),
            "y_evidence_age_ms": (
                1000.0 * max(0.0, cap - float(st.y_evidence_capture_t))
                if st.y_evidence_capture_t is not None
                else ""
            ),
            "scale_evidence_age_ms": (
                1000.0 * max(0.0, cap - float(st.s_evidence_capture_t))
                if st.s_evidence_capture_t is not None
                else ""
            ),
        }

    def _clear_close_state(self, st: FlightState) -> None:
        st.close_since = None
        st.close_extra = 0
        st.close_extra_f = 0.0
        st.close_relieved = False
        st.close_last_step_t = None
        st.close_last_decay_t = None
        st.close_last_meas_capture_t = None
        st.close_release_rate = 0.0
        st.close_release_reason = ""
        st.close_extra_before_release = 0.0
        st.close_peak_s = 1.0

    @staticmethod
    def _close_release_rate(cfg: FlightConfig, vs: float) -> float:
        """Stick units/s to remove close_extra while retreating (vs < 0)."""
        vs_lo = float(cfg.close_release_vs_fast)  # more negative = faster
        vs_hi = float(cfg.close_release_vs_start)
        if vs >= vs_hi:
            return 0.0
        if vs <= vs_lo or vs_hi <= vs_lo:
            return float(cfg.close_release_rate_fast)
        # vs_hi (-0.03) → slow; vs_lo (-0.20) → fast
        t = (vs_hi - vs) / (vs_hi - vs_lo)
        return float(cfg.close_release_rate_slow) + t * (
            float(cfg.close_release_rate_fast) - float(cfg.close_release_rate_slow)
        )

    def _update_close_extra(
        self,
        st: FlightState,
        cfg: FlightConfig,
        *,
        now: float,
        new_valid: bool,
        new_invalid: bool,
        stale: bool,
        usable_now: bool,
        meas,
    ) -> None:
        """Accumulate close_extra while approaching; release promptly when retreat begins."""
        if new_invalid or stale:
            # Tracking gap — drop temporary brake; PD/relative paths handle attitude.
            if st.close_since is not None or st.close_extra_f > 0.0:
                self._clear_close_state(st)
            return

        if not usable_now or not st.cmd_fresh:
            # Still allow time-based decay of an active brake if we were already closing.
            if st.close_since is not None and st.close_extra_f > 0.0 and st.close_relieved:
                self._decay_close_extra(st, cfg, now, vs=float(st.obs_vs), reason=st.close_release_reason or "relieved_hold")
            return

        s_now = float(st.obs_s)
        vs_now = float(st.obs_vs)
        scale_conf = float(getattr(meas, "conf_s", 0.0)) if meas is not None else 0.0
        horizon = float(getattr(self.ctrl, "scale_pred_horizon_s", 0.25) or 0.0)
        s_pred = s_now
        if scale_conf >= 0.25 and horizon > 0.0 and vs_now < 0.0:
            s_pred = s_now + vs_now * horizon

        # Enter close mode only on a new reliable absolute measurement.
        if st.close_since is None:
            if new_valid and s_now >= cfg.close_start and scale_conf >= 0.25:
                st.close_since = now
                st.close_peak_s = s_now
                st.close_extra = 0
                st.close_extra_f = 0.0
                st.close_relieved = False
                st.close_last_step_t = now
                st.close_last_decay_t = now
                st.close_last_meas_capture_t = float(meas.capture_t) if meas is not None else None
                st.close_release_rate = 0.0
                st.close_release_reason = ""
                st.close_extra_before_release = 0.0
            return

        # Already in close mode.
        if s_now > st.close_peak_s:
            st.close_peak_s = s_now

        # Hysteresis: resume escalation only on clear renewed approach (never restore decayed amount).
        if st.close_relieved and vs_now >= cfg.close_resume_vs and s_now >= cfg.close_start:
            st.close_relieved = False
            st.close_release_rate = 0.0
            st.close_release_reason = ""
            st.close_last_step_t = now

        # Relief triggers — stop escalating immediately; do not wait for s < close_start.
        relief_reason = ""
        if not st.close_relieved:
            if vs_now <= cfg.close_vs_relief:
                relief_reason = "vs_relief"
            elif s_now <= st.close_peak_s - cfg.close_settle_ds:
                relief_reason = "scale_settled"
            elif scale_conf >= 0.25 and s_pred <= cfg.close_start and vs_now <= cfg.close_release_vs_start:
                relief_reason = "scale_pred_retreat"
            elif vs_now <= cfg.close_release_vs_start:
                relief_reason = "vs_release_start"
            if relief_reason:
                st.close_relieved = True
                st.close_extra_before_release = float(st.close_extra_f)
                st.close_release_reason = relief_reason
                st.close_last_decay_t = now

        retreating = st.close_relieved or vs_now <= cfg.close_release_vs_start
        if retreating and st.close_extra_f > 0.0:
            reason = st.close_release_reason or ("vs_release_start" if vs_now <= cfg.close_release_vs_start else "relieved")
            self._decay_close_extra(st, cfg, now, vs=vs_now, reason=reason)
        elif (
            not st.close_relieved
            and vs_now > cfg.close_release_vs_start
            and s_now >= cfg.close_start
        ):
            # Escalate only on new captures (not every control tick on a cached meas).
            cap = float(meas.capture_t) if meas is not None and hasattr(meas, "capture_t") else None
            new_capture = (
                new_valid
                and cap is not None
                and (st.close_last_meas_capture_t is None or cap > st.close_last_meas_capture_t + 1e-9)
            )
            if new_capture:
                st.close_last_meas_capture_t = cap
                if st.close_last_step_t is not None and now - st.close_last_step_t >= cfg.close_step_s:
                    step = cfg.takeoff_close_step if st.ignore_y else cfg.close_step
                    st.close_extra_f = min(float(cfg.close_max_extra), st.close_extra_f + float(step))
                    st.close_last_step_t = now
            st.close_release_rate = 0.0
            if not st.close_relieved:
                st.close_release_reason = ""

        st.close_extra = int(max(0, min(cfg.close_max_extra, round(st.close_extra_f))))

        # Exit close mode once brake is gone and scale is no longer above start.
        if st.close_extra_f <= 1e-6 and s_now < cfg.close_start:
            self._clear_close_state(st)

    def _decay_close_extra(
        self, st: FlightState, cfg: FlightConfig, now: float, *, vs: float, reason: str
    ) -> None:
        """Time-based release of close_extra_f; rate from filtered scale velocity."""
        if st.close_extra_f <= 0.0:
            st.close_extra = 0
            st.close_release_rate = 0.0
            return
        t_prev = st.close_last_decay_t if st.close_last_decay_t is not None else now
        dt = max(0.0, min(0.25, now - t_prev))  # clamp dt spikes; still time-based
        st.close_last_decay_t = now
        rate = self._close_release_rate(cfg, vs)
        if rate <= 0.0 and st.close_relieved:
            # Relieved but vs not yet in release band — still bleed slowly.
            rate = float(cfg.close_release_rate_slow)
        st.close_release_rate = float(rate)
        st.close_release_reason = reason
        if dt > 0.0 and rate > 0.0:
            st.close_extra_f = max(0.0, st.close_extra_f - rate * dt)
        st.close_extra = int(max(0, min(cfg.close_max_extra, round(st.close_extra_f))))

    def _apply_pd(
        self, st: FlightState, cfg: FlightConfig, meas, now: float, *, local_mode: bool = False
    ) -> None:
        # local_mode kept for call-site compat; local uses the same PD path as absolute.
        del local_mode
        # dt between PD updates from capture timestamps (not control-loop dt)
        prev_cap = getattr(self, "_prev_pd_capture", None)
        if prev_cap is not None and meas.capture_t > prev_cap:
            dt_meas = max(0.02, float(meas.capture_t) - float(prev_cap))
        else:
            dt_meas = 0.05
        self._prev_pd_capture = float(meas.capture_t)

        # Only command axes that have a clear observation (conf>0); others → 0 error.
        conf_x = float(getattr(meas, "conf_x", 1.0) or 0.0)
        conf_y = float(getattr(meas, "conf_y", 1.0) or 0.0)
        conf_s = float(getattr(meas, "conf_s", 0.0) or 0.0)
        x_cmd = float(meas.x) if conf_x > 0.0 else 0.0
        if st.ignore_y or conf_y <= 0.0:
            y_cmd = 0.0
        else:
            y_cmd = float(meas.y) - st.y_baseline
        # When conf_s==0 (e.g. edge-normal fail), hold last trusted scale in the PD
        # state so the scale-rate channel is not jerked by a synthetic s=1.
        if conf_s > 0.0:
            s_cmd = float(meas.s)
        elif st.last_obs_s is not None:
            s_cmd = float(st.last_obs_s)
        else:
            s_cmd = 1.0
        (roll, pitch, thr), info = self.ctrl.step(
            x_cmd,
            y_cmd,
            s_cmd,
            dt_meas,
            learn_trim=bool(cfg.persist_trim and st.confirmed_hover and st.alt_locked),
            scale_weight=conf_s,
            frame_id=getattr(meas, "frame_id", None),
        )
        if st.ignore_y:
            bias = int(self.ctrl.pitch_bias)
            pitch_corr = pitch - bias
            raw_roll = int(roll * cfg.takeoff_roll_gain)
            st.roll_before_limit = int(raw_roll)
            st.roll_limit_mode = "takeoff"
            st.roll_limit_value = int(cfg.takeoff_roll_limit)
            st.roll_saturated = abs(int(raw_roll)) >= int(cfg.takeoff_roll_limit)
            roll = int(max(-cfg.takeoff_roll_limit, min(cfg.takeoff_roll_limit, raw_roll)))
            pitch_lim = int(getattr(self.ctrl, "pitch_limit", 72) or 72)
            pitch = int(
                max(-pitch_lim, min(pitch_lim, bias + pitch_corr * cfg.takeoff_pitch_gain))
            )
            # Recompute attitude thr compensation from post-gain sticks (step() saw pre-gain pitch).
            roll_dem = abs(roll) / max(float(cfg.takeoff_roll_limit), 1.0)
            pitch_dem = abs(pitch - bias) / max(float(getattr(self.ctrl, "limit", 30)), 1.0)
            att_demand = max(roll_dem, pitch_dem)
            lo = float(getattr(self.ctrl, "att_priority_start", 0.25))
            hi = float(getattr(self.ctrl, "att_priority_full", 0.80))
            if att_demand <= lo or hi <= lo:
                att_yield = 0.0
            elif att_demand >= hi:
                att_yield = 1.0
            else:
                att_yield = (att_demand - lo) / (hi - lo)
            boost = float(getattr(self.ctrl, "att_thr_boost", cfg.att_thr_boost_max))
            info = dict(info)
            info["thr_att"] = boost * att_yield
            info["att_demand"] = att_demand
            info["att_yield"] = att_yield
        st.cmd_roll = int(roll)
        info = dict(info)
        # Evidence ages for command expiration (capture-time based).
        try:
            import drone_config as _dc_e

            expire_ms = float(getattr(_dc_e, "VISUAL_CMD_EXPIRE_MS", 350.0) or 350.0)
        except Exception:
            expire_ms = 350.0
        cap_now = float(getattr(meas, "capture_t", now) or now)
        s_age_ms = (
            1000.0 * max(0.0, cap_now - float(st.s_evidence_capture_t))
            if getattr(st, "s_evidence_capture_t", None) is not None
            else 1e9
        )
        x_age_ms = (
            1000.0 * max(0.0, cap_now - float(st.x_evidence_capture_t))
            if getattr(st, "x_evidence_capture_t", None) is not None
            else 1e9
        )

        if conf_s > 0.0:
            st.cmd_pitch = int(pitch)
            st.last_scale_pitch = int(pitch)
            st._last_scale_pitch_cap = cap_now
            info["pitch_held_no_scale"] = 0.0
            info["pitch_expiration_reason"] = ""
            info["pitch_feedback_weight"] = 1.0
        else:
            # Scale lost: hold last pitch only until evidence expires, then ease to bias.
            bias = int(getattr(self.ctrl, "pitch_bias", 0) or 0)
            if st.last_scale_pitch is not None and expire_ms > 0 and s_age_ms <= expire_ms:
                # Linear fade of visual correction toward bias.
                w = max(0.0, 1.0 - (s_age_ms / expire_ms))
                held = int(st.last_scale_pitch)
                st.cmd_pitch = int(round(bias + w * (held - bias)))
                info["pitch_held_no_scale"] = 1.0
                info["pitch_expiration_reason"] = "holding_scale_evidence"
                info["pitch_feedback_weight"] = float(w)
            elif st.last_scale_pitch is not None and expire_ms > 0:
                st.cmd_pitch = bias
                st.last_scale_pitch = None
                info["pitch_held_no_scale"] = 0.0
                info["pitch_expiration_reason"] = f"expired_scale_age_ms={s_age_ms:.0f}"
                info["pitch_feedback_weight"] = 0.0
            else:
                st.cmd_pitch = bias if st.last_scale_pitch is None else int(st.last_scale_pitch)
                info["pitch_held_no_scale"] = 1.0 if st.last_scale_pitch is not None else 0.0
                info["pitch_expiration_reason"] = "hold_disabled_or_no_evidence"
                info["pitch_feedback_weight"] = 1.0 if st.last_scale_pitch is not None else 0.0
            info["pitch"] = float(st.cmd_pitch)
            # Match thr_att to the pitch we actually command (not the discarded PD pitch).
            bias = int(getattr(self.ctrl, "pitch_bias", 0) or 0)
            roll_lim = float(
                st.roll_limit_value
                if st.roll_limit_value
                else getattr(self.ctrl, "limit", 30)
            )
            pitch_lim = float(getattr(self.ctrl, "pitch_limit", 72) or 72)
            roll_dem = abs(int(roll)) / max(roll_lim, 1.0)
            pitch_dem = abs(int(st.cmd_pitch) - bias) / max(pitch_lim, 1.0)
            att_demand = max(roll_dem, pitch_dem)
            lo = float(getattr(self.ctrl, "att_priority_start", 0.25))
            hi = float(getattr(self.ctrl, "att_priority_full", 0.80))
            if att_demand <= lo or hi <= lo:
                att_yield = 0.0
            elif att_demand >= hi:
                att_yield = 1.0
            else:
                att_yield = (att_demand - lo) / (hi - lo)
            boost = float(getattr(self.ctrl, "att_thr_boost", cfg.att_thr_boost_max))
            info["thr_att"] = boost * att_yield
            info["att_demand"] = float(att_demand)
            info["att_yield"] = float(att_yield)
        # Expire unsupported roll when horizontal evidence is stale (conf_x==0 path
        # already zeros x_cmd; also fade any residual after expire_ms).
        if conf_x > 0.0:
            info["roll_feedback_weight"] = 1.0
            info["roll_expiration_reason"] = ""
        elif expire_ms > 0 and x_age_ms > expire_ms:
            st.cmd_roll = 0
            info["roll"] = 0.0
            info["roll_feedback_weight"] = 0.0
            info["roll_expiration_reason"] = f"expired_x_age_ms={x_age_ms:.0f}"
        else:
            w = max(0.0, 1.0 - (x_age_ms / expire_ms)) if expire_ms > 0 else 1.0
            st.cmd_roll = int(round(float(st.cmd_roll) * w))
            info["roll"] = float(st.cmd_roll)
            info["roll_feedback_weight"] = float(w)
            info["roll_expiration_reason"] = "holding_x_evidence"
        info["x_evidence_age_ms"] = float(x_age_ms) if x_age_ms < 1e8 else ""
        info["scale_evidence_age_ms"] = float(s_age_ms) if s_age_ms < 1e8 else ""
        info["command_source_per_axis"] = (
            f"roll={'vision' if conf_x>0 else 'expire'};"
            f"pitch={'vision' if conf_s>0 else 'expire'};"
            f"thr=pd"
        )
        # Split: altitude correction vs attitude compensation (core applies att in all post-climb phases).
        st.cmd_thr_pd = int(round(float(info.get("thr_alt", thr))))
        st.cmd_thr_att = int(round(max(0.0, float(info.get("thr_att", 0.0)))))
        st.cmd_info = info

    def _apply_relative_damping(self, st: FlightState, cfg: FlightConfig, meas, now: float) -> None:
        """Rate-only damping from relative pose. Never treats x/y/s as absolute position."""
        x, y, s = float(meas.x), float(meas.y), float(meas.s)
        cap = float(meas.capture_t)
        if (
            st.rel_last_capture_t is not None
            and st.rel_last_x is not None
            and cap > st.rel_last_capture_t
        ):
            dt = max(1e-3, cap - st.rel_last_capture_t)
            raw_vx = (x - float(st.rel_last_x)) / dt
            raw_vy = (y - float(st.rel_last_y or 0.0)) / dt
            raw_vs = (s - float(st.rel_last_s or 1.0)) / dt
            st.rel_vx = 0.6 * st.rel_vx + 0.4 * raw_vx
            st.rel_vy = 0.6 * st.rel_vy + 0.4 * raw_vy
            st.rel_vs = 0.6 * st.rel_vs + 0.4 * raw_vs
        else:
            st.rel_vx = st.rel_vy = st.rel_vs = 0.0
        st.rel_last_x, st.rel_last_y, st.rel_last_s = x, y, s
        st.rel_last_capture_t = cap

        # Damping only (kv terms); no position KP, no altitude lock path.
        roll = int(max(-cfg.takeoff_roll_limit, min(cfg.takeoff_roll_limit, round(cfg.rel_damp_kv * st.rel_vx))))
        pitch_corr = int(round(-cfg.rel_damp_kvs * st.rel_vs))
        bias = int(self.ctrl.pitch_bias)
        pitch = int(max(-90, min(90, bias + pitch_corr)))
        st.cmd_roll = roll
        st.cmd_pitch = pitch
        st.cmd_thr_pd = 0  # never altitude correction from relative
        # Light attitude thr compensation from damping demand (bounded).
        att_dem = max(abs(roll) / max(cfg.takeoff_roll_limit, 1), abs(pitch_corr) / 30.0)
        att_yield = float(max(0.0, min(1.0, (att_dem - 0.25) / 0.55))) if att_dem > 0.25 else 0.0
        st.cmd_thr_att = int(round(max(0.0, min(cfg.att_thr_boost_max, cfg.att_thr_boost_max * att_yield))))
        st.cmd_info = dict(
            thr_alt=0.0,
            thr_alt_raw=0.0,
            thr_att=float(st.cmd_thr_att),
            alt_cut_eligible=0.0,
            alt_cut_allow=0.0,
            vs=float(st.rel_vs),
            vx=float(st.rel_vx),
            vy=float(st.rel_vy),
            s_pred=float(s),
            pitch_from_s=0.0,
            pitch_from_vs=float(-cfg.rel_damp_kvs * st.rel_vs),
            relative_damping=1.0,
        )

    def _post_takeoff_thr_guards(
        self,
        st: FlightState,
        roll: int,
        pitch: int,
        thr: float,
        *,
        force_block_alt_cut: bool = False,
    ) -> int:
        """Outside takeoff: clamp thr to ±thr_*_after_takeoff; with attitude demand,
        keep at least float/hover unless alt_cut_allow.

        force_block_alt_cut: used while sticks are held after vision loss — a frozen
        allow=1 must not keep cutting thr under held pitch/roll (decisions 197–204
        on 200731). current_eq_ref holds keep the last altitude cut.
        """
        if not (st.armed and st.post_arm_ok and st.initial_climb_started):
            return int(round(thr))
        if st.phase in (Phase.TAKEOFF, Phase.TAKEOFF_WALL):
            return int(round(thr))
        cfg = self.cfg
        thr = max(float(thr), float(cfg.thr_min_after_takeoff))
        thr = min(thr, float(cfg.thr_max_after_takeoff))
        allow = bool(float((st.cmd_info or {}).get("alt_cut_allow", 0.0) or 0.0))
        if force_block_alt_cut:
            allow = False
        if (int(roll) != 0 or int(pitch) != 0) and not allow:
            floor = float(st.hover_thr if st.hover_thr is not None else cfg.float_thr)
            thr = max(thr, floor)
        return int(round(thr))

    def _compute_applied(self, st: FlightState) -> Tuple[int, int, int]:
        """Final stick offsets from cached base PD + close_extra + phase thr (idempotent)."""
        cfg = self.cfg
        if st.phase == Phase.LAND or st.safety == SafetyAction.LAND:
            st.thr_phase_base = 0.0
            return 0, 0, 0
        if st.phase == Phase.ARMING and st.arm_i < len(cfg.arm_steps):
            st.thr_phase_base = float(int(cfg.arm_steps[st.arm_i][0]) - 128)
            return 0, 0, int(st.thr_phase_base)
        if st.phase in (Phase.WAITING_FOR_REFERENCE, Phase.POST_ARM_VALIDATION) and not st.post_arm_ok:
            st.thr_phase_base = 0.0
            return 0, 0, 0
        # Freeze last thr/pitch/roll while waiting for a valid current≠ref match.
        if st.sticks_hold_active and self._stick_hold_applicable(st):
            roll_h, pitch_h = int(st.held_roll), int(st.held_pitch)
            # Vision-loss holds do not refresh PD, so a frozen allow=1 must not
            # keep cutting under held attitude. current_eq_ref still has the last y.
            thr_h = self._post_takeoff_thr_guards(
                st,
                roll_h,
                pitch_h,
                float(st.held_thr),
                force_block_alt_cut=not self._hold_keeps_altitude(st),
            )
            st.thr_phase_base = float(thr_h)
            return roll_h, pitch_h, thr_h

        # Attitude from unchanged base PD cache (+ close_extra applied once here).
        # close_extra decays on relief; never keep a stale full brake after retreat.
        if st.cmd_fresh:
            roll, pitch = int(st.cmd_roll), int(st.cmd_pitch)
            st.pitch_before_close_extra = int(pitch)
            extra = int(st.close_extra)
            if extra > 0 and not st.relative_damping_active:
                pitch = int(max(-90, pitch - extra))
            st.pitch_after_close_extra = int(pitch)
            if st.close_since is not None and not st.close_relieved and not st.relative_damping_active:
                st.roll_before_limit = int(roll)
                st.roll_limit_mode = "close"
                st.roll_limit_value = int(cfg.close_roll_limit)
                st.roll_saturated = abs(int(roll)) >= int(cfg.close_roll_limit)
                roll = int(max(-cfg.close_roll_limit, min(cfg.close_roll_limit, roll)))
            elif not st.roll_limit_mode:
                lim = int(getattr(self.ctrl, "limit", 30))
                st.roll_before_limit = int(roll)
                st.roll_limit_mode = "normal"
                st.roll_limit_value = lim
                st.roll_saturated = abs(int(roll)) >= lim
        else:
            roll, pitch = 0, int(self.ctrl.pitch_bias)
            st.pitch_before_close_extra = int(pitch)
            st.pitch_after_close_extra = int(pitch)
            st.attitude_suppress_reason = st.attitude_suppress_reason or "cmd_not_fresh"

        if cfg.debug_roll_zero:
            roll = 0

        att = int(st.cmd_thr_att) if st.cmd_fresh else 0
        att = int(max(0, min(int(round(cfg.att_thr_boost_max)), att)))

        # Phase base thr + optional altitude PD + attitude compensation (not climb_thr).
        # thr_alt (cmd_thr_pd) embeds alt_cut_allow: eligible lower-altitude cuts are
        # always allowed (full thr-cut); thr_att still boosts for attitude demand.
        if st.phase == Phase.HOLD:
            base = float(st.hover_thr if st.hover_thr is not None else cfg.float_thr)
            alt = float(st.cmd_thr_pd) if st.cmd_fresh else 0.0
            st.thr_phase_base = base
            thr = base + alt + float(att)
        elif st.phase == Phase.DEGRADED_HOVER:
            # Float throttle + LOCAL PD or RELATIVE damping; never climb_thr / TAKEOFF.
            # Apply altitude PD whenever fresh (same as HOLD) — do not wait for alt_locked,
            # or thr_alt / alt_cut_allow never reach the motors during pre-lock hover.
            base = float(st.hover_thr if st.hover_thr is not None else cfg.float_thr)
            alt = float(st.cmd_thr_pd) if (st.cmd_fresh and st.local_tracking_active) else 0.0
            st.thr_phase_base = base
            thr = base + alt + float(att)
        elif st.phase == Phase.STOP_CLIMB:
            base = float(st.hover_thr if st.hover_thr is not None else cfg.float_thr)
            alt = float(st.cmd_thr_pd) if st.cmd_fresh else 0.0
            st.thr_phase_base = base
            thr = base + alt + float(att)
        elif st.phase == Phase.COAST_CLIMB:
            # Thr-cut ramp only while attitude is idle. Nonzero pitch/roll uses the
            # same float base as STOP_CLIMB so attitude demand is not under-powered.
            if int(roll) != 0 or int(pitch) != 0:
                base = float(st.hover_thr if st.hover_thr is not None else cfg.float_thr)
            else:
                base = float(st.ramp)
            st.thr_phase_base = base
            thr = base + float(att)
        elif st.phase in (Phase.TAKEOFF, Phase.TAKEOFF_WALL):
            if st.initial_climb_started:
                base = float(st.hover_thr if st.hover_thr is not None else cfg.float_thr)
                st.thr_phase_base = base
                thr = base + float(att)
            else:
                # Initial climb only — no attitude boost path that could mimic climb_thr changes.
                st.thr_phase_base = float(cfg.climb_thr)
                thr = float(cfg.climb_thr)
        elif st.armed and st.post_arm_ok and st.initial_climb_started and not st.alt_locked:
            base = float(st.hover_thr if st.hover_thr is not None else cfg.float_thr)
            st.thr_phase_base = base
            thr = base + float(att)
        else:
            st.thr_phase_base = 0.0
            thr = 0.0

        thr = self._post_takeoff_thr_guards(st, int(roll), int(pitch), thr)
        thr = int(max(-127, min(127, thr)))
        # While cutting throttle (thr < 0), keep lateral stick as-is (×1; was ×1.5).
        if thr < 0 and int(roll) != 0:
            roll = int(round(int(roll) * 1.0))
            roll = int(max(-75, min(75, roll)))
        return int(roll), int(pitch), thr

    def _limit_thr_decision_step(self, st: FlightState, thr: int) -> int:
        """In HOLD, cap |throttle change| per camera frame at MAX_THR_CHANGE.

        Other phases send the requested throttle. The previous decision's
        throttle is still recorded, so the first HOLD decision slews from
        the value that was actually sent just before hold.
        Later decisions on the same camera frame stay inside that frame's
        window. With no frame id, each decision is its own window.
        """
        thr = int(thr)
        prev = st.last_decision_thr
        if prev is not None and st.phase == Phase.HOLD:
            step = _max_thr_change()
            fid = int(st.last_meas_frame_id)
            if fid >= 0 and fid == int(st.thr_limit_frame_id) and st.thr_frame_base is not None:
                base = int(st.thr_frame_base)
            else:
                base = int(prev)
                if fid >= 0:
                    st.thr_limit_frame_id = fid
                    st.thr_frame_base = base
            thr = int(max(base - step, min(base + step, thr)))
        st.last_decision_thr = thr
        return thr

    def _decision(
        self,
        st: FlightState,
        now: float,
        note: Optional[str] = None,
        save_reference: bool = False,
        save_local_reference: bool = False,
        try_origin_lock: bool = False,
    ) -> TickDecision:
        self._refresh_local_elapsed(st, now)
        req_r, req_p, req_t = self._compute_applied(st)
        roll_factor = _positive_env_factor("ROLL_FACTOR")
        pitch_factor = _positive_env_factor("PITCH_FACTOR")
        holding = bool(st.sticks_hold_active and self._stick_hold_applicable(st))
        # Scale the newly decided attitude once. A hold re-emits the already
        # scaled sticks, so the factors are not applied a second time.
        if not holding:
            req_r = _scale_stick_offset(req_r, roll_factor)
            req_p = _scale_stick_offset(req_p, pitch_factor)
        req_t = self._limit_thr_decision_step(st, int(req_t))
        rb, pb, tb = 128 + req_r, 128 + req_p, 128 + req_t
        # Snapshot last emitted sticks whenever we are not freezing them.
        if not st.sticks_hold_active:
            st.held_roll = int(req_r)
            st.held_pitch = int(req_p)
            st.held_thr = int(req_t)

        m_ok = st.meas_kind in (MeasEventKind.NEW_VALID, MeasEventKind.NO_NEW_BUT_FRESH)
        if st.local_tracking_active and st.cmd_fresh:
            m_ok = True  # visual OK for logging; absolute watchdog still uses last_usable_capture_t
        info = dict(st.cmd_info) if st.cmd_info else {}
        # Publish post-thr-cut applied sticks (not raw PD) so UI/CSV consumers see
        # the thr<0 roll path (×1, still ±75 clamp).
        info["roll"] = float(req_r)
        info["pitch"] = float(req_p)
        info["thr"] = float(req_t)
        info["roll_factor"] = float(roll_factor)
        info["pitch_factor"] = float(pitch_factor)
        info["sticks_hold_active"] = 1.0 if st.sticks_hold_active else 0.0
        info["sticks_hold_reason"] = st.sticks_hold_reason
        info["vx"] = st.obs_vx
        info["vy"] = st.obs_vy
        info["obs_vx"] = st.obs_vx
        info["obs_vy"] = st.obs_vy
        info["vs"] = info.get("vs", st.obs_vs)
        info["alt_lock_meas_streak"] = float(st.alt_lock_meas_streak)
        info["vertical_reversal_detected"] = 1.0 if st.vertical_reversal_detected else 0.0
        info["altitude_lock_candidate"] = 1.0 if st.alt_lock_candidate else 0.0
        info["altitude_lock_rejection_reason"] = st.altitude_lock_rejection_reason
        info["y_baseline"] = st.y_baseline
        info["alt_locked"] = 1.0 if st.alt_locked else 0.0
        if st.stop_climb_enter_t is not None:
            info["stop_climb_elapsed_s"] = max(0.0, float(now) - float(st.stop_climb_enter_t))
            info["y_lock_timeout_pending"] = (
                1.0
                if (
                    not st.alt_locked
                    and (float(now) - float(st.stop_climb_enter_t)) >= float(STOP_CLIMB_Y_LOCK_TIMEOUT_S)
                )
                else 0.0
            )
        else:
            info["stop_climb_elapsed_s"] = ""
            info["y_lock_timeout_pending"] = 0.0
        info["y_lock_reason"] = st.y_lock_reason
        info["y_lock_target"] = float(st.y_baseline) if st.alt_locked else ""
        info["y_lock_timeout_source"] = st.y_lock_timeout_source
        info["y_lock_timeout_meas_age_ms"] = (
            ""
            if st.y_lock_timeout_meas_age_ms != st.y_lock_timeout_meas_age_ms
            else float(st.y_lock_timeout_meas_age_ms)
        )
        info["y_lock_timeout_frame_id"] = float(st.y_lock_timeout_frame_id)
        info["roll_limit_mode"] = st.roll_limit_mode
        info["roll_limit_value"] = float(st.roll_limit_value)
        info["roll_saturated"] = 1.0 if st.roll_saturated else 0.0
        info["roll_before_limit"] = float(st.roll_before_limit)
        # Keep FlightState mirror for continuous CSV even before lock.
        st.y_lock_timeout_pending = bool(info["y_lock_timeout_pending"])
        info["initial_climb_started"] = 1.0 if st.initial_climb_started else 0.0
        info["liftoff_confirmed"] = 1.0 if st.lifted else 0.0
        info["last_invalid_phase_transition"] = st.last_invalid_phase_transition
        info["thr_phase_base"] = float(st.thr_phase_base)
        # Applied altitude PD (may be attitude-suppressed); raw is pre-suppress demand.
        info["thr_alt"] = float(st.cmd_thr_pd) if st.cmd_fresh else 0.0
        if "thr_alt_raw" not in info:
            info["thr_alt_raw"] = float(info["thr_alt"])
        info["thr_att"] = float(st.cmd_thr_att) if st.cmd_fresh else 0.0
        info["alt_cut_eligible"] = float(info.get("alt_cut_eligible", 0.0) or 0.0)
        info["alt_cut_allow"] = float(info.get("alt_cut_allow", 0.0) or 0.0)
        info["thr_final"] = float(req_t)
        info["s_pred"] = float(info.get("s_pred", st.obs_s))
        info["pitch_from_s"] = float(info.get("pitch_from_s", 0.0))
        info["pitch_from_vs"] = float(info.get("pitch_from_vs", 0.0))
        info["relative_damping_active"] = 1.0 if st.relative_damping_active else 0.0
        info["attitude_suppress_reason"] = st.attitude_suppress_reason
        info["vs_filt"] = float(info.get("vs", st.obs_vs))
        info["close_relieved"] = 1.0 if st.close_relieved else 0.0
        info["close_release_rate"] = float(st.close_release_rate)
        info["close_release_reason"] = st.close_release_reason
        info["close_extra_before_release"] = float(st.close_extra_before_release)
        info["pitch_before_close_extra"] = float(st.pitch_before_close_extra)
        info["pitch_after_close_extra"] = float(st.pitch_after_close_extra)
        info["local_reference_active"] = 1.0 if st.local_tracking_active else 0.0
        info["local_reference_id"] = float(st.local_reference_id)
        info["local_reference_age_ms"] = float(st.local_reference_age_ms)
        info["local_candidate_score"] = st.local_candidate_score
        info["local_validation_streak"] = float(st.local_validation_streak)
        info["local_rejection_reason"] = st.local_rejection_reason
        info["local_rejection_value"] = st.local_rejection_value
        info["local_rejection_threshold"] = st.local_rejection_threshold
        info["local_reset_count"] = float(st.local_reset_count)
        info["time_since_absolute_ms"] = float(st.time_since_absolute_ms)
        info["time_since_usable_visual_ms"] = float(st.time_since_usable_visual_ms)
        info["absolute_recovery_attempts"] = float(st.absolute_recovery_attempts)
        info["absolute_recovery_success"] = 1.0 if st.absolute_recovery_success else 0.0
        info["local_x"] = float(st.local_x)
        info["local_y"] = float(st.local_y)
        info["local_scale"] = float(st.local_scale)
        info["local_acquisition_attempted"] = 1.0 if st.local_acquisition_attempted else 0.0
        info["local_acquisition_state"] = st.local_acquisition_state
        info["local_candidate_count"] = float(st.local_candidate_count)
        info["local_candidate_frame_id"] = float(st.local_candidate_frame_id)
        info["local_candidate_age_ms"] = st.local_candidate_age_ms
        info["local_candidate_sharpness"] = st.local_candidate_sharpness
        info["local_candidate_feature_count"] = st.local_candidate_feature_count
        info["local_candidate_spatial_coverage"] = st.local_candidate_spatial_coverage
        info["local_validation_inliers"] = st.local_validation_inliers
        info["local_validation_inlier_ratio"] = st.local_validation_inlier_ratio
        info["local_validation_reprojection_error"] = st.local_validation_reprojection_error
        info["local_validation_rotation"] = st.local_validation_rotation
        info["local_validation_translation"] = st.local_validation_translation
        info["local_validation_scale"] = st.local_validation_scale
        info["local_validation_required"] = float(st.local_validation_required)
        info["frame_processing_budget_ms"] = st.frame_processing_budget_ms
        info["absolute_matching_duration_ms"] = st.absolute_matching_duration_ms
        info["absolute_relocalization_duration_ms"] = st.absolute_relocalization_duration_ms
        info["local_candidate_selection_duration_ms"] = st.local_candidate_selection_duration_ms
        info["local_validation_duration_ms"] = st.local_validation_duration_ms
        info["budget_remaining_before_local_ms"] = st.budget_remaining_before_local_ms
        info["budget_remaining_after_local_ms"] = st.budget_remaining_after_local_ms
        info["local_skipped_due_to_budget"] = 1.0 if st.local_skipped_due_to_budget else 0.0
        info["local_acquisition_attempt_count"] = float(st.local_acquisition_attempt_count)
        info["degraded_hover_active"] = 1.0 if st.degraded_hover_active else 0.0
        info["degraded_hover_duration_ms"] = float(st.degraded_hover_duration_ms)
        info["active_control_source"] = st.active_control_source
        info["degraded_hover_entry_reason"] = st.degraded_hover_entry_reason
        info["degraded_hover_exit_reason"] = st.degraded_hover_exit_reason
        info["reliable_visual_age_ms"] = float(st.reliable_visual_age_ms)
        info["relative_only_duration_ms"] = float(st.relative_only_duration_ms)
        info["accumulated_relative_displacement"] = float(st.accumulated_relative_displacement)
        info["accumulated_tracking_uncertainty"] = float(st.accumulated_tracking_uncertainty)
        info["landing_trigger_reason"] = st.landing_trigger_reason or (st.reason or "")
        # Velocity / evidence freshness diagnostics from _update_obs.
        vel_diag = getattr(st, "_vel_diag", None)
        if isinstance(vel_diag, dict):
            for k, v in vel_diag.items():
                if k not in info or info.get(k) in ("", None):
                    info[k] = v

        return TickDecision(
            phase=st.phase,
            stick_bytes=(int(rb), int(pb), int(tb), 128),
            reason=st.reason,
            safety=st.safety,
            meas_kind=st.meas_kind,
            req_roll=int(req_r),
            req_pitch=int(req_p),
            req_thr=int(req_t),
            m_ok=m_ok,
            obs=dict(
                x=st.obs_x,
                y=st.obs_y,
                s=st.obs_s,
                n=float(st.obs_n),
                vx=st.obs_vx,
                vy=st.obs_vy,
            ),
            info=info,
            ignore_y=st.ignore_y,
            armed=st.armed,
            hover_thr=st.hover_thr,
            close_extra=st.close_extra,
            alt_lock_streak=st.alt_lock_meas_streak,
            hover_streak=st.hover_confirm_meas_streak,
            confirmed_hover=st.confirmed_hover,
            note=note,
            save_reference=save_reference,
            save_local_reference=save_local_reference,
            try_origin_lock=try_origin_lock,
        )


def _max_thr_change() -> int:
    """Absolute HOLD throttle step allowed per camera frame. Env MAX_THR_CHANGE."""
    raw = (os.environ.get("MAX_THR_CHANGE") or "").strip()
    if not raw:
        return int(THR_SLEW_PER_DECISION)
    try:
        value = float(raw)
    except ValueError:
        return int(THR_SLEW_PER_DECISION)
    if not math.isfinite(value) or value < 0.0:
        return int(THR_SLEW_PER_DECISION)
    return int(round(value))


def _positive_env_factor(name: str, default: float = 1.0) -> float:
    """Read a positive real factor. Invalid or non-positive values keep the default."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        return float(default)
    if not math.isfinite(value) or value <= 0.0:
        return float(default)
    return float(value)


def _scale_stick_offset(value: int, factor: float) -> int:
    scaled = int(round(float(value) * float(factor)))
    return int(max(-128, min(127, scaled)))


def make_flight_config(**overrides) -> FlightConfig:
    """Shared production defaults for runtime and replay. Overrides must be intentional."""
    cfg = FlightConfig()
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise TypeError(f"unknown FlightConfig field: {k}")
        setattr(cfg, k, v)
    return cfg
