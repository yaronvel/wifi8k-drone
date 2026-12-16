"""Adaptive takeoff-throttle calibration for wall-hover (offline / operator-supervised).

Separate from hover trim and attitude calibration. Recommendations are advisory only:
never auto-applied to live commands, never used to raise throttle after vision loss.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Module file may live under real/ufo/ or real/ufo/_yaron/<sha>/ when the main console
# extracts a historical commit. Persistent calibration must NOT follow __file__.
_MODULE_DIR = Path(__file__).resolve().parent
SCHEMA_VERSION = 1
_STORE_LOCK = __import__("threading").RLock()


def resolve_workspace_root(explicit: Optional[str | Path] = None) -> Path:
    """Stable real/ufo root for CLI, main console, and _yaron/<sha> execution."""
    if explicit is not None:
        return Path(explicit).resolve()
    env = (os.environ.get("UFO_WORKSPACE") or os.environ.get("UFO_UFO_ROOT") or "").strip()
    if env:
        return Path(env).resolve()
    here = _MODULE_DIR
    # Extracted historical commit: .../real/ufo/_yaron/<sha>
    if here.parent.name == "_yaron":
        return here.parent.parent.resolve()
    # Development / direct: .../real/ufo
    if (here / "ufo_fly.py").exists() or (here / "console.py").exists():
        return here.resolve()
    # Fallback: if HERE was remapped by console to a string/path on the module
    remapped = globals().get("HERE")
    if remapped is not None:
        p = Path(remapped)
        if (p / "ufo_fly.py").exists() or p.name == "ufo":
            return p.resolve()
    return here.resolve()


def resolve_calibration_store(workspace: Optional[str | Path] = None) -> Path:
    """Persistent store outside dynamically extracted commit directories."""
    env = (os.environ.get("UFO_TAKEOFF_CALIBRATION_STORE") or "").strip()
    if env:
        return Path(env).resolve()
    ws = resolve_workspace_root(workspace)
    return (ws / "flights" / "takeoff_calibration.json").resolve()


# Back-compat aliases (may be remapped by main console to the real ufo folder).
HERE = resolve_workspace_root()
DEFAULT_STORE = resolve_calibration_store()

# Ascending staircase (offsets relative to mid-stick 128). Never exceed +60.
DEFAULT_THR_MIN = 20
DEFAULT_THR_MAX = 60
STAIRCASE_OFFSETS = (20, 25, 30, 35, 40, 45, 50, 55, 60)

# Controllability: short windows after motion are unsafe even if power was enough.
MIN_USEFUL_CONTROL_WINDOW_S = 0.25
MIN_MOVING_FRAMES = 3

# Kept for SessionMeta / classify compatibility (staircase does not use posterior bounds).
DEFAULT_MIN_DECISIVE_FOR_BOUND = 1
DEFAULT_MAX_POSTERIOR_STD_FOR_BOUND = 0.22
DEFAULT_MEAN_INSUFFICIENT = 0.30
DEFAULT_MEAN_SUFFICIENT = 0.70

# Live runner vision / freeze guards
CAMERA_FREEZE_S = 0.40
POST_ARM_FRESH_FRAMES = 3
POST_ARM_VALIDATE_S = 1.5
BAD_TRACK_ABORT_STREAK = 2
MEASUREMENT_STALE_MS = 250.0


class PhysicalOutcome(str, Enum):
    """Operator-confirmed (or high-confidence) physical ground truth."""

    UNKNOWN = "UNKNOWN"
    GROUNDED = "GROUNDED"
    LIFTED = "LIFTED"
    EXCESSIVE = "EXCESSIVE"  # left ground violently / uncontrolled


class VisionQuality(str, Enum):
    GOOD = "GOOD"
    DEGRADED = "DEGRADED"
    LOST = "LOST"
    FROZEN = "FROZEN"
    INSUFFICIENT_TIME = "INSUFFICIENT_TIME"


class TrialOutcome(str, Enum):
    VERIFIED_GROUNDED = "VERIFIED_GROUNDED"
    VERIFIED_LIFTOFF = "VERIFIED_LIFTOFF"
    EXCESSIVE_MOTION = "EXCESSIVE_MOTION"
    VISION_LOST = "VISION_LOST"
    INCONCLUSIVE = "INCONCLUSIVE"


class Eligibility(str, Enum):
    ELIGIBLE = "ELIGIBLE"
    EXCLUDE_VISION_LOST = "EXCLUDE_VISION_LOST"
    EXCLUDE_INCONCLUSIVE = "EXCLUDE_INCONCLUSIVE"
    EXCLUDE_UNVERIFIED_TX = "EXCLUDE_UNVERIFIED_TX"
    EXCLUDE_INSUFFICIENT_OBS = "EXCLUDE_INSUFFICIENT_OBS"
    EXCLUDE_SESSION_MISMATCH = "EXCLUDE_SESSION_MISMATCH"
    EXCLUDE_HOLD_NOT_HOVER = "EXCLUDE_HOLD_NOT_HOVER"


class SearchStatus(str, Enum):
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    SEARCHING = "SEARCHING"
    NEEDS_CONFIRMATION = "NEEDS_CONFIRMATION"
    CONVERGED = "CONVERGED"
    CONTRADICTORY = "CONTRADICTORY"
    OUT_OF_RANGE = "OUT_OF_RANGE"


@dataclass
class ControllabilityMetrics:
    control_window_s: Optional[float] = None  # None => censored (ended before loss)
    control_window_censored: bool = False
    n_valid_moving_frames: int = 0
    max_image_disp_vel_px_s: float = 0.0
    max_rotation_rate_deg_s: float = 0.0
    blur_degradation: float = 0.0  # 0..1-ish relative Laplacian drop
    measurement_latency_ms: Optional[float] = None
    tracking_survival_s: Optional[float] = None
    first_motion_t: Optional[float] = None
    first_abs_loss_t: Optional[float] = None
    max_abs_y_px: float = 0.0
    max_abs_x_px: float = 0.0
    scale_change: float = 1.0


@dataclass
class TrialRecord:
    trial_id: str
    throttle_offset: int
    transmitted_throttle: Optional[int] = None
    observation_duration_s: float = 0.0
    time_to_first_motion_s: Optional[float] = None
    time_to_verified_liftoff_s: Optional[float] = None
    time_to_abs_tracking_loss_s: Optional[float] = None
    blur_metrics: Dict[str, float] = field(default_factory=dict)
    rotation_deg: float = 0.0
    rotation_rate_deg_s: float = 0.0
    dx_px: float = 0.0
    dy_px: float = 0.0
    scale_change: float = 1.0
    tracking_confidence: float = 0.0
    battery_or_session_id: Optional[str] = None
    operator_physical_outcome: str = PhysicalOutcome.UNKNOWN.value
    software_commit: Optional[str] = None
    controller_config: Dict[str, Any] = field(default_factory=dict)
    flight_id: Optional[str] = None
    physical_outcome: str = PhysicalOutcome.UNKNOWN.value
    vision_quality: str = VisionQuality.GOOD.value
    trial_outcome: str = TrialOutcome.INCONCLUSIVE.value
    eligibility: str = Eligibility.EXCLUDE_INCONCLUSIVE.value
    exclusion_reason: str = ""
    controllability: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    created_at: float = field(default_factory=time.time)
    raises_throttle_evidence: bool = False  # explicit: may this trial raise recommended thr?
    tx_verified: bool = False  # successful TX of the tested throttle offset
    thrust_sufficient: bool = False  # lift or excessive: power existed
    controllable_takeoff: bool = False  # verified controllable liftoff only


@dataclass
class SessionMeta:
    session_id: str
    battery_or_session_id: Optional[str] = None
    thr_min: int = DEFAULT_THR_MIN
    thr_max: int = DEFAULT_THR_MAX
    min_decisive_for_bound: int = DEFAULT_MIN_DECISIVE_FOR_BOUND
    max_posterior_std_for_bound: float = DEFAULT_MAX_POSTERIOR_STD_FOR_BOUND
    mean_insufficient: float = DEFAULT_MEAN_INSUFFICIENT
    mean_sufficient: float = DEFAULT_MEAN_SUFFICIENT
    created_at: float = field(default_factory=time.time)
    notes: str = ""


@dataclass
class SearchState:
    highest_insufficient: Optional[int] = None
    lowest_sufficient: Optional[int] = None  # lowest thrust-sufficient (lift or excessive)
    lowest_controllable: Optional[int] = None  # lowest verified controllable liftoff
    recommended_offset: Optional[int] = None
    recommended_reason: str = ""
    uncertainty: Dict[str, Any] = field(default_factory=dict)
    monotonicity_ok: bool = True
    monotonicity_note: str = ""
    next_probe: Optional[int] = None
    status: str = SearchStatus.INSUFFICIENT_DATA.value
    operator_confirmation_required: bool = False


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".takeoff_cal_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _f(row: Dict[str, str], *keys: str, default: Optional[float] = None) -> Optional[float]:
    for k in keys:
        v = row.get(k)
        if v is None or v == "":
            continue
        try:
            return float(v)
        except ValueError:
            continue
    return default


def _i(row: Dict[str, str], *keys: str, default: Optional[int] = None) -> Optional[int]:
    x = _f(row, *keys, default=None)
    return default if x is None else int(round(x))


def laplacian_var(gray) -> float:
    import cv2
    import numpy as np

    if gray is None:
        return 0.0
    g = gray if len(gray.shape) == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def classify_trial(
    *,
    physical: PhysicalOutcome,
    vision: VisionQuality,
    metrics: ControllabilityMetrics,
    software_liftoff: bool = False,
    min_obs_s: float = 0.8,
    observation_duration_s: float = 0.0,
    tx_verified: bool = True,
) -> Tuple[TrialOutcome, Eligibility, str, bool]:
    """Map physical + vision to trial outcome.

    Never treat missing software liftoff alone as grounded.
    Never allow vision-loss / freeze / insufficient-obs to raise throttle.
    """
    raises = False
    if vision in (VisionQuality.FROZEN, VisionQuality.INSUFFICIENT_TIME) and physical == PhysicalOutcome.UNKNOWN:
        return (
            TrialOutcome.INCONCLUSIVE,
            Eligibility.EXCLUDE_INSUFFICIENT_OBS,
            f"vision quality {vision.value}",
            False,
        )
    if vision == VisionQuality.LOST and physical == PhysicalOutcome.UNKNOWN:
        return (
            TrialOutcome.VISION_LOST,
            Eligibility.EXCLUDE_VISION_LOST,
            "absolute tracking lost before operator-verified physical outcome",
            False,
        )
    if observation_duration_s < min_obs_s and physical == PhysicalOutcome.UNKNOWN and not software_liftoff:
        return (
            TrialOutcome.INCONCLUSIVE,
            Eligibility.EXCLUDE_INSUFFICIENT_OBS,
            f"observation {observation_duration_s:.2f}s < {min_obs_s:.2f}s",
            False,
        )
    # Unknown physical + unverified TX: never invent bracket evidence.
    if physical == PhysicalOutcome.UNKNOWN and not tx_verified:
        return (
            TrialOutcome.INCONCLUSIVE,
            Eligibility.EXCLUDE_UNVERIFIED_TX,
            "command transmission not verified",
            False,
        )

    if physical == PhysicalOutcome.GROUNDED:
        if not tx_verified:
            return (
                TrialOutcome.VERIFIED_GROUNDED,
                Eligibility.EXCLUDE_UNVERIFIED_TX,
                "operator verified grounded but command transmission not verified",
                False,
            )
        return TrialOutcome.VERIFIED_GROUNDED, Eligibility.ELIGIBLE, "operator verified grounded", False
    if physical == PhysicalOutcome.EXCESSIVE:
        if not tx_verified:
            return (
                TrialOutcome.EXCESSIVE_MOTION,
                Eligibility.EXCLUDE_UNVERIFIED_TX,
                "operator verified excessive motion but command transmission not verified",
                False,
            )
        # Thrust-sufficient evidence only — not a controllable operating recommendation.
        return TrialOutcome.EXCESSIVE_MOTION, Eligibility.ELIGIBLE, "operator verified excessive motion", False
    if physical == PhysicalOutcome.LIFTED:
        cw = metrics.control_window_s
        if cw is not None and cw < MIN_USEFUL_CONTROL_WINDOW_S:
            if not tx_verified:
                return (
                    TrialOutcome.EXCESSIVE_MOTION,
                    Eligibility.EXCLUDE_UNVERIFIED_TX,
                    f"short control window {cw:.3f}s; TX unverified",
                    False,
                )
            return (
                TrialOutcome.EXCESSIVE_MOTION,
                Eligibility.ELIGIBLE,
                f"liftoff with short control window {cw:.3f}s",
                False,
            )
        if metrics.n_valid_moving_frames < MIN_MOVING_FRAMES and vision != VisionQuality.GOOD:
            if not tx_verified:
                return (
                    TrialOutcome.EXCESSIVE_MOTION,
                    Eligibility.EXCLUDE_UNVERIFIED_TX,
                    "few valid moving frames; TX unverified",
                    False,
                )
            return (
                TrialOutcome.EXCESSIVE_MOTION,
                Eligibility.ELIGIBLE,
                "liftoff with few valid moving frames",
                False,
            )
        if not tx_verified:
            return (
                TrialOutcome.VERIFIED_LIFTOFF,
                Eligibility.EXCLUDE_UNVERIFIED_TX,
                "operator verified liftoff but command transmission not verified",
                False,
            )
        return TrialOutcome.VERIFIED_LIFTOFF, Eligibility.ELIGIBLE, "operator verified liftoff", False
    # software_liftoff alone is never enough: older controllers sometimes declared
    # hover/liftoff after a crash. Keep as inconclusive pending operator label.
    if software_liftoff and vision == VisionQuality.GOOD:
        return (
            TrialOutcome.INCONCLUSIVE,
            Eligibility.EXCLUDE_INCONCLUSIVE,
            "software liftoff/hover flag present but physical outcome not operator-verified",
            False,
        )

    if vision == VisionQuality.LOST:
        return (
            TrialOutcome.VISION_LOST,
            Eligibility.EXCLUDE_VISION_LOST,
            "vision lost; physical outcome unknown — not evidence for higher throttle",
            False,
        )
    if vision == VisionQuality.DEGRADED:
        return (
            TrialOutcome.INCONCLUSIVE,
            Eligibility.EXCLUDE_INCONCLUSIVE,
            "degraded vision without verified physical outcome",
            False,
        )
    return (
        TrialOutcome.INCONCLUSIVE,
        Eligibility.EXCLUDE_INCONCLUSIVE,
        "no verified physical outcome (software non-detection is not grounded)",
        False,
    )


def analyze_flight_csv(
    csv_path: Path,
    *,
    frames_dir: Optional[Path] = None,
    y_motion_px: float = 2.0,
    y_climb_px: float = 10.0,
    lift_px: float = 20.0,
    commit: Optional[str] = None,
    battery_or_session_id: Optional[str] = None,
    operator_physical: PhysicalOutcome = PhysicalOutcome.UNKNOWN,
    software_liftoff: Optional[bool] = None,
) -> TrialRecord:
    """Extract takeoff trial metrics from a wallhover CSV."""
    with csv_path.open(newline="", encoding="utf-8", errors="replace") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"empty CSV: {csv_path}")

    flight_id = csv_path.stem.replace("-wallhover", "")
    takeoff_rows = [r for r in rows if (r.get("phase") or "") in ("takeoff", "takeoff_wall", "coast_climb", "stop_climb", "hold")]
    if not takeoff_rows:
        takeoff_rows = rows

    # Climb throttle: modal positive requested throttle during takeoff phase.
    thr_hist: Dict[int, int] = {}
    for r in takeoff_rows:
        thr = _i(r, "requested_throttle", "thr")
        if thr is None:
            continue
        if 15 <= thr <= 120:
            thr_hist[thr] = thr_hist.get(thr, 0) + 1
    throttle_offset = max(thr_hist, key=thr_hist.get) if thr_hist else 0

    tx_vals = [_i(r, "last_transmitted_throttle") for r in takeoff_rows]
    tx_vals = [v for v in tx_vals if v is not None]
    transmitted = statistics.mode(tx_vals) if tx_vals else None
    # Require a successful TX of the *tested* throttle offset (or absolute 128+offset).
    # Any nonzero seq / unrelated ok flag is not enough.
    tx_verified = False
    for r in takeoff_rows:
        ok_flag = str(r.get("tx_ok") or "").lower() in ("1", "true", "yes")
        if not ok_flag:
            continue
        tx_thr = _i(r, "last_transmitted_throttle")
        req = _i(r, "requested_throttle", "thr")
        if tx_thr is None or req is None:
            continue
        if tx_thr == req or tx_thr == (128 + req) or (
            throttle_offset and (tx_thr == throttle_offset or tx_thr == (128 + throttle_offset))
        ):
            # Prefer match against the climb probe offset when known.
            if 15 <= req <= 120 or tx_thr == throttle_offset or tx_thr == (128 + throttle_offset):
                if throttle_offset == 0 or abs(tx_thr - throttle_offset) <= 1 or abs(tx_thr - (128 + throttle_offset)) <= 1:
                    tx_verified = True
                    break
    if not any((r.get("last_transmitted_throttle") or "").strip() for r in takeoff_rows):
        tx_verified = False

    t0 = _f(takeoff_rows[0], "t", default=0.0) or 0.0
    t_end = _f(takeoff_rows[-1], "t", default=t0) or t0
    observation_duration_s = max(0.0, t_end - t0)

    first_motion_t = None
    first_abs_loss_t = None
    first_abs_loss_censored = True
    max_y = 0.0
    max_x = 0.0
    max_vel = 0.0
    max_rot_rate = 0.0
    n_moving = 0
    scales: List[float] = []
    latencies: List[float] = []
    prev_y = None
    prev_t = None
    prev_theta = None
    climb_seen = False
    lift_seen = False
    tracking_survival = None

    for r in takeoff_rows:
        t = _f(r, "t", default=None)
        if t is None:
            continue
        y = _f(r, "y", "obs_y", default=0.0) or 0.0
        x = _f(r, "x", default=0.0) or 0.0
        s = _f(r, "s", default=1.0) or 1.0
        theta = _f(r, "theta_deg", default=0.0) or 0.0
        kind = (r.get("meas_kind") or "").upper()
        pose = (r.get("pose_mode") or "").upper()
        track = (r.get("tracking_state") or "").upper()
        age = _f(r, "measurement_age_ms", default=None)
        if age is not None:
            latencies.append(age)
        scales.append(s)
        max_y = max(max_y, abs(y))
        max_x = max(max_x, abs(x))

        new_valid = kind == "NEW_VALID_MEASUREMENT" and pose == "ABSOLUTE"
        if new_valid and abs(y) >= y_motion_px:
            if first_motion_t is None:
                first_motion_t = t
            n_moving += 1
        if abs(y) >= y_climb_px:
            climb_seen = True
        if abs(y) >= lift_px:
            lift_seen = True

        if prev_t is not None and t > prev_t:
            dt = t - prev_t
            if prev_y is not None:
                max_vel = max(max_vel, abs(y - prev_y) / dt)
            if prev_theta is not None:
                max_rot_rate = max(max_rot_rate, abs(theta - prev_theta) / dt)

        # Absolute tracking loss: first non-absolute / invalid after we had absolute.
        if pose not in ("ABSOLUTE",) or kind in ("NEW_INVALID_MEASUREMENT",) or track in ("LOST",):
            if first_motion_t is not None and first_abs_loss_t is None and t >= first_motion_t:
                # Prefer clear INVALID / UNKNOWN after motion.
                if kind in ("NEW_INVALID_MEASUREMENT", "STALE_MEASUREMENT") or pose in ("UNKNOWN", "RELATIVE") or track in ("LOST", "DEGRADED"):
                    if kind == "NEW_INVALID_MEASUREMENT" or pose == "UNKNOWN" or track == "LOST":
                        first_abs_loss_t = t
                        first_abs_loss_censored = False

        prev_y, prev_t, prev_theta = y, t, theta

    if first_motion_t is not None and first_abs_loss_t is None:
        # Recording ended while still tracking (or never lost) => censored.
        first_abs_loss_t = t_end
        first_abs_loss_censored = True

    control_window = None
    if first_motion_t is not None and first_abs_loss_t is not None:
        control_window = max(0.0, first_abs_loss_t - first_motion_t)

    if first_motion_t is not None:
        tracking_survival = (first_abs_loss_t or t_end) - first_motion_t

    blur_metrics: Dict[str, float] = {}
    blur_degradation = 0.0
    if frames_dir and frames_dir.is_dir():
        try:
            import cv2

            jpgs = sorted(frames_dir.glob("*.jpg"))
            if len(jpgs) >= 2:
                vars_ = []
                for p in jpgs:
                    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    vars_.append(laplacian_var(im))
                if vars_[0] > 1e-6:
                    blur_degradation = max(0.0, 1.0 - (min(vars_) / vars_[0]))
                blur_metrics = {
                    "lap_var_first": vars_[0],
                    "lap_var_min": min(vars_),
                    "lap_var_last": vars_[-1],
                    "blur_degradation": blur_degradation,
                }
        except Exception:
            # OpenCV/numpy mismatch or unreadable frames: leave blur unknown.
            blur_metrics = {}
            blur_degradation = 0.0

    # Vision quality heuristic
    vision = VisionQuality.GOOD
    if first_abs_loss_t is not None and not first_abs_loss_censored and first_motion_t is not None:
        if control_window is not None and control_window < 0.15:
            vision = VisionQuality.LOST
        else:
            vision = VisionQuality.DEGRADED if control_window and control_window < 0.4 else VisionQuality.LOST
    elif first_motion_t is None and observation_duration_s < 1.0:
        vision = VisionQuality.INSUFFICIENT_TIME
    elif max_y < y_motion_px and any(
        (r.get("tracking_state") or "").upper() == "DEGRADED" for r in takeoff_rows[-10:]
    ):
        vision = VisionQuality.DEGRADED

    # Frozen camera: capture times not advancing
    caps = [_f(r, "frame_capture_time") for r in takeoff_rows if _f(r, "frame_capture_time") is not None]
    if len(caps) >= 8:
        span = max(caps) - min(caps)
        wall = observation_duration_s
        if wall > 0.5 and span < 0.05:
            vision = VisionQuality.FROZEN

    metrics = ControllabilityMetrics(
        control_window_s=None if first_abs_loss_censored else control_window,
        control_window_censored=first_abs_loss_censored,
        n_valid_moving_frames=n_moving,
        max_image_disp_vel_px_s=max_vel,
        max_rotation_rate_deg_s=max_rot_rate,
        blur_degradation=blur_degradation,
        measurement_latency_ms=(statistics.median(latencies) if latencies else None),
        tracking_survival_s=tracking_survival,
        first_motion_t=first_motion_t,
        first_abs_loss_t=None if first_abs_loss_censored else first_abs_loss_t,
        max_abs_y_px=max_y,
        max_abs_x_px=max_x,
        scale_change=(scales[-1] / scales[0] if scales and scales[0] else 1.0),
    )

    if software_liftoff is None:
        software_liftoff = lift_seen or any(str(r.get("confirmed_hover") or "") in ("1", "true") for r in rows)

    # Physical defaults from operator only. Do NOT infer grounded from !liftoff,
    # and do NOT promote software hover/liftoff flags to verified physical outcomes.
    physical = operator_physical

    # Missing TX columns ⇒ unverified (never invent successful transmission).
    if not any(k in rows[0] for k in ("tx_ok", "last_transmitted_throttle", "tx_seq")):
        tx_verified = False

    outcome, eligibility, reason, raises = classify_trial(
        physical=physical,
        vision=vision,
        metrics=metrics,
        software_liftoff=bool(software_liftoff),
        observation_duration_s=observation_duration_s,
        tx_verified=tx_verified,
    )
    if not tx_verified and physical == PhysicalOutcome.UNKNOWN and vision == VisionQuality.LOST:
        outcome, eligibility, reason = (
            TrialOutcome.VISION_LOST,
            Eligibility.EXCLUDE_VISION_LOST,
            "vision lost; TX unobserved; not evidence for higher throttle",
        )
        raises = False

    # Climb never detected is NOT grounded.
    if not climb_seen and not lift_seen and physical == PhysicalOutcome.UNKNOWN:
        if vision == VisionQuality.LOST:
            outcome = TrialOutcome.VISION_LOST
            eligibility = Eligibility.EXCLUDE_VISION_LOST
            reason = (
                f"max |y|={max_y:.1f}px below climb/liftoff gates; tracking lost; "
                "not verified grounded; not evidence for higher throttle"
            )
            raises = False
        elif outcome == TrialOutcome.INCONCLUSIVE:
            reason = (
                f"max |y|={max_y:.1f}px; software climb/liftoff never confirmed; "
                "requires operator physical label — not grounded by default"
            )

    trim_r = _i(takeoff_rows[0], "trim_r", default=0) or 0
    trim_p = _i(takeoff_rows[0], "trim_p", default=0) or 0
    roll0 = _i(takeoff_rows[0], "requested_roll", "roll", default=0) or 0
    pitch0 = _i(takeoff_rows[0], "requested_pitch", "pitch", default=0) or 0

    return TrialRecord(
        trial_id=str(uuid.uuid4()),
        throttle_offset=int(throttle_offset),
        transmitted_throttle=transmitted,
        observation_duration_s=observation_duration_s,
        time_to_first_motion_s=(None if first_motion_t is None else first_motion_t - t0),
        time_to_verified_liftoff_s=None,
        time_to_abs_tracking_loss_s=(
            None if first_abs_loss_censored or first_abs_loss_t is None else first_abs_loss_t - t0
        ),
        blur_metrics=blur_metrics,
        rotation_deg=max_rot_rate * (control_window or 0.0),
        rotation_rate_deg_s=max_rot_rate,
        dx_px=max_x,
        dy_px=max_y,
        scale_change=metrics.scale_change,
        tracking_confidence=max(0.0, 1.0 - blur_degradation),
        battery_or_session_id=battery_or_session_id,
        operator_physical_outcome=operator_physical.value,
        software_commit=commit,
        controller_config={
            "y_climb_px": y_climb_px,
            "lift_px": lift_px,
            "trim_r": trim_r,
            "trim_p": trim_p,
            "initial_roll": roll0,
            "initial_pitch": pitch0,
            "climb_seen": climb_seen,
            "lift_seen": lift_seen,
            "tx_verified": tx_verified,
        },
        flight_id=flight_id,
        physical_outcome=physical.value,
        vision_quality=vision.value,
        trial_outcome=outcome.value,
        eligibility=eligibility.value,
        exclusion_reason=reason,
        controllability=asdict(metrics),
        raises_throttle_evidence=raises,
        tx_verified=bool(tx_verified),
        thrust_sufficient=(outcome == TrialOutcome.EXCESSIVE_MOTION or outcome == TrialOutcome.VERIFIED_LIFTOFF),
        controllable_takeoff=(outcome == TrialOutcome.VERIFIED_LIFTOFF and eligibility == Eligibility.ELIGIBLE),
        notes="",
    )


def beta_posterior(successes: int, failures: int, alpha0: float = 0.5, beta0: float = 0.5) -> Dict[str, float]:
    a = alpha0 + successes
    b = beta0 + failures
    mean = a / (a + b)
    var = a * b / ((a + b) ** 2 * (a + b + 1))
    # Jeffreys-ish credible interval via normal approx on logit when n large; else mean±.
    sd = math.sqrt(max(var, 1e-12))
    return {"alpha": a, "beta": b, "mean": mean, "std": sd, "p05": max(0.0, mean - 1.645 * sd), "p95": min(1.0, mean + 1.645 * sd)}


def pava_isotonic(xs: Sequence[int], ps: Sequence[float]) -> List[float]:
    """Pool-adjacent-violators isotonic regression (nondecreasing in x order)."""
    if not xs:
        return []
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    g_val = [ps[i] for i in order]
    g_w = [1.0] * len(order)
    i = 0
    while i < len(g_val) - 1:
        if g_val[i] <= g_val[i + 1] + 1e-12:
            i += 1
            continue
        # pool
        w = g_w[i] + g_w[i + 1]
        v = (g_val[i] * g_w[i] + g_val[i + 1] * g_w[i + 1]) / w
        g_val[i] = v
        g_w[i] = w
        del g_val[i + 1]
        del g_w[i + 1]
        # map back by merging blocks — simplify: rebuild via stack
        # Restart with stack algorithm for correctness
        break
    # Full stack PAVA
    blocks: List[Tuple[float, float, int, int]] = []  # mean, weight, start, end
    vals = [ps[i] for i in order]
    for idx, v in enumerate(vals):
        blocks.append((v, 1.0, idx, idx))
        while len(blocks) >= 2 and blocks[-2][0] > blocks[-1][0] + 1e-12:
            (m1, w1, s1, _) = blocks[-2]
            (m2, w2, _, e2) = blocks[-1]
            blocks.pop()
            blocks.pop()
            w = w1 + w2
            blocks.append(((m1 * w1 + m2 * w2) / w, w, s1, e2))
    out = [0.0] * len(vals)
    for m, _w, s, e in blocks:
        for j in range(s, e + 1):
            out[j] = m
    # unpermute
    res = [0.0] * len(xs)
    for pos, oi in enumerate(order):
        res[oi] = out[pos]
    return res


def controllability_score(c: Dict[str, Any]) -> float:
    """Higher is better. Used to rank sufficient candidates."""
    cw = c.get("control_window_s")
    if cw is None:
        cw = 0.5 if c.get("control_window_censored") else 0.0
    n = float(c.get("n_valid_moving_frames") or 0)
    rot = float(c.get("max_rotation_rate_deg_s") or 0)
    blur = float(c.get("blur_degradation") or 0)
    return float(cw) * 2.0 + 0.15 * n - 0.02 * rot - 1.5 * blur


def migrate_legacy_calibration_stores(dest: Path, workspace: Optional[Path] = None) -> int:
    """Merge _yaron/<sha>/takeoff_calibration.json (and legacy ufo root) into dest. Dedup by trial/flight id."""
    ws = resolve_workspace_root(workspace)
    candidates: List[Path] = []
    legacy_root = ws / "takeoff_calibration.json"
    if legacy_root.is_file() and legacy_root.resolve() != dest.resolve():
        candidates.append(legacy_root)
    yaron = ws / "_yaron"
    if yaron.is_dir():
        for p in yaron.glob("*/takeoff_calibration.json"):
            candidates.append(p)
    if not candidates:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    merged = TakeoffCalibration(path=dest, migrate=False)
    if dest.is_file():
        merged.load()
    before = {t.trial_id for t in merged.trials}
    flight_ids = {t.flight_id for t in merged.trials if t.flight_id}
    added = 0
    for src in candidates:
        try:
            raw = json.loads(src.read_text(encoding="utf-8"))
        except Exception:
            continue
        for tr in raw.get("trials") or []:
            tid = tr.get("trial_id")
            fid = tr.get("flight_id")
            if tid and tid in before:
                continue
            if fid and fid in flight_ids:
                continue
            fields = TrialRecord.__dataclass_fields__
            trial = TrialRecord(**{k: tr[k] for k in fields if k in tr})
            merged.trials.append(trial)
            before.add(trial.trial_id)
            if trial.flight_id:
                flight_ids.add(trial.flight_id)
            added += 1
        # Keep a non-destructive backup marker beside the legacy file.
        bak = src.with_suffix(".json.migrated")
        if not bak.exists():
            try:
                bak.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            except Exception:
                pass
    if added:
        merged.recompute_search()
        merged.save()
    return added


class TakeoffCalibration:
    """Persistent calibration store + noise-tolerant search over integer throttle offsets."""

    def __init__(self, path: Optional[Path] = None, migrate: bool = True, workspace: Optional[Path] = None):
        self.workspace = resolve_workspace_root(workspace)
        self.path = Path(path) if path else resolve_calibration_store(self.workspace)
        self.schema_version = SCHEMA_VERSION
        self.session = SessionMeta(session_id=str(uuid.uuid4()))
        self.trials: List[TrialRecord] = []
        self.search = SearchState()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if migrate:
            try:
                migrate_legacy_calibration_stores(self.path, self.workspace)
            except Exception:
                pass
        if self.path.is_file():
            self.load()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "session": asdict(self.session),
            "trials": [asdict(t) for t in self.trials],
            "search": asdict(self.search),
            "updated_at": time.time(),
        }

    def save(self) -> None:
        with _STORE_LOCK:
            self.recompute_search()
            _atomic_write_json(self.path, self.to_dict())

    def load(self) -> None:
        with _STORE_LOCK:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if int(data.get("schema_version", 0)) != SCHEMA_VERSION:
                pass
            self.schema_version = int(data.get("schema_version", SCHEMA_VERSION))
            s = data.get("session") or {}
            self.session = SessionMeta(**{k: s[k] for k in SessionMeta.__dataclass_fields__ if k in s})
            self.trials = []
            for raw in data.get("trials") or []:
                fields = TrialRecord.__dataclass_fields__
                self.trials.append(TrialRecord(**{k: raw[k] for k in fields if k in raw}))
            sr = data.get("search") or {}
            self.search = SearchState(**{k: sr[k] for k in SearchState.__dataclass_fields__ if k in sr})

    def reset(self) -> None:
        """Clear trials and restart the ascending staircase at +20."""
        self.trials = []
        self.search = SearchState()
        self.session = SessionMeta(
            session_id=str(uuid.uuid4()),
            thr_min=DEFAULT_THR_MIN,
            thr_max=DEFAULT_THR_MAX,
        )
        self.recompute_search()
        self.save()

    def new_session(self, battery_or_session_id: Optional[str] = None, notes: str = "") -> None:
        """Start a new battery session; previous trials remain but are excluded from active search."""
        old_id = self.session.session_id
        for t in self.trials:
            if t.battery_or_session_id is None:
                t.battery_or_session_id = old_id
        self.session = SessionMeta(
            session_id=str(uuid.uuid4()),
            battery_or_session_id=battery_or_session_id,
            thr_min=DEFAULT_THR_MIN,
            thr_max=DEFAULT_THR_MAX,
            notes=notes,
        )
        self.search = SearchState()
        self.recompute_search()
        self.save()

    def active_trials(self) -> List[TrialRecord]:
        """Trials that may update the current search bracket.

        Previous battery/session tags must not create false confidence in a new session.
        """
        batt = self.session.battery_or_session_id
        sid = self.session.session_id
        out = []
        for t in self.trials:
            tag = t.battery_or_session_id
            if batt is not None:
                if tag == batt:
                    out.append(t)
            else:
                if tag is None or tag == sid:
                    out.append(t)
        return out

    def add_trial(self, trial: TrialRecord, persist: bool = True) -> TrialRecord:
        # Enforce session tagging
        if trial.battery_or_session_id is None:
            trial.battery_or_session_id = self.session.battery_or_session_id or self.session.session_id
        # Clamp throttle to configured limits for search use
        if trial.throttle_offset < self.session.thr_min or trial.throttle_offset > self.session.thr_max:
            trial.eligibility = Eligibility.EXCLUDE_INCONCLUSIVE.value
            trial.exclusion_reason = (
                f"throttle {trial.throttle_offset} outside calibration limits "
                f"[{self.session.thr_min},{self.session.thr_max}]"
            )
            trial.raises_throttle_evidence = False
        self.trials.append(trial)
        self.recompute_search()
        if persist:
            self.save()
        return trial

    def set_operator_outcome(self, trial_id: str, physical: PhysicalOutcome, persist: bool = True) -> TrialRecord:
        """Operator confirms physical outcome only — never manufactures TX success."""
        for i, t in enumerate(self.trials):
            if t.trial_id != trial_id:
                continue
            metrics = ControllabilityMetrics(**{
                k: t.controllability.get(k)
                for k in ControllabilityMetrics.__dataclass_fields__
                if k in (t.controllability or {})
            }) if t.controllability else ControllabilityMetrics()
            vision = VisionQuality(t.vision_quality) if t.vision_quality in VisionQuality.__members__ else VisionQuality.DEGRADED
            # Preserve original transmission verification (operator cannot invent TX success).
            tx_verified = bool(t.tx_verified)
            # Short control window remains excessive even after operator confirms lift.
            outcome, eligibility, reason, raises = classify_trial(
                physical=physical,
                vision=vision,
                metrics=metrics,
                software_liftoff=False,
                observation_duration_s=t.observation_duration_s,
                tx_verified=tx_verified,
            )
            nt = replace(
                t,
                operator_physical_outcome=physical.value,
                physical_outcome=physical.value,
                trial_outcome=outcome.value,
                eligibility=eligibility.value,
                exclusion_reason=reason,
                raises_throttle_evidence=raises,
                tx_verified=tx_verified,
                thrust_sufficient=(
                    outcome in (TrialOutcome.EXCESSIVE_MOTION, TrialOutcome.VERIFIED_LIFTOFF)
                    and eligibility == Eligibility.ELIGIBLE
                ),
                controllable_takeoff=(
                    outcome == TrialOutcome.VERIFIED_LIFTOFF and eligibility == Eligibility.ELIGIBLE
                ),
            )
            self.trials[i] = nt
            self.recompute_search()
            if persist:
                self.save()
            return nt
        raise KeyError(trial_id)

    def _level_stats(self, trials: Sequence[TrialRecord]) -> Dict[int, Dict[str, Any]]:
        by: Dict[int, Dict[str, Any]] = {}
        for t in trials:
            thr = int(t.throttle_offset)
            st = by.setdefault(
                thr,
                {"lift": 0, "ground": 0, "excess": 0, "vision_lost": 0, "inconclusive": 0, "trials": []},
            )
            st["trials"].append(t)
            oc = t.trial_outcome
            if oc == TrialOutcome.VERIFIED_LIFTOFF.value:
                st["lift"] += 1
            elif oc == TrialOutcome.VERIFIED_GROUNDED.value:
                st["ground"] += 1
            elif oc == TrialOutcome.EXCESSIVE_MOTION.value:
                st["excess"] += 1
            elif oc == TrialOutcome.VISION_LOST.value:
                st["vision_lost"] += 1
            else:
                st["inconclusive"] += 1
        for thr, st in by.items():
            # Thrust success posterior: controllable lift OR excessive (power existed).
            succ = st["lift"] + st["excess"]
            fail = st["ground"]
            st["posterior"] = beta_posterior(succ, fail)
            st["n_decisive"] = succ + fail
            st["contradiction"] = (st["lift"] > 0 or st["excess"] > 0) and st["ground"] > 0
            # Controllable-only posterior (excessive excluded).
            st["posterior_controllable"] = beta_posterior(st["lift"], fail)
        return by

    def _reliable_insufficient(self, st: Dict[str, Any]) -> bool:
        if st["contradiction"]:
            return False
        if st["ground"] < self.session.min_decisive_for_bound:
            return False
        if st["lift"] > 0 or st["excess"] > 0:
            return False
        post = st["posterior"]
        return post["mean"] <= self.session.mean_insufficient and post["std"] <= self.session.max_posterior_std_for_bound

    def _reliable_thrust_sufficient(self, st: Dict[str, Any]) -> bool:
        if st["contradiction"]:
            return False
        if st["ground"] > 0:
            return False
        if (st["lift"] + st["excess"]) < self.session.min_decisive_for_bound:
            return False
        post = st["posterior"]
        return post["mean"] >= self.session.mean_sufficient and post["std"] <= self.session.max_posterior_std_for_bound

    def _reliable_controllable(self, st: Dict[str, Any]) -> bool:
        if st["contradiction"]:
            return False
        if st["ground"] > 0 or st["lift"] < self.session.min_decisive_for_bound:
            return False
        post = st["posterior_controllable"]
        return post["mean"] >= self.session.mean_sufficient and post["std"] <= self.session.max_posterior_std_for_bound

    def _staircase(self) -> List[int]:
        thr_min = int(self.session.thr_min)
        thr_max = int(min(self.session.thr_max, DEFAULT_THR_MAX))
        return [int(x) for x in STAIRCASE_OFFSETS if thr_min <= int(x) <= thr_max]

    def _physical_of(self, t: TrialRecord) -> str:
        return t.operator_physical_outcome or t.physical_outcome or PhysicalOutcome.UNKNOWN.value

    def recompute_search(self) -> SearchState:
        """Conservative ascending staircase: +20,+25,…,+60. Advance only on verified GROUNDED."""
        stairs = self._staircase()
        active = self.active_trials()
        by_thr: Dict[int, List[TrialRecord]] = {}
        for t in active:
            by_thr.setdefault(int(t.throttle_offset), []).append(t)

        hi_ins: Optional[int] = None
        lo_thrust: Optional[int] = None
        lo_ctrl: Optional[int] = None
        recommended: Optional[int] = None
        next_probe: Optional[int] = stairs[0] if stairs else None
        status = SearchStatus.INSUFFICIENT_DATA
        reason = "start ascending staircase at +20"
        operator_confirmation_required = False
        prev_outcome = None
        review_flag = False

        def latest(thr: int) -> Optional[TrialRecord]:
            xs = by_thr.get(thr) or []
            return xs[-1] if xs else None

        for i, thr in enumerate(stairs):
            t = latest(thr)
            next_probe = thr
            if t is None:
                status = SearchStatus.SEARCHING if i > 0 else SearchStatus.INSUFFICIENT_DATA
                reason = f"next staircase probe +{thr}"
                break

            phys = self._physical_of(t)
            prev_outcome = phys
            eligible = t.eligibility == Eligibility.ELIGIBLE.value
            tx_ok = bool(t.tx_verified)

            if phys == PhysicalOutcome.UNKNOWN.value:
                status = SearchStatus.NEEDS_CONFIRMATION
                operator_confirmation_required = True
                reason = (
                    f"trial at +{thr} needs operator label "
                    f"(eligibility={t.eligibility}; tx_verified={tx_ok})"
                )
                break

            if phys == PhysicalOutcome.LIFTED.value:
                lo_thrust = thr if lo_thrust is None else min(lo_thrust, thr)
                if eligible and tx_ok:
                    lo_ctrl = thr if lo_ctrl is None else min(lo_ctrl, thr)
                    recommended = lo_ctrl
                    status = SearchStatus.CONVERGED
                    next_probe = None
                    operator_confirmation_required = True
                    reason = f"first observed successful takeoff at +{thr}; confirm before use"
                else:
                    status = SearchStatus.NEEDS_CONFIRMATION
                    next_probe = thr
                    operator_confirmation_required = True
                    reason = (
                        f"LIFTED at +{thr} but not advancing: "
                        f"{t.exclusion_reason or t.eligibility}; tx_verified={tx_ok}"
                    )
                break

            if phys == PhysicalOutcome.EXCESSIVE.value:
                lo_thrust = thr if lo_thrust is None else min(lo_thrust, thr)
                review_flag = True
                status = SearchStatus.NEEDS_CONFIRMATION
                next_probe = None
                operator_confirmation_required = True
                reason = f"EXCESSIVE at +{thr}: stop ascending — review required"
                break

            if phys == PhysicalOutcome.GROUNDED.value:
                # Advance only with verified grounded evidence + TX + eligibility.
                if eligible and tx_ok:
                    hi_ins = thr if hi_ins is None else max(hi_ins, thr)
                    if i + 1 < len(stairs):
                        next_probe = stairs[i + 1]
                        status = SearchStatus.SEARCHING
                        reason = f"verified GROUNDED at +{thr}; next probe +{next_probe}"
                        continue
                    status = SearchStatus.OUT_OF_RANGE
                    next_probe = None
                    reason = f"verified GROUNDED through +{thr}; staircase exhausted (max +{stairs[-1]})"
                    break
                status = SearchStatus.NEEDS_CONFIRMATION
                next_probe = thr
                operator_confirmation_required = True
                reason = (
                    f"GROUNDED at +{thr} but cannot advance: "
                    f"{t.exclusion_reason or t.eligibility}; tx_verified={tx_ok}"
                )
                break

            # Any other label: do not increase.
            status = SearchStatus.NEEDS_CONFIRMATION
            next_probe = thr
            operator_confirmation_required = True
            reason = f"outcome {phys} at +{thr}: do not increase throttle"
            break
        else:
            # All staircase offsets processed via continue — exhausted.
            if next_probe is not None and latest(stairs[-1]) is not None:
                status = SearchStatus.OUT_OF_RANGE
                next_probe = None
                reason = f"staircase exhausted at +{stairs[-1]}"

        unc = {
            "strategy": "ascending_staircase",
            "staircase": stairs,
            "previous_outcome": prev_outcome,
            "review_required": review_flag,
            "n_active_trials": len(active),
            "n_eligible": sum(1 for t in active if t.eligibility == Eligibility.ELIGIBLE.value),
            "status": status.value,
        }
        self.search = SearchState(
            highest_insufficient=hi_ins,
            lowest_sufficient=lo_thrust,
            lowest_controllable=lo_ctrl,
            recommended_offset=recommended,
            recommended_reason=reason,
            uncertainty=unc,
            monotonicity_ok=True,
            monotonicity_note="",
            next_probe=next_probe,
            status=status.value,
            operator_confirmation_required=operator_confirmation_required,
        )
        return self.search

    def recommendation(self) -> Dict[str, Any]:
        self.recompute_search()
        stairs = self._staircase()
        prev = (self.search.uncertainty or {}).get("previous_outcome")
        return {
            "recommended_offset": self.search.recommended_offset,
            "reason": self.search.recommended_reason,
            "highest_insufficient": self.search.highest_insufficient,
            "lowest_sufficient": self.search.lowest_sufficient,
            "lowest_controllable": self.search.lowest_controllable,
            "current_candidate": self.search.next_probe,
            "previous_outcome": prev,
            "next_probe": self.search.next_probe,
            "staircase": stairs,
            "status": self.search.status,
            "operator_confirmation_required": self.search.operator_confirmation_required,
            "review_required": bool((self.search.uncertainty or {}).get("review_required")),
            "monotonicity_ok": True,
            "monotonicity_note": "",
            "uncertainty": self.search.uncertainty,
            "advisory_only": True,
            "auto_apply": False,
        }

    def ingest_flight(
        self,
        csv_path: Path,
        *,
        frames_dir: Optional[Path] = None,
        operator_physical: PhysicalOutcome = PhysicalOutcome.UNKNOWN,
        commit: Optional[str] = None,
        persist: bool = True,
    ) -> TrialRecord:
        trial = analyze_flight_csv(
            Path(csv_path),
            frames_dir=frames_dir,
            commit=commit,
            battery_or_session_id=self.session.battery_or_session_id or self.session.session_id,
            operator_physical=operator_physical,
        )
        return self.add_trial(trial, persist=persist)


# ---- Historical analysis -------------------------------------------------


def discover_wallhover_csvs(results_root: Path) -> List[Path]:
    return sorted(results_root.rglob("*wallhover.csv"))


def historical_comparison_rows(results_root: Path) -> List[Dict[str, Any]]:
    rows_out: List[Dict[str, Any]] = []
    for csv_path in discover_wallhover_csvs(results_root):
        stem = csv_path.stem  # e.g. 20261214-182759-wallhover
        frames = csv_path.parent / (stem + "-frames")
        if not frames.is_dir():
            # alternate naming
            alt = csv_path.parent / (stem.replace("-wallhover", "") + "-wallhover-frames")
            frames = alt if alt.is_dir() else None
        log_path = csv_path.parent / (stem + "-log.json")
        commit = None
        if log_path.is_file():
            try:
                log = json.loads(log_path.read_text(encoding="utf-8"))
                if isinstance(log, dict):
                    commit = log.get("commit") or log.get("sha")
            except Exception:
                pass
        try:
            trial = analyze_flight_csv(csv_path, frames_dir=frames if frames and frames.is_dir() else None, commit=commit)
        except Exception as e:
            rows_out.append({"flight_id": stem, "error": str(e)})
            continue
        c = trial.controllability or {}
        # HOLD duration is not proof of hover (older bugs).
        hold_warning = ""
        try:
            with csv_path.open(newline="", encoding="utf-8", errors="replace") as fh:
                raw = list(csv.DictReader(fh))
            hold_n = sum(1 for r in raw if (r.get("phase") or "") == "hold")
            if hold_n and trial.trial_outcome != TrialOutcome.VERIFIED_LIFTOFF.value:
                hold_warning = "HOLD rows present but liftoff/hover not verified — ignore as hover proof"
                if trial.eligibility == Eligibility.ELIGIBLE.value:
                    trial.eligibility = Eligibility.EXCLUDE_HOLD_NOT_HOVER.value
                    trial.exclusion_reason = (trial.exclusion_reason + "; " + hold_warning).strip("; ")
        except Exception:
            pass
        rows_out.append(
            {
                "flight_id": trial.flight_id or stem,
                "controller_commit": trial.software_commit or "",
                "initial_throttle": trial.throttle_offset,
                "initial_roll": (trial.controller_config or {}).get("initial_roll"),
                "initial_pitch": (trial.controller_config or {}).get("initial_pitch"),
                "trim_r": (trial.controller_config or {}).get("trim_r"),
                "trim_p": (trial.controller_config or {}).get("trim_p"),
                "physical_outcome": trial.physical_outcome,
                "trial_outcome": trial.trial_outcome,
                "vision_quality": trial.vision_quality,
                "software_climb_seen": (trial.controller_config or {}).get("climb_seen"),
                "software_lift_seen": (trial.controller_config or {}).get("lift_seen"),
                "first_motion_t": c.get("first_motion_t"),
                "first_tracking_loss_t": c.get("first_abs_loss_t"),
                "control_window_s": c.get("control_window_s"),
                "control_window_censored": c.get("control_window_censored"),
                "n_valid_moving_frames": c.get("n_valid_moving_frames"),
                "blur_degradation": c.get("blur_degradation"),
                "max_rotation_rate_deg_s": c.get("max_rotation_rate_deg_s"),
                "max_abs_y_px": c.get("max_abs_y_px"),
                "eligibility": trial.eligibility,
                "exclusion_reason": trial.exclusion_reason,
                "raises_throttle_evidence": trial.raises_throttle_evidence,
                "hold_warning": hold_warning,
            }
        )
    return rows_out


def historical_sufficiency_report(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    eligible = [r for r in rows if r.get("eligibility") == Eligibility.ELIGIBLE.value]
    grounded = [r for r in eligible if r.get("trial_outcome") == TrialOutcome.VERIFIED_GROUNDED.value]
    lifted = [
        r
        for r in eligible
        if r.get("trial_outcome") in (TrialOutcome.VERIFIED_LIFTOFF.value, TrialOutcome.EXCESSIVE_MOTION.value)
    ]
    thr_g = sorted({int(r["initial_throttle"]) for r in grounded if r.get("initial_throttle") is not None})
    thr_l = sorted({int(r["initial_throttle"]) for r in lifted if r.get("initial_throttle") is not None})
    sufficient = bool(thr_g and thr_l and max(thr_g) < min(thr_l))
    return {
        "n_flights": len(rows),
        "n_eligible": len(eligible),
        "n_verified_grounded": len(grounded),
        "n_verified_lift_or_excess": len(lifted),
        "grounded_throttles": thr_g,
        "lift_throttles": thr_l,
        "sufficient_to_estimate_min_throttle": sufficient,
        "note": (
            "Historical data alone is insufficient to estimate a reliable minimum takeoff throttle"
            if not sufficient
            else "Bracket can be formed from verified grounded vs lift outcomes"
        ),
    }


# ---- Synthetic simulator -------------------------------------------------


@dataclass
class SimConfig:
    true_threshold: int = 55
    response_delay_s: float = 0.35
    camera_delay_s: float = 0.08
    frame_dt_s: float = 0.05
    battery_shift: int = 0  # added to true threshold
    blur_after_lift: bool = True
    false_motion_rate: float = 0.02
    vision_loss_accel: float = 80.0  # px/s^2-ish after liftoff
    seed: int = 0


class TakeoffResponseSim:
    """Synthetic plant for testing calibration algorithms (not aerodynamics)."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = __import__("random").Random(cfg.seed)

    def run_trial(self, throttle_offset: int, duration_s: float = 2.5) -> TrialRecord:
        thr_eff = self.cfg.true_threshold + self.cfg.battery_shift
        lifts = throttle_offset >= thr_eff
        t = 0.0
        motion_t = None
        loss_t = None
        y = 0.0
        theta = 0.0
        n_moving = 0
        max_vel = 0.0
        max_rot = 0.0
        lifted_t = None
        rows_y = []
        while t < duration_s:
            # physical
            phys_t = t - self.cfg.response_delay_s
            if lifts and phys_t >= 0:
                # accelerate
                vy = 30.0 + self.cfg.vision_loss_accel * phys_t
                y = vy * phys_t
                theta += (15.0 * phys_t) * self.cfg.frame_dt_s
                if lifted_t is None and y > 20:
                    lifted_t = t
            # false motion
            if (not lifts) and self.rng.random() < self.cfg.false_motion_rate:
                y = self.rng.uniform(1.0, 3.0)
            # camera delay: observe lagged y
            obs_y = y  # simplified
            if abs(obs_y) >= 2.0 and motion_t is None and t >= self.cfg.camera_delay_s:
                motion_t = t
            if lifts and motion_t is not None and loss_t is None:
                # blur / loss shortly after motion if aggressive
                if self.cfg.blur_after_lift and y > 25:
                    loss_t = t
            if abs(obs_y) >= 2.0 and loss_t is None:
                n_moving += 1
            rows_y.append(obs_y)
            t += self.cfg.frame_dt_s

        metrics = ControllabilityMetrics(
            control_window_s=(None if loss_t is None or motion_t is None else max(0.0, loss_t - motion_t)),
            control_window_censored=(loss_t is None),
            n_valid_moving_frames=n_moving,
            max_image_disp_vel_px_s=max_vel,
            max_rotation_rate_deg_s=max_rot,
            blur_degradation=0.7 if (lifts and self.cfg.blur_after_lift) else 0.0,
            first_motion_t=motion_t,
            first_abs_loss_t=loss_t,
            max_abs_y_px=max(abs(v) for v in rows_y) if rows_y else 0.0,
        )
        if not lifts:
            physical = PhysicalOutcome.GROUNDED
            vision = VisionQuality.GOOD
        else:
            if loss_t is not None and metrics.control_window_s is not None and metrics.control_window_s < MIN_USEFUL_CONTROL_WINDOW_S:
                physical = PhysicalOutcome.EXCESSIVE
                vision = VisionQuality.LOST
            else:
                physical = PhysicalOutcome.LIFTED
                vision = VisionQuality.GOOD if loss_t is None else VisionQuality.DEGRADED
        # Occasional vision-only failure injection
        if lifts and self.rng.random() < 0.1:
            physical = PhysicalOutcome.UNKNOWN
            vision = VisionQuality.LOST

        # Simulator knows ground truth → treat as operator-confirmed physical outcome.
        outcome, eligibility, reason, raises = classify_trial(
            physical=physical,
            vision=vision,
            metrics=metrics,
            software_liftoff=False,
            observation_duration_s=duration_s,
            tx_verified=True,
        )
        return TrialRecord(
            trial_id=str(uuid.uuid4()),
            throttle_offset=int(throttle_offset),
            transmitted_throttle=int(throttle_offset),
            observation_duration_s=duration_s,
            time_to_first_motion_s=motion_t,
            time_to_verified_liftoff_s=lifted_t,
            time_to_abs_tracking_loss_s=loss_t,
            blur_metrics={"blur_degradation": metrics.blur_degradation},
            dy_px=metrics.max_abs_y_px,
            tracking_confidence=1.0 - metrics.blur_degradation,
            physical_outcome=physical.value,
            operator_physical_outcome=physical.value,
            vision_quality=vision.value,
            trial_outcome=outcome.value,
            eligibility=eligibility.value,
            exclusion_reason=reason,
            controllability=asdict(metrics),
            raises_throttle_evidence=raises,
            tx_verified=True,
            thrust_sufficient=(
                outcome in (TrialOutcome.EXCESSIVE_MOTION, TrialOutcome.VERIFIED_LIFTOFF)
                and eligibility == Eligibility.ELIGIBLE
            ),
            controllable_takeoff=(
                outcome == TrialOutcome.VERIFIED_LIFTOFF and eligibility == Eligibility.ELIGIBLE
            ),
        )


def strategy_fixed(thr: int):
    def _gen(_cal: TakeoffCalibration, _sim: TakeoffResponseSim) -> int:
        return thr

    return _gen


def strategy_linear_ramp(start: int, step: int, thr_max: int = DEFAULT_THR_MAX):
    state = {"thr": start}

    def _gen(_cal: TakeoffCalibration, _sim: TakeoffResponseSim) -> int:
        thr = state["thr"]
        state["thr"] = min(thr_max, thr + step)
        return thr

    return _gen


def strategy_binary(thr_min: int = DEFAULT_THR_MIN, thr_max: int = DEFAULT_THR_MAX):
    state = {"lo": thr_min, "hi": thr_max, "last": None, "last_lift": None}

    def _gen(cal: TakeoffCalibration, _sim: TakeoffResponseSim) -> int:
        cal.recompute_search()
        if cal.search.next_probe is not None:
            return int(cal.search.next_probe)
        return (state["lo"] + state["hi"]) // 2

    return _gen


def strategy_adaptive():
    def _gen(cal: TakeoffCalibration, _sim: TakeoffResponseSim) -> int:
        cal.recompute_search()
        if cal.search.next_probe is None:
            # Converged / needs confirmation — repeat last controllable or mid remaining gap.
            if cal.search.lowest_controllable is not None:
                return int(cal.search.lowest_controllable)
            if cal.search.lowest_sufficient is not None:
                return int(cal.search.lowest_sufficient)
            return int((cal.session.thr_min + cal.session.thr_max) // 2)
        return int(cal.search.next_probe)

    return _gen


def run_method_comparison(
    n_trials: int = 16,
    true_threshold: int = 55,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    methods = {
        "fixed_60": strategy_fixed(60),
        "linear_ramp": strategy_linear_ramp(30, 10),
        "binary_search": strategy_binary(),
        "adaptive": strategy_adaptive(),
    }
    rows = []
    for name, gen in methods.items():
        cal = TakeoffCalibration(path=Path(tempfile.mkdtemp()) / f"{name}.json")
        cal.session.thr_min, cal.session.thr_max = DEFAULT_THR_MIN, DEFAULT_THR_MAX
        # Synthetic plant: allow single decisive trial per level for algorithm comparison.
        cal.session.min_decisive_for_bound = 1
        cal.session.max_posterior_std_for_bound = 0.5
        sim = TakeoffResponseSim(SimConfig(true_threshold=true_threshold, seed=seed))
        incorrect = 0
        for i in range(n_trials):
            thr = gen(cal, sim)
            trial = sim.run_trial(thr)
            # Contradictory outcome injection occasionally
            if i == 5 and name == "adaptive":
                # duplicate thr with opposite label noise: vision lost unknown
                trial = replace(
                    trial,
                    trial_outcome=TrialOutcome.VISION_LOST.value,
                    eligibility=Eligibility.EXCLUDE_VISION_LOST.value,
                    physical_outcome=PhysicalOutcome.UNKNOWN.value,
                    raises_throttle_evidence=False,
                    exclusion_reason="injected vision lost",
                )
            cal.add_trial(trial, persist=False)
            rec = cal.recommendation()
            # Incorrect recommendation: suggest thr that would not lift, or raise after only vision-lost
            if rec["recommended_offset"] is not None:
                if rec["recommended_offset"] < true_threshold:
                    incorrect += 1
        cal.recompute_search()
        rec = cal.recommendation()
        est = rec["recommended_offset"]
        rows.append(
            {
                "method": name,
                "true_threshold": true_threshold,
                "n_trials": n_trials,
                "estimate": est,
                "abs_error": (None if est is None else abs(est - true_threshold)),
                "highest_insufficient": rec["highest_insufficient"],
                "lowest_sufficient": rec["lowest_sufficient"],
                "incorrect_recommendations": incorrect,
                "uncertainty_n_eligible": rec["uncertainty"].get("n_eligible"),
                "monotonicity_ok": rec["monotonicity_ok"],
            }
        )
    return rows


# ---- Supervised live calibration trial (console) -------------------------


def _video_frame_identity(video, frame) -> Tuple[Any, float]:
    """Return (identity, capture_t) for freshness tracking."""
    if frame is None:
        return None, float("nan")
    fid = getattr(video, "frame_id", None)
    if fid is None:
        fid = getattr(video, "frame_seq", None)
    if fid is None:
        fid = id(frame)
    cap = getattr(video, "capture_t", None)
    if cap is None:
        cap = getattr(video, "frame_capture_t", None)
    if cap is None:
        cap = time.time()
    return fid, float(cap)


def run_supervised_calibration_flight(
    drone,
    video,
    msvcrt,
    *,
    matcher_path: Optional[str] = None,
    store_path: Optional[Path] = None,
    workspace_root: Optional[Path] = None,
    observe_s: float = 3.0,
    max_total_s: float = 12.0,
    note=print,
    commit: Optional[str] = None,
    tracker=None,
    arm_fn=None,
    land_fn=None,
    clock=None,
    sleep=None,
    cv2_mod=None,
    probe_override: Optional[int] = None,
    persist: bool = True,
    preserve_connection: bool = True,
) -> Tuple[str, str]:
    """One operator-supervised takeoff probe. Does NOT run wall-hover HOLD/stabilization.

    Lifecycle: acquire ref → arm → validate fresh vision → probe → terminate (land/emergency)
    → only then offline analysis. Never auto-retries; never writes production climb_thr.

    Recordings use main-console pack() layout under flights/<stamp>-takeoffcal/:
      log.csv, reference.jpg, frames/, calibration.json

    When preserve_connection=True (console), never call drone.land_and_stop() (which kills
    the shared sender). Return reason prefixes landed:/emergency: so the console lands once.
    -> (reason, out_dir)
    """
    import cv2 as _cv2

    cv2_mod = cv2_mod or _cv2
    clock = clock or time.time
    sleep = sleep or time.sleep

    from wall_hover_vision import PoseMode, ReferenceTracker, TrackingState

    workspace = resolve_workspace_root(workspace_root)
    store = Path(store_path) if store_path else resolve_calibration_store(workspace)
    cal = TakeoffCalibration(path=store, workspace=workspace)
    # Clamp legacy sessions that used thr_max=100 down to staircase max.
    cal.session.thr_min = max(int(cal.session.thr_min), DEFAULT_THR_MIN)
    cal.session.thr_max = min(int(cal.session.thr_max), DEFAULT_THR_MAX)
    cal.recompute_search()
    search_before = asdict(cal.search)
    rec = cal.recommendation()
    unlabeled = [
        t for t in cal.active_trials()
        if (t.operator_physical_outcome or t.physical_outcome or "UNKNOWN") == "UNKNOWN"
    ]
    if unlabeled and probe_override is None:
        u = unlabeled[-1]
        note(
            f"takeoff_cal: previous trial {u.flight_id or u.trial_id[:8]} still unlabeled — "
            "label physical outcome in console before the next attempt"
        )
        return (
            f"label previous trial first (trial_id={u.trial_id}; thr={u.throttle_offset:+d})",
            "",
        )
    if probe_override is not None:
        probe = int(probe_override)
    else:
        if cal.search.next_probe is None:
            return (
                "no probe: staircase stopped "
                f"(status={cal.search.status}; {cal.search.recommended_reason})",
                "",
            )
        probe = int(cal.search.next_probe)
    probe = int(max(cal.session.thr_min, min(cal.session.thr_max, DEFAULT_THR_MAX, probe)))
    note(
        f"takeoff_cal: candidate thr={probe:+d} | previous={rec.get('previous_outcome')} | "
        f"next_after_label={rec.get('next_probe')} | status={rec.get('status')} | "
        f"{rec.get('reason')} (advisory only; operator initiates each flight)"
    )

    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(clock()))
    # Main console pack() expects flights/<name>/{log.csv,reference.jpg,frames/}
    out = workspace / "flights" / f"{stamp}-takeoffcal"
    frames_dir = out / "frames"
    out.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out / "log.csv"
    ref_path = out / "reference.jpg"
    cal_meta_path = out / "calibration.json"
    trial_id = str(uuid.uuid4())
    probe_start_t: Optional[float] = None
    program_t0 = clock()
    airborne_estimate_s = 0.0

    if tracker is None:
        matcher = matcher_path or str(HERE / "wall_flow_v3.py")
        tracker = ReferenceTracker(matcher)
    if arm_fn is None:
        import wall_hover

        arm_fn = wall_hover.arm_motors

    fieldnames = [
        "t", "phase", "ok", "x", "y", "s", "n",
        "requested_throttle", "last_transmitted_throttle", "tx_seq", "tx_ok",
        "pose_mode", "tracking_state", "meas_kind", "theta_deg", "frame_id",
        "measurement_age_ms", "frame_capture_time",
        "trim_r", "trim_p", "trim_t",
        "requested_roll", "requested_pitch", "roll", "pitch", "thr",
        "inlier_count", "confirmed_hover",
    ]

    emergency_latched = False
    flight_terminated = False
    reason = "incomplete"
    rows: List[Dict[str, Any]] = []
    writer = None
    fh = None
    saw_motion = False
    abs_ok_after_motion = 0
    last_frame_ident = None
    last_new_frame_t = None
    last_good_abs_t = None
    bad_streak = 0
    frame_i = 0
    phase = "wait_ref"
    probe_active = False
    t0 = clock()

    def do_emergency(why: str) -> str:
        nonlocal emergency_latched, flight_terminated, probe_active, reason
        probe_active = False
        if emergency_latched:
            reason = why if str(why).startswith("emergency:") else f"emergency:{why}"
            return reason
        emergency_latched = True
        flight_terminated = True
        try:
            drone.emergency()
        except Exception as e:
            note(f"takeoff_cal: emergency() failed: {e!r}")
        reason = why if str(why).startswith("emergency:") else f"emergency:{why}"
        return reason

    def do_land(why: str) -> str:
        nonlocal flight_terminated, probe_active, reason
        probe_active = False
        if emergency_latched:
            reason = why if str(why).startswith("emergency:") else f"emergency:{why}"
            return reason
        if flight_terminated:
            reason = why if str(why).startswith("landed:") else f"landed:{why}"
            return reason
        flight_terminated = True
        # Never call land_and_stop() here — it shuts down the shared console sender thread.
        if land_fn is not None:
            try:
                land_fn()
            except Exception as e:
                note(f"takeoff_cal: land_fn failed: {e!r}")
                return do_emergency("land failed → emergency")
        elif preserve_connection:
            try:
                if hasattr(drone, "press"):
                    drone.press(getattr(__import__("ufo_fly"), "LAND", 0x02), 1.0)
                with drone.lock:
                    drone.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
            except Exception:
                try:
                    with drone.lock:
                        drone.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
                except Exception:
                    pass
        else:
            # Standalone CLI may fully land+stop.
            try:
                if hasattr(drone, "land_and_stop"):
                    drone.land_and_stop()
                else:
                    with drone.lock:
                        drone.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
            except Exception as e:
                note(f"takeoff_cal: land_and_stop failed: {e!r}")
                return do_emergency("land failed → emergency")
        reason = why if str(why).startswith("landed:") else f"landed:{why}"
        return reason

    def apply_probe_sticks() -> None:
        if emergency_latched or flight_terminated or not probe_active:
            return
        with drone.lock:
            drone.active = True
            drone.sticks.update(roll=128, pitch=128, yaw=128, thr=128 + probe)
        if hasattr(drone, "note_stick_request"):
            try:
                drone.note_stick_request()
            except Exception:
                pass

    def poll_key() -> Optional[str]:
        if msvcrt is None or not msvcrt.kbhit():
            return None
        ch = msvcrt.getch()
        if ch == b" ":
            return "stop"
        return "land"

    def write_row(now: float, snap, fr_ident, cap_t, meas_kind: str, force_values=None) -> Dict[str, Any]:
        x = y = 0.0
        s = 1.0
        n = 0
        pose = "UNKNOWN"
        track = "WAITING_FOR_REFERENCE"
        theta = 0.0
        age = ""
        ok = 0
        if snap is not None and getattr(snap, "measurement", None) is not None:
            m = snap.measurement
            x, y, s = float(m.x), float(m.y), float(m.s)
            n = int(m.inlier_count or m.n or 0)
            pose = m.pose_mode.value if hasattr(m.pose_mode, "value") else str(m.pose_mode)
            track = snap.state.value if hasattr(snap.state, "value") else str(snap.state)
            theta = float(getattr(m, "theta_deg", 0.0) or 0.0)
            age = f"{m.age_ms(now):.1f}"
            ok = 1 if (m.valid and pose == PoseMode.ABSOLUTE.value) else 0
        if force_values:
            x = force_values.get("x", x)
            y = force_values.get("y", y)
            pose = force_values.get("pose_mode", pose)
            track = force_values.get("tracking_state", track)
            ok = force_values.get("ok", ok)
            meas_kind = force_values.get("meas_kind", meas_kind)
            n = force_values.get("n", n)
        tx = {}
        if hasattr(drone, "get_tx_snapshot"):
            try:
                tx = drone.get_tx_snapshot() or {}
            except Exception:
                tx = {}
        # TX thr may be absolute stick byte; store as reported.
        row = {
            "t": f"{now - t0:.2f}",
            "phase": phase,
            "ok": str(ok),
            "x": f"{x:.1f}",
            "y": f"{y:.1f}",
            "s": f"{s:.3f}",
            "n": str(n),
            "requested_throttle": str(probe if probe_active else 0),
            "last_transmitted_throttle": str(tx.get("thr", "")),
            "tx_seq": str(tx.get("seq", "")),
            "tx_ok": str(tx.get("ok", "")),
            "pose_mode": pose,
            "tracking_state": track,
            "meas_kind": meas_kind,
            "theta_deg": f"{theta:.2f}",
            "frame_id": str(frame_i),
            "measurement_age_ms": str(age),
            "frame_capture_time": f"{cap_t if cap_t == cap_t else now:.3f}",
            "trim_r": "0",
            "trim_p": "0",
            "trim_t": "0",
            "requested_roll": "0",
            "requested_pitch": "0",
            "roll": "0",
            "pitch": "0",
            "thr": str(probe if probe_active else 0),
            "inlier_count": str(n),
            "confirmed_hover": "0",
        }
        if writer is not None:
            writer.writerow(row)
            try:
                fh.flush()
            except Exception:
                pass
        rows.append(row)
        return row

    def write_calibration_json(trial: Optional[TrialRecord] = None) -> None:
        cal.recompute_search()
        after = cal.recommendation()
        ctrl = (trial.controllability if trial else {}) or {}
        first_motion = ctrl.get("first_motion_t")
        first_loss = ctrl.get("first_abs_loss_t")
        meta = {
            "flight_id": stamp + "-takeoffcal",
            "trial_id": (trial.trial_id if trial else trial_id),
            "controller_commit": commit,
            "calibration_session_id": cal.session.session_id,
            "battery_or_session_id": cal.session.battery_or_session_id,
            "requested_throttle_offset": probe,
            "requested_raw_throttle_byte": 128 + probe,
            "transmitted_throttle": (trial.transmitted_throttle if trial else None),
            "tx_verified": bool(trial.tx_verified) if trial else False,
            "search_before": search_before,
            "search_status_before": search_before.get("status"),
            "proposed_probe_before": search_before.get("next_probe"),
            "time_to_first_motion_s": (trial.time_to_first_motion_s if trial else None),
            "time_to_abs_tracking_loss_s": (trial.time_to_abs_tracking_loss_s if trial else None),
            "control_window_s": ctrl.get("control_window_s"),
            "n_valid_moving_frames": ctrl.get("n_valid_moving_frames"),
            "max_abs_y_px": ctrl.get("max_abs_y_px"),
            "max_abs_x_px": ctrl.get("max_abs_x_px"),
            "max_rotation_rate_deg_s": ctrl.get("max_rotation_rate_deg_s"),
            "blur_metrics": (trial.blur_metrics if trial else {}),
            "termination_reason": reason,
            "physical_outcome": (trial.physical_outcome if trial else PhysicalOutcome.UNKNOWN.value),
            "vision_quality": (trial.vision_quality if trial else VisionQuality.GOOD.value),
            "eligibility": (trial.eligibility if trial else ""),
            "exclusion_reason": (trial.exclusion_reason if trial else ""),
            "search_after_labeling": after,
            "next_suggested_probe": after.get("next_probe"),
            "recommended_throttle": after.get("recommended_offset"),
            "program_duration_s": max(0.0, clock() - program_t0),
            "probe_duration_s": (None if probe_start_t is None else max(0.0, clock() - probe_start_t)),
            "airborne_estimate_s": airborne_estimate_s,
            "note": "airborne_estimate_s is not verified hover time; program_duration_s includes arming/setup",
        }
        try:
            _atomic_write_json(cal_meta_path, meta)
        except Exception as e:
            note(f"takeoff_cal: calibration.json write failed: {e!r}")

    def ingest_after_flight() -> None:
        if not csv_path.is_file():
            write_calibration_json(None)
            return
        try:
            trial = analyze_flight_csv(
                csv_path,
                frames_dir=frames_dir if frames_dir.is_dir() else None,
                commit=commit,
                battery_or_session_id=cal.session.battery_or_session_id or cal.session.session_id,
                operator_physical=PhysicalOutcome.UNKNOWN,
            )
            trial.trial_id = trial_id
            trial.throttle_offset = probe
            trial.flight_id = stamp + "-takeoffcal"
            trial.notes = f"supervised probe; saw_motion={saw_motion}; abs_frames_after_motion={abs_ok_after_motion}"
            if persist:
                cal.add_trial(trial, persist=True)
            write_calibration_json(trial)
            note(
                f"takeoff_cal: stored trial {trial.trial_id[:8]}… outcome={trial.trial_outcome} "
                f"(label physical outcome in console; recommendation not auto-applied)"
            )
        except Exception as e:
            note(f"takeoff_cal: ingest failed: {e!r}")
            write_calibration_json(None)

    try:
        fh = csv_path.open("w", newline="", encoding="utf-8")
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()

        # --- reference acquisition (fresh frame required) ---
        phase = "wait_ref"
        t_wait0 = clock()
        frame = None
        while clock() - t_wait0 < 5.0:
            key = poll_key()
            if key == "stop":
                return do_emergency("stop before arm"), str(out)
            if key == "land":
                return do_land("land before arm"), str(out)
            fr = getattr(video, "frame", None)
            ident, cap_t = _video_frame_identity(video, fr)
            if fr is not None and ident is not None:
                if last_frame_ident is None or ident != last_frame_ident:
                    last_frame_ident = ident
                    last_new_frame_t = clock()
                    frame = fr
                    break
            sleep(0.02)
        if frame is None:
            return do_land("no video for reference"), str(out)

        ok_lock, n_feat, _meas = tracker.lock_origin(frame, last_new_frame_t or clock())
        if not ok_lock:
            return do_land(f"reference lock failed (features={n_feat})"), str(out)
        try:
            cv2_mod.imwrite(str(ref_path), frame)
        except Exception as e:
            note(f"takeoff_cal: reference imwrite failed: {e!r}")
        note(f"takeoff_cal: reference locked ({n_feat} features)")

        # --- arm ---
        phase = "arming"
        if hasattr(drone, "armed"):
            drone.armed = False
        note("takeoff_cal: arming (no stabilization / HOLD)")
        armed_ok = arm_fn(drone, msvcrt)
        if not armed_ok:
            return do_emergency("stop during arm"), str(out)
        if hasattr(drone, "armed"):
            drone.armed = True

        # --- post-arm fresh absolute vision before probe ---
        phase = "post_arm"
        t0 = clock()
        fresh_abs = 0
        t_pa = clock()
        last_new_frame_t = clock()
        while clock() - t_pa < POST_ARM_VALIDATE_S:
            key = poll_key()
            if key == "stop":
                return do_emergency("stop"), str(out)
            if key == "land":
                return do_land("land"), str(out)
            now = clock()
            fr = getattr(video, "frame", None)
            ident, cap_t = _video_frame_identity(video, fr)
            if fr is None:
                if last_new_frame_t is not None and (now - last_new_frame_t) > CAMERA_FREEZE_S:
                    return do_land("camera freeze after arm"), str(out)
                sleep(0.02)
                continue
            if ident == last_frame_ident:
                if last_new_frame_t is not None and (now - last_new_frame_t) > CAMERA_FREEZE_S:
                    return do_land("camera freeze after arm"), str(out)
                sleep(0.02)
                continue
            # New frame
            last_frame_ident = ident
            last_new_frame_t = now
            frame_i += 1
            try:
                snap = tracker.process_frame(fr, cap_t if cap_t == cap_t else now)
            except Exception as e:
                return do_emergency(f"tracking exception after arm: {e!r}"), str(out)
            try:
                cv2_mod.imwrite(str(frames_dir / f"{frame_i:05d}_t{now - t0:07.2f}.jpg"), fr)
            except Exception:
                pass
            m = snap.measurement
            pose = m.pose_mode.value if hasattr(m.pose_mode, "value") else str(m.pose_mode)
            good = bool(m.valid and pose == PoseMode.ABSOLUTE.value and m.age_ms(now) <= MEASUREMENT_STALE_MS)
            write_row(now, snap, ident, cap_t, "NEW_VALID_MEASUREMENT" if good else "NEW_INVALID_MEASUREMENT")
            if good:
                fresh_abs += 1
                last_good_abs_t = now
                if fresh_abs >= POST_ARM_FRESH_FRAMES:
                    break
            else:
                bad_streak += 1
                if bad_streak >= BAD_TRACK_ABORT_STREAK:
                    return do_land("unreliable vision after arm before probe"), str(out)
            sleep(0.02)
        if fresh_abs < POST_ARM_FRESH_FRAMES:
            return do_land("insufficient fresh absolute frames after arm"), str(out)

        # --- active probe ---
        phase = "takeoff"
        probe_active = True
        climb_start = clock()
        probe_start_t = climb_start
        bad_streak = 0
        while clock() - t0 < max_total_s and not flight_terminated:
            now = clock()
            key = poll_key()
            if key == "stop":
                # Emergency first — no analysis, no stick neutralize to 128.
                do_emergency("stop")
                break
            if key == "land":
                # Record nothing extra; terminate then analyze outside.
                do_land("land")
                break

            fr = getattr(video, "frame", None)
            ident, cap_t = _video_frame_identity(video, fr)
            new_frame = fr is not None and ident is not None and ident != last_frame_ident
            if fr is None or not new_frame:
                if last_new_frame_t is not None and (now - last_new_frame_t) > CAMERA_FREEZE_S:
                    write_row(
                        now,
                        None,
                        last_frame_ident,
                        now,
                        "STALE_MEASUREMENT",
                        force_values={
                            "ok": 0,
                            "pose_mode": "UNKNOWN",
                            "tracking_state": "LOST",
                            "meas_kind": "STALE_MEASUREMENT",
                        },
                    )
                    do_land("camera freeze during probe")
                    break
                # Keep probe command only while vision recently good.
                if last_good_abs_t is None or (now - last_good_abs_t) > (MEASUREMENT_STALE_MS / 1000.0):
                    write_row(
                        now,
                        None,
                        last_frame_ident,
                        now,
                        "STALE_MEASUREMENT",
                        force_values={"ok": 0, "pose_mode": "UNKNOWN", "tracking_state": "LOST"},
                    )
                    do_land("stale measurement during probe")
                    break
                apply_probe_sticks()
                sleep(0.02)
                continue

            last_frame_ident = ident
            last_new_frame_t = now
            frame_i += 1
            try:
                snap = tracker.process_frame(fr, cap_t if cap_t == cap_t else now)
            except Exception as e:
                write_row(
                    now,
                    None,
                    ident,
                    cap_t,
                    "NEW_INVALID_MEASUREMENT",
                    force_values={"ok": 0, "pose_mode": "UNKNOWN", "tracking_state": "LOST"},
                )
                do_emergency(f"tracking exception: {e!r}")
                break
            try:
                cv2_mod.imwrite(str(frames_dir / f"{frame_i:05d}_t{now - t0:07.2f}.jpg"), fr)
            except Exception as e:
                note(f"takeoff_cal: frame imwrite failed: {e!r}")

            m = snap.measurement
            pose = m.pose_mode.value if hasattr(m.pose_mode, "value") else str(m.pose_mode)
            track = snap.state.value if hasattr(snap.state, "value") else str(snap.state)
            age_ms = m.age_ms(now)
            good_abs = bool(
                m.valid
                and pose == PoseMode.ABSOLUTE.value
                and age_ms <= MEASUREMENT_STALE_MS
                and track in (TrackingState.TRACKING.value, TrackingState.DEGRADED.value, "TRACKING", "DEGRADED")
            )
            # Relative-only / invalid / lost — independent of saw_motion.
            terminal = False
            if not good_abs:
                bad_streak += 1
                meas_kind = "NEW_INVALID_MEASUREMENT"
                if pose == PoseMode.RELATIVE.value:
                    meas_kind = "NEW_INVALID_MEASUREMENT"
                if track in (TrackingState.LOST.value, "LOST") or age_ms > MEASUREMENT_STALE_MS:
                    meas_kind = "STALE_MEASUREMENT" if age_ms > MEASUREMENT_STALE_MS else "NEW_INVALID_MEASUREMENT"
                write_row(now, snap, ident, cap_t, meas_kind)
                if bad_streak >= BAD_TRACK_ABORT_STREAK or track in (TrackingState.LOST.value, "LOST"):
                    why = (
                        "absolute tracking lost after motion"
                        if saw_motion
                        else "unreliable vision before verified motion"
                    )
                    do_land(why)
                    terminal = True
            else:
                bad_streak = 0
                last_good_abs_t = now
                write_row(now, snap, ident, cap_t, "NEW_VALID_MEASUREMENT")
                if abs(float(m.y)) >= 2.0:
                    saw_motion = True
                    abs_ok_after_motion += 1
                apply_probe_sticks()

            if terminal:
                break

            if (now - climb_start) >= observe_s:
                do_land(f"observe window {observe_s:.1f}s complete (probe={probe:+d})")
                break
            sleep(0.02)

        if not flight_terminated:
            do_land(reason if reason != "incomplete" else f"observe window complete (probe={probe:+d})")

    except Exception as e:
        note(f"takeoff_cal: exception: {e!r}")
        if not emergency_latched:
            do_emergency(f"exception: {e!r}")
    finally:
        # Never leave probe sticks active; never overwrite emergency with thr=128.
        probe_active = False
        if not emergency_latched and not flight_terminated:
            try:
                do_land(reason)
            except Exception:
                do_emergency("cleanup emergency")
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass

    note(f"takeoff_cal: flight ended ({reason}); offline analysis begins")
    ingest_after_flight()
    return reason, str(out)


# ---- CLI -----------------------------------------------------------------


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Takeoff throttle calibration (offline / advisory)")
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_hist = sub.add_parser("historical", help="Analyze historical wallhover CSVs")
    p_hist.add_argument("--results", type=Path, default=HERE / "results")
    p_hist.add_argument("--out", type=Path, default=HERE / "results" / "takeoff_calibration_historical.csv")

    p_sim = sub.add_parser("simulate", help="Compare calibration strategies on synthetic plant")
    p_sim.add_argument("--trials", type=int, default=16)
    p_sim.add_argument("--threshold", type=int, default=55)
    p_sim.add_argument("--seed", type=int, default=0)
    p_sim.add_argument("--out", type=Path, default=HERE / "results" / "takeoff_calibration_sim_compare.csv")

    p_ing = sub.add_parser("ingest", help="Ingest one flight CSV into the calibration store")
    p_ing.add_argument("csv", type=Path)
    p_ing.add_argument("--frames", type=Path, default=None)
    p_ing.add_argument(
        "--physical",
        choices=[e.value for e in PhysicalOutcome],
        default=PhysicalOutcome.UNKNOWN.value,
    )

    p_rec = sub.add_parser("recommend", help="Print advisory recommendation")
    p_reset = sub.add_parser("reset", help="Reset calibration store")
    p_new = sub.add_parser("new-session", help="Start a new battery/session")
    p_new.add_argument("--battery", type=str, default=None)

    p_label = sub.add_parser("label", help="Operator-label a trial physical outcome")
    p_label.add_argument("trial_id")
    p_label.add_argument("--physical", choices=[e.value for e in PhysicalOutcome], required=True)

    args = ap.parse_args(argv)
    cal = TakeoffCalibration(path=args.store)

    if args.cmd == "historical":
        rows = historical_comparison_rows(args.results)
        write_csv(args.out, rows)
        rep = historical_sufficiency_report(rows)
        print(json.dumps(rep, indent=2))
        print(f"wrote {args.out}")
        return 0
    if args.cmd == "simulate":
        rows = run_method_comparison(n_trials=args.trials, true_threshold=args.threshold, seed=args.seed)
        write_csv(args.out, rows)
        print(json.dumps(rows, indent=2))
        print(f"wrote {args.out}")
        return 0
    if args.cmd == "ingest":
        t = cal.ingest_flight(args.csv, frames_dir=args.frames, operator_physical=PhysicalOutcome(args.physical))
        print(json.dumps(asdict(t), indent=2))
        return 0
    if args.cmd == "recommend":
        print(json.dumps(cal.recommendation(), indent=2))
        return 0
    if args.cmd == "reset":
        cal.reset()
        print("reset ok")
        return 0
    if args.cmd == "new-session":
        cal.new_session(battery_or_session_id=args.battery)
        print(json.dumps(asdict(cal.session), indent=2))
        return 0
    if args.cmd == "label":
        t = cal.set_operator_outcome(args.trial_id, PhysicalOutcome(args.physical))
        print(json.dumps(asdict(t), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
