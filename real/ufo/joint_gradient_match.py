"""Joint gradient correlation matching (dx, dy, scale, small in-plane rotation).

Aggregates full per-patch correlation heatmaps into a shared score volume
instead of requiring independently unique 2D patch matches.

Rotation is a nuisance parameter for alignment: it is searched and logged but
does not drive yaw/roll commands.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from gradient_match import (
    GRAD_EPS,
    GRAD_NMS_FRAC,
    GRAD_PATCH,
    GRAD_STRIDE,
    GradPatch,
    preprocess_gradients,
    _to_gray,
)


def _cfg(name: str, default: float) -> float:
    try:
        import drone_config as dc

        if hasattr(dc, name):
            return float(getattr(dc, name))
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
    return int(_cfg(name, float(default)))


def _cfg_bool(name: str, default: bool) -> bool:
    try:
        import drone_config as dc

        if hasattr(dc, name):
            v = getattr(dc, name)
            if isinstance(v, bool):
                return v
            return bool(int(v))
    except Exception:
        pass
    env = os.environ.get(f"WIFI8K_{name}", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    return bool(default)


def _cfg_float_list(name: str, default: Sequence[float]) -> Tuple[float, ...]:
    raw = None
    try:
        import drone_config as dc

        if hasattr(dc, name):
            raw = getattr(dc, name)
    except Exception:
        raw = None
    if raw is None:
        env = os.environ.get(f"WIFI8K_{name}", "").strip()
        if env:
            raw = env
    if raw is None:
        return tuple(float(x) for x in default)
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1]
        parts = [p.strip() for p in s.replace(";", ",").split(",") if p.strip()]
        return tuple(float(p) for p in parts)
    if isinstance(raw, (list, tuple)):
        return tuple(float(x) for x in raw)
    return tuple(float(x) for x in default)


# --- Tunables ---
JOINT_PATCH = _cfg_int("JOINT_PATCH", GRAD_PATCH)
JOINT_STRIDE = _cfg_int("JOINT_STRIDE", GRAD_STRIDE)
JOINT_MAX_PATCHES = _cfg_int("JOINT_MAX_PATCHES", 12)
JOINT_SEARCH_RADIUS = _cfg_int("JOINT_SEARCH_RADIUS", 24)
JOINT_DX_STEP = _cfg("JOINT_DX_STEP", 1.0)
JOINT_DY_STEP = _cfg("JOINT_DY_STEP", 1.0)
JOINT_SCALE_CANDIDATES = _cfg_float_list(
    "JOINT_SCALE_CANDIDATES", (0.94, 0.97, 1.00, 1.03, 1.06)
)
JOINT_ROTATION_CANDIDATES_DEG = _cfg_float_list(
    "JOINT_ROTATION_CANDIDATES_DEG", (-3.0, -1.5, 0.0, 1.5, 3.0)
)
JOINT_MIN_ENERGY = _cfg("JOINT_MIN_ENERGY", 0.18)  # allow 1D edges
JOINT_BUDGET_MS = _cfg("JOINT_BUDGET_MS", 40.0)
JOINT_MIN_SCORE = _cfg("JOINT_MIN_SCORE", 0.10)
JOINT_MIN_PEAK_MARGIN = _cfg("JOINT_MIN_PEAK_MARGIN", 0.03)  # diagnostic only
JOINT_MIN_CONTRIBUTING = _cfg_int("JOINT_MIN_CONTRIBUTING", 3)
JOINT_WEIGHT_CAP = _cfg("JOINT_WEIGHT_CAP", 2.5)
JOINT_SECOND_PEAK_EXCLUSION = _cfg_int("JOINT_SECOND_PEAK_EXCLUSION", 4)
JOINT_SCALE_MARGIN = _cfg("JOINT_SCALE_MARGIN", 0.02)
JOINT_AXIS_MARGIN = _cfg("JOINT_AXIS_MARGIN", 0.025)
JOINT_ROT_MARGIN = _cfg("JOINT_ROT_MARGIN", 0.02)
JOINT_SCALE_BASELINE_FRAC = _cfg("JOINT_SCALE_BASELINE_FRAC", 0.28)
JOINT_OVERLAP_MIN = _cfg("JOINT_OVERLAP_MIN", 0.45)
# Below JOINT_OVERLAP_MIN but >= this: still emit a control hit (soft overlap) and rekey.
JOINT_OVERLAP_CONTROL_MIN = _cfg("JOINT_OVERLAP_CONTROL_MIN", 0.10)
JOINT_STORE_VIZ = _cfg_bool("JOINT_STORE_VIZ", False)  # optional; b64 encode is costly
# Independent acceptance margins (replace global 3D margin gate).
MIN_MARGIN_X = _cfg("MIN_MARGIN_X", 0.02)
MIN_MARGIN_Y = _cfg("MIN_MARGIN_Y", 0.02)
MIN_MARGIN_SCALE = _cfg("MIN_MARGIN_SCALE", 0.005)
TRANSLATION_EXCLUSION_PX = _cfg("TRANSLATION_EXCLUSION_PX", 5.0)
SCALE_EXCLUSION = _cfg("SCALE_EXCLUSION", 0.04)
ROTATION_EXCLUSION_DEG = _cfg("ROTATION_EXCLUSION_DEG", 1.0)


def _rotation_candidates_deg() -> Tuple[float, ...]:
    """Configured rotation grid in degrees; always includes 0.0."""
    vals = list(JOINT_ROTATION_CANDIDATES_DEG)
    if not any(abs(float(v)) < 1e-9 for v in vals):
        vals.append(0.0)
    # Stable unique sort.
    uniq = sorted({round(float(v), 4) for v in vals})
    return tuple(uniq)


@dataclass
class JointPatch:
    x0: int
    y0: int
    size: int
    cx: float
    cy: float
    energy: float
    eigen_ratio: float
    orient_deg: float  # dominant gradient angle in degrees [0,180)
    score: float
    weight: float = 1.0


@dataclass
class JointResult:
    ok: bool
    method: str = "joint_gradient_failed"
    x: float = 0.0
    y: float = 0.0
    s: float = 1.0
    n: int = 0
    coverage: float = 0.0
    reproj: float = 99.0
    conf_track: float = 0.0
    conf_x: float = 0.0
    conf_y: float = 0.0
    conf_s: float = 0.0
    scale_available: bool = False
    translation_valid: bool = False
    scale_valid: bool = False
    rotation_valid: bool = False
    dx_valid: bool = False
    dy_valid: bool = False
    soft_overlap: bool = False  # control-usable overlap below JOINT_OVERLAP_MIN
    processing_ms: float = 0.0
    rejection_reason: str = ""
    scale_rejection_reason: str = ""
    diag: Dict[str, Any] = field(default_factory=dict)
    viz_heatmap: Optional[np.ndarray] = None  # aggregated dx/dy at winning scale


_LAST_JOINT_DIAG: Dict[str, Any] = {}


def last_joint_diag() -> Dict[str, Any]:
    return dict(_LAST_JOINT_DIAG)


def empty_joint_diag() -> Dict[str, Any]:
    return {
        "joint_candidate_patches": 0,
        "joint_selected_patches": 0,
        "joint_contributing_patches": 0,
        "joint_best_score": "",
        "joint_second_best_score": "",
        "joint_peak_margin": "",
        "joint_peak_to_sidelobe_ratio": "",
        "joint_dx": "",
        "joint_dy": "",
        "joint_scale": "",
        "joint_rotation_deg": "",
        "joint_dx_valid": 0,
        "joint_dy_valid": 0,
        "joint_scale_valid": 0,
        "joint_rotation_valid": 0,
        "joint_dx_confidence": "",
        "joint_dy_confidence": "",
        "joint_scale_confidence": "",
        "joint_rotation_confidence": "",
        "joint_overlap": "",
        "joint_boundary_peak": 0,
        "joint_rotation_boundary": 0,
        "joint_translation_boundary": 0,
        "joint_preprocess_ms": "",
        "joint_heatmap_ms": "",
        "joint_template_ms": "",
        "joint_search_ms": "",
        "joint_aggregate_ms": "",
        "joint_confidence_ms": "",
        "joint_rotation_search_ms": "",
        "joint_total_ms": "",
        "joint_rejection_reason": "",
        "joint_scale_rejection_reason": "",
        "joint_dx_rejection_reason": "",
        "joint_dy_rejection_reason": "",
        "joint_margin_x": "",
        "joint_margin_y": "",
        "joint_margin_scale": "",
        "joint_margin_rotation": "",
        "joint_competitor_x": "",
        "joint_competitor_y": "",
        "joint_competitor_scale": "",
        "joint_competitor_rotation": "",
        "joint_raw_dx": "",
        "joint_raw_dy": "",
        "joint_raw_scale": "",
        "joint_raw_rotation_deg": "",
        "joint_raw_dx_confidence": "",
        "joint_raw_dy_confidence": "",
        "joint_raw_scale_confidence": "",
        "joint_raw_rotation_confidence": "",
        "joint_patch_viz": "",
        "joint_heatmap_b64": "",
        "joint_scale_profile": "",
        "joint_rotation_profile": "",
        "joint_zero_rotation_score": "",
        "joint_zero_rotation_dx": "",
        "joint_zero_rotation_dy": "",
        "joint_zero_rotation_scale": "",
        "joint_zero_rotation_margin_x": "",
        "joint_zero_rotation_margin_y": "",
        "joint_zero_rotation_margin_scale": "",
        "joint_zero_rotation_overlap": "",
        "joint_rotation_score_gain": "",
        "joint_pred_dx": "",
        "joint_pred_dy": "",
        "joint_search_dx_min": "",
        "joint_search_dx_max": "",
        "joint_search_dy_min": "",
        "joint_search_dy_max": "",
        "joint_frame_age_start_ms": "",
        "joint_frame_age_end_ms": "",
        "joint_queue_wait_ms": "",
    }


def _image_center(shape: Tuple[int, ...]) -> Tuple[float, float]:
    h, w = int(shape[0]), int(shape[1])
    return (w - 1) * 0.5, (h - 1) * 0.5


def select_joint_patches(
    nx: np.ndarray,
    ny: np.ndarray,
    *,
    patch: int = JOINT_PATCH,
    stride: int = JOINT_STRIDE,
    max_patches: int = JOINT_MAX_PATCHES,
) -> Tuple[List[JointPatch], List[JointPatch]]:
    """Select informative patches including strong 1D edges (not only corners)."""
    h, w = nx.shape
    ixx = nx * nx
    iyy = ny * ny
    ixy = nx * ny
    k = (patch, patch)
    sxx = cv2.boxFilter(ixx, -1, k, normalize=True, borderType=cv2.BORDER_CONSTANT)
    syy = cv2.boxFilter(iyy, -1, k, normalize=True, borderType=cv2.BORDER_CONSTANT)
    sxy = cv2.boxFilter(ixy, -1, k, normalize=True, borderType=cv2.BORDER_CONSTANT)
    mgx = cv2.boxFilter(nx, -1, k, normalize=True, borderType=cv2.BORDER_CONSTANT)
    mgy = cv2.boxFilter(ny, -1, k, normalize=True, borderType=cv2.BORDER_CONSTANT)
    energy = sxx + syy
    tmp = np.sqrt(np.maximum(0.0, (sxx - syy) ** 2 + 4.0 * sxy * sxy))
    l1 = 0.5 * (sxx + syy + tmp)
    l2 = 0.5 * (sxx + syy - tmp)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(l1 > 1e-8, l2 / l1, 0.0)
    half = patch // 2
    cx0 = (w - 1) * 0.5
    cy0 = (h - 1) * 0.5
    diag = math.hypot(w, h)
    all_cands: List[JointPatch] = []
    for y0 in range(0, max(1, h - patch + 1), stride):
        for x0 in range(0, max(1, w - patch + 1), stride):
            cy = y0 + half
            cx = x0 + half
            e = float(energy[cy, cx])
            r = float(ratio[cy, cx])
            ang = float(np.degrees(np.arctan2(float(mgy[cy, cx]), float(mgx[cy, cx]))) % 180.0)
            if e < JOINT_MIN_ENERGY:
                continue
            # Prefer corners, but keep strong 1D edges.
            corner_boost = 0.55 + 0.45 * min(1.0, max(0.0, r) / 0.25)
            score = e * corner_boost
            rad = math.hypot(cx - cx0, cy - cy0)
            score *= 0.85 + 0.30 * min(1.0, rad / (0.35 * diag))
            all_cands.append(
                JointPatch(x0, y0, patch, float(cx), float(cy), e, r, ang, score)
            )
    ranked = sorted(all_cands, key=lambda p: p.score, reverse=True)
    selected: List[JointPatch] = []
    min_dist = float(patch) * float(GRAD_NMS_FRAC)
    # Soft orientation bins for diversity (0-45,45-90,90-135,135-180).
    bin_counts = [0, 0, 0, 0]
    for c in ranked:
        if len(selected) >= max_patches:
            break
        if any(math.hypot(c.cx - s.cx, c.cy - s.cy) < min_dist for s in selected):
            continue
        b = int(c.orient_deg // 45.0) % 4
        # Skip when this orientation is already over-represented and emptier bins remain.
        if bin_counts[b] >= max(2, max_patches // 3) and min(bin_counts) < bin_counts[b]:
            continue
        selected.append(c)
        bin_counts[b] += 1
    # If orientation filtering left us thin, fill remaining by score only.
    if len(selected) < min(max_patches, 6):
        for c in ranked:
            if len(selected) >= max_patches:
                break
            if any(math.hypot(c.cx - s.cx, c.cy - s.cy) < min_dist for s in selected):
                continue
            if c in selected:
                continue
            selected.append(c)
    # Weights from energy + mild corner preference; capped later at use.
    if selected:
        emax = max(p.energy for p in selected) + 1e-6
        for p in selected:
            p.weight = float(np.clip((p.energy / emax) * (0.7 + 0.3 * min(1.0, p.eigen_ratio / 0.2)), 0.25, JOINT_WEIGHT_CAP))
    return selected, all_cands


def _bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Sample float image at fractional (xs, ys); invalid → nan."""
    h, w = img.shape[:2]
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    valid = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    out = np.full(xs.shape, np.nan, dtype=np.float32)
    if not np.any(valid):
        return out
    x0v = x0[valid]
    y0v = y0[valid]
    x1v = x1[valid]
    y1v = y1[valid]
    wx = (xs[valid] - x0v).astype(np.float32)
    wy = (ys[valid] - y0v).astype(np.float32)
    Ia = img[y0v, x0v]
    Ib = img[y0v, x1v]
    Ic = img[y1v, x0v]
    Id = img[y1v, x1v]
    out[valid] = (
        Ia * (1 - wx) * (1 - wy)
        + Ib * wx * (1 - wy)
        + Ic * (1 - wx) * wy
        + Id * wx * wy
    )
    return out


def _similarity_local_offset(
    u: float, v: float, scale: float, cos_t: float, sin_t: float
) -> Tuple[float, float]:
    """Displacement of a reference point under scale+rotation about the image center.

    local_dx = (s*cos-1)*u - s*sin*v
    local_dy = s*sin*u + (s*cos-1)*v
    """
    sc = float(scale)
    ox = (sc * cos_t - 1.0) * float(u) - (sc * sin_t) * float(v)
    oy = (sc * sin_t) * float(u) + (sc * cos_t - 1.0) * float(v)
    return ox, oy


def _heatmap_for_patch(
    cur_stack: np.ndarray,
    tmpl: np.ndarray,
    patch: JointPatch,
    *,
    pred_dx: float,
    pred_dy: float,
    search_radius: int,
    extra_pad: float,
) -> Optional[Tuple[np.ndarray, float, float, float]]:
    """Return (resp, origin_tl_x, origin_tl_y, background) or None.

    ``extra_pad`` must cover the maximum |scale/rotation-induced| patch-center
    displacement so valid (dx,dy,s,theta) samples are not silently truncated.
    """
    h, w = cur_stack.shape[:2]
    ps = patch.size
    half = ps // 2
    pad = int(math.ceil(abs(float(extra_pad)) + 1.0))
    rad = int(search_radius) + pad
    tl_pred_x = patch.cx + pred_dx - half
    tl_pred_y = patch.cy + pred_dy - half
    x0 = int(math.floor(tl_pred_x - rad))
    y0 = int(math.floor(tl_pred_y - rad))
    x1 = int(math.ceil(tl_pred_x + rad)) + 1
    y1 = int(math.ceil(tl_pred_y + rad)) + 1
    x0c = max(0, x0)
    y0c = max(0, y0)
    x1c = min(w - ps, x1)
    y1c = min(h - ps, y1)
    if x1c < x0c or y1c < y0c:
        return None
    # Keep identity searchable when valid.
    id_tl_x = int(round(patch.cx - half))
    id_tl_y = int(round(patch.cy - half))
    if 0 <= id_tl_x <= w - ps and 0 <= id_tl_y <= h - ps:
        x0c = min(x0c, id_tl_x)
        y0c = min(y0c, id_tl_y)
        x1c = max(x1c, id_tl_x)
        y1c = max(y1c, id_tl_y)
    roi = cur_stack[y0c : y1c + ps, x0c : x1c + ps]
    if roi.shape[0] < ps or roi.shape[1] < ps:
        return None
    try:
        resp = cv2.matchTemplate(roi, tmpl, cv2.TM_CCORR_NORMED)
    except cv2.error:
        return None
    if resp.size == 0:
        return None
    # Background ≈ median; flat heatmaps have low std.
    bg = float(np.median(resp))
    return resp.astype(np.float32), float(x0c), float(y0c), bg


def _axis_peak_confidence(profile: np.ndarray) -> Tuple[float, float, bool]:
    """Return (best_value_index_as_float_coord, confidence 0..1, valid)."""
    if profile.size < 3 or not np.isfinite(profile).any():
        return 0.0, 0.0, False
    i = int(np.nanargmax(profile))
    best = float(profile[i])
    excl = max(1, JOINT_SECOND_PEAK_EXCLUSION)
    masked = profile.copy()
    a = max(0, i - excl)
    b = min(profile.size, i + excl + 1)
    masked[a:b] = -np.inf
    second = float(np.nanmax(masked)) if np.isfinite(masked).any() else -1.0
    margin = best - second
    # Local curvature.
    if 0 < i < profile.size - 1:
        curv = 2.0 * best - float(profile[i - 1]) - float(profile[i + 1])
    else:
        curv = 0.0
    conf = float(
        np.clip(0.55 * min(1.0, margin / max(1e-6, JOINT_AXIS_MARGIN * 3)) + 0.45 * min(1.0, max(0.0, curv) / 0.05), 0.0, 1.0)
    )
    valid = margin >= JOINT_AXIS_MARGIN and best >= JOINT_MIN_SCORE
    return float(i), conf, valid


class JointMatcherCache:
    def __init__(self) -> None:
        self.ref_id: Optional[int] = None
        self.stack: Optional[np.ndarray] = None
        self.selected: List[JointPatch] = []
        self.candidates: List[JointPatch] = []
        self.gray_shape: Tuple[int, int] = (0, 0)
        self.templates: List[np.ndarray] = []

    def ensure(self, ref_gray: np.ndarray, ref_id: Optional[int]) -> None:
        g = _to_gray(ref_gray)
        shape = (int(g.shape[0]), int(g.shape[1]))
        if (
            self.stack is not None
            and self.ref_id == ref_id
            and self.gray_shape == shape
            and self.selected
        ):
            return
        nx, ny, stack = preprocess_gradients(g, eps=GRAD_EPS)
        self.selected, self.candidates = select_joint_patches(nx, ny)
        self.templates = []
        for p in self.selected:
            tmpl = stack[p.y0 : p.y0 + p.size, p.x0 : p.x0 + p.size]
            self.templates.append(tmpl.copy())
        self.stack = stack
        self.ref_id = ref_id
        self.gray_shape = shape


_CACHE = JointMatcherCache()


def match_joint_gradients(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    *,
    ref_id: Optional[int] = None,
    pred_dx: float = 0.0,
    pred_dy: float = 0.0,
    pred_scale: float = 1.0,
    budget_ms: float = JOINT_BUDGET_MS,
    n_detected: int = 0,
    capture_t: Optional[float] = None,
    queue_wait_ms: Optional[float] = None,
) -> JointResult:
    """Joint correlation search over dx, dy, scale, and small in-plane rotation.

    Rotation candidates come from JOINT_ROTATION_CANDIDATES_DEG (degrees). Set to
    ``[0]`` to restore the previous zero-rotation matcher. Incomplete evaluation
    of the search volume is never accepted as a confident measurement.
    """
    global _LAST_JOINT_DIAG
    t0 = time.monotonic()
    deadline = t0 + max(0.001, float(budget_ms) / 1000.0)
    diag = empty_joint_diag()
    diag["joint_pred_dx"] = f"{float(pred_dx):.3f}"
    diag["joint_pred_dy"] = f"{float(pred_dy):.3f}"
    if queue_wait_ms is not None and np.isfinite(float(queue_wait_ms)):
        diag["joint_queue_wait_ms"] = f"{float(queue_wait_ms):.1f}"
    if capture_t is not None and np.isfinite(float(capture_t)):
        diag["joint_frame_age_start_ms"] = f"{1000.0 * max(0.0, t0 - float(capture_t)):.1f}"

    t_pre0 = time.monotonic()
    _CACHE.ensure(ref_gray, ref_id)
    selected = list(_CACHE.selected)
    diag["joint_candidate_patches"] = len(_CACHE.candidates)
    diag["joint_selected_patches"] = len(selected)
    if not selected:
        diag["joint_rejection_reason"] = "no_informative_patches"
        ms = 1000.0 * (time.monotonic() - t0)
        diag["joint_total_ms"] = f"{ms:.2f}"
        diag["joint_preprocess_ms"] = f"{1000.0 * (time.monotonic() - t_pre0):.2f}"
        _LAST_JOINT_DIAG = diag
        return JointResult(False, rejection_reason="no_informative_patches", diag=diag, processing_ms=ms)

    _, _, cur_stack = preprocess_gradients(cur_gray, eps=GRAD_EPS)
    preprocess_ms = 1000.0 * (time.monotonic() - t_pre0)
    diag["joint_preprocess_ms"] = f"{preprocess_ms:.2f}"
    h, w = cur_stack.shape[:2]
    cx, cy = _image_center(cur_stack.shape)

    # Scale candidates centered on prediction when available.
    base = float(pred_scale) if np.isfinite(pred_scale) and pred_scale > 0.2 else 1.0
    scales = tuple(sorted({round(base * s / 1.0, 4) for s in JOINT_SCALE_CANDIDATES}))
    if abs(base - 1.0) < 0.08 and 1.0 not in scales:
        scales = tuple(sorted(set(scales) | {1.0}))

    rots_deg = _rotation_candidates_deg()
    rots_rad = tuple(float(math.radians(d)) for d in rots_deg)
    cos_tabs = tuple(float(math.cos(th)) for th in rots_rad)
    sin_tabs = tuple(float(math.sin(th)) for th in rots_rad)
    zero_ri = next((i for i, d in enumerate(rots_deg) if abs(d) < 1e-9), 0)

    # Max scale/rotation-induced center offset → expand correlation ROI.
    extra_pad = 0.0
    for p in selected:
        u = float(p.cx - cx)
        v = float(p.cy - cy)
        for sc in scales:
            for cos_t, sin_t in zip(cos_tabs, sin_tabs):
                ox, oy = _similarity_local_offset(u, v, sc, cos_t, sin_t)
                extra_pad = max(extra_pad, abs(ox), abs(oy))

    t_hm0 = time.monotonic()
    heatmaps: List[Tuple[JointPatch, np.ndarray, float, float, float, float]] = []
    timed_out_hm = False
    for p, tmpl in zip(selected, _CACHE.templates):
        if time.monotonic() > deadline:
            timed_out_hm = True
            break
        got = _heatmap_for_patch(
            cur_stack,
            tmpl,
            p,
            pred_dx=pred_dx,
            pred_dy=pred_dy,
            search_radius=JOINT_SEARCH_RADIUS,
            extra_pad=extra_pad,
        )
        if got is None:
            continue
        resp, ox, oy, bg = got
        if float(np.nanstd(resp)) < 1e-4 and float(np.nanmax(resp)) < JOINT_MIN_SCORE:
            continue
        heatmaps.append((p, resp, ox, oy, bg, float(p.weight)))
    heatmap_ms = 1000.0 * (time.monotonic() - t_hm0)
    diag["joint_heatmap_ms"] = f"{heatmap_ms:.2f}"
    diag["joint_template_ms"] = f"{heatmap_ms:.2f}"
    if len(heatmaps) < JOINT_MIN_CONTRIBUTING:
        why = (
            "joint_timeout_too_few_heatmaps"
            if timed_out_hm
            else f"too_few_heatmaps={len(heatmaps)}<{JOINT_MIN_CONTRIBUTING}"
        )
        diag["joint_rejection_reason"] = why
        ms = 1000.0 * (time.monotonic() - t0)
        diag["joint_total_ms"] = f"{ms:.2f}"
        if capture_t is not None and np.isfinite(float(capture_t)):
            diag["joint_frame_age_end_ms"] = f"{1000.0 * max(0.0, time.monotonic() - float(capture_t)):.1f}"
        _LAST_JOINT_DIAG = diag
        return JointResult(False, rejection_reason=why, diag=diag, processing_ms=ms)

    # Past deadline with enough heatmaps: keep full candidate grids but still
    # require a complete volume; do not silently shrink into a fake success.
    # (Timeout during aggregation rejects below.)

    # Translation grid centered on prediction; always include 0 when near.
    rad = float(JOINT_SEARCH_RADIUS)
    step = float(JOINT_DX_STEP)
    dx_vals = np.arange(-rad, rad + 1e-6, step, dtype=np.float32) + float(pred_dx)
    dy_vals = np.arange(-rad, rad + 1e-6, step, dtype=np.float32) + float(pred_dy)
    if abs(float(pred_dx)) <= rad + 1e-6 and not np.any(np.isclose(dx_vals, 0.0, atol=0.51 * step)):
        dx_vals = np.sort(np.unique(np.concatenate([dx_vals, np.array([0.0], dtype=np.float32)])))
    if abs(float(pred_dy)) <= rad + 1e-6 and not np.any(np.isclose(dy_vals, 0.0, atol=0.51 * step)):
        dy_vals = np.sort(np.unique(np.concatenate([dy_vals, np.array([0.0], dtype=np.float32)])))
    dx_vals = dx_vals[(dx_vals >= pred_dx - rad - 1e-3) & (dx_vals <= pred_dx + rad + 1e-3)]
    dy_vals = dy_vals[(dy_vals >= pred_dy - rad - 1e-3) & (dy_vals <= pred_dy + rad + 1e-3)]
    diag["joint_search_dx_min"] = f"{float(dx_vals[0]):.3f}" if dx_vals.size else ""
    diag["joint_search_dx_max"] = f"{float(dx_vals[-1]):.3f}" if dx_vals.size else ""
    diag["joint_search_dy_min"] = f"{float(dy_vals[0]):.3f}" if dy_vals.size else ""
    diag["joint_search_dy_max"] = f"{float(dy_vals[-1]):.3f}" if dy_vals.size else ""
    if dx_vals.size == 0 or dy_vals.size == 0:
        why = "empty_search_grid"
        diag["joint_rejection_reason"] = why
        ms = 1000.0 * (time.monotonic() - t0)
        diag["joint_total_ms"] = f"{ms:.2f}"
        _LAST_JOINT_DIAG = diag
        return JointResult(False, rejection_reason=why, diag=diag, processing_ms=ms)

    DX, DY = np.meshgrid(dx_vals, dy_vals)  # (Ny, Nx)
    n_sc = len(scales)
    n_rot = len(rots_deg)
    # Volume layout: (rotation, scale, dy, dx)
    score_vol = np.zeros((n_rot, n_sc, DY.shape[0], DX.shape[1]), dtype=np.float32)
    weight_vol = np.zeros_like(score_vol)
    valid_vol = np.zeros_like(score_vol)

    # Precompute per-patch scale×rotation center offsets (float32).
    n_hm = len(heatmaps)
    off_x = np.zeros((n_rot, n_sc, n_hm), dtype=np.float32)
    off_y = np.zeros((n_rot, n_sc, n_hm), dtype=np.float32)
    for hi, (p, *_rest) in enumerate(heatmaps):
        u = float(p.cx - cx)
        v = float(p.cy - cy)
        for ri, (cos_t, sin_t) in enumerate(zip(cos_tabs, sin_tabs)):
            for si, sc in enumerate(scales):
                ox, oy = _similarity_local_offset(u, v, sc, cos_t, sin_t)
                off_x[ri, si, hi] = ox
                off_y[ri, si, hi] = oy

    half = float(JOINT_PATCH) * 0.5
    t_sr0 = time.monotonic()
    timed_out_search = False
    # cv2.remap over the dx/dy grid; reuse map buffers to cut allocations.
    map_x = np.empty(DX.shape, dtype=np.float32)
    map_y = np.empty(DY.shape, dtype=np.float32)
    for ri in range(n_rot):
        if time.monotonic() > deadline:
            timed_out_search = True
            break
        for si, sc in enumerate(scales):
            plane_s = score_vol[ri, si]
            plane_w = weight_vol[ri, si]
            plane_v = valid_vol[ri, si]
            for hi, (p, resp, ox, oy, bg, wgt) in enumerate(heatmaps):
                shift_x = float(p.cx + float(off_x[ri, si, hi]) - half - ox)
                shift_y = float(p.cy + float(off_y[ri, si, hi]) - half - oy)
                np.add(DX, shift_x, out=map_x)
                np.add(DY, shift_y, out=map_y)
                rh, rw = resp.shape
                valid = (map_x >= 0.0) & (map_y >= 0.0) & (map_x < (rw - 1)) & (map_y < (rh - 1))
                samp = cv2.remap(
                    resp,
                    map_x,
                    map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                ww = min(float(wgt), float(JOINT_WEIGHT_CAP))
                # In-place: contrib = max(samp-bg, 0) on valid cells.
                np.subtract(samp, float(bg), out=samp)
                np.maximum(samp, 0.0, out=samp)
                samp[~valid] = 0.0
                plane_s += ww * samp
                plane_w += ww * valid.astype(np.float32, copy=False)
                plane_v += valid.astype(np.float32, copy=False)

    search_ms = 1000.0 * (time.monotonic() - t_sr0)
    diag["joint_search_ms"] = f"{search_ms:.2f}"
    diag["joint_aggregate_ms"] = f"{search_ms:.2f}"
    # Time spent evaluating non-zero rotations (approx fraction of planes).
    if n_rot > 1:
        diag["joint_rotation_search_ms"] = f"{search_ms * (n_rot - 1) / float(n_rot):.2f}"
    else:
        diag["joint_rotation_search_ms"] = "0.00"

    if timed_out_search:
        why = "joint_timeout_during_search"
        diag["joint_rejection_reason"] = why
        ms = 1000.0 * (time.monotonic() - t0)
        diag["joint_total_ms"] = f"{ms:.2f}"
        if capture_t is not None and np.isfinite(float(capture_t)):
            diag["joint_frame_age_end_ms"] = f"{1000.0 * max(0.0, time.monotonic() - float(capture_t)):.1f}"
        _LAST_JOINT_DIAG = diag
        return JointResult(False, rejection_reason=why, diag=diag, processing_ms=ms)

    t_cf0 = time.monotonic()
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_score = np.where(weight_vol > 1e-6, score_vol / weight_vol, -np.inf)
    overlap = valid_vol / max(1.0, float(len(heatmaps)))
    norm_score = np.where(
        overlap >= JOINT_OVERLAP_MIN,
        norm_score,
        norm_score - 0.5 * (JOINT_OVERLAP_MIN - overlap),
    )

    if not np.isfinite(norm_score).any():
        why = "no_finite_joint_scores"
        diag["joint_rejection_reason"] = why
        ms = 1000.0 * (time.monotonic() - t0)
        diag["joint_total_ms"] = f"{ms:.2f}"
        diag["joint_confidence_ms"] = f"{1000.0 * (time.monotonic() - t_cf0):.2f}"
        _LAST_JOINT_DIAG = diag
        return JointResult(False, rejection_reason=why, diag=diag, processing_ms=ms)

    flat_idx = int(np.nanargmax(norm_score))
    ri_b, si_b, yi_b, xi_b = np.unravel_index(flat_idx, norm_score.shape)
    best_score = float(norm_score[ri_b, si_b, yi_b, xi_b])
    best_dx = float(dx_vals[xi_b])
    best_dy = float(dy_vals[yi_b])
    best_scale = float(scales[si_b])
    best_rot = float(rots_deg[ri_b])
    best_overlap = float(overlap[ri_b, si_b, yi_b, xi_b])

    # Subpixel translation refine on winning (rotation, scale) plane.
    plane = norm_score[ri_b, si_b]
    if 0 < xi_b < plane.shape[1] - 1 and 0 < yi_b < plane.shape[0] - 1:
        dxm, dx0, dxp = float(plane[yi_b, xi_b - 1]), float(plane[yi_b, xi_b]), float(plane[yi_b, xi_b + 1])
        dym, dy0, dyp = float(plane[yi_b - 1, xi_b]), float(plane[yi_b, xi_b]), float(plane[yi_b + 1, xi_b])
        denom_x = dxm - 2 * dx0 + dxp
        denom_y = dym - 2 * dy0 + dyp
        if abs(denom_x) > 1e-6:
            ox = 0.5 * (dxm - dxp) / denom_x
            if abs(ox) <= 1.0:
                best_dx += float(ox) * step
        if abs(denom_y) > 1e-6:
            oy = 0.5 * (dym - dyp) / denom_y
            if abs(oy) <= 1.0:
                best_dy += float(oy) * step

    # Diagnostic global second-best (not used for acceptance).
    masked = norm_score.copy()
    excl = int(JOINT_SECOND_PEAK_EXCLUSION)
    r0 = max(0, ri_b - 1)
    r1 = min(n_rot, ri_b + 2)
    s0 = max(0, si_b - 1)
    s1 = min(n_sc, si_b + 2)
    y0 = max(0, yi_b - excl)
    y1 = min(plane.shape[0], yi_b + excl + 1)
    x0 = max(0, xi_b - excl)
    x1 = min(plane.shape[1], xi_b + excl + 1)
    masked[r0:r1, s0:s1, y0:y1, x0:x1] = -np.inf
    if np.isfinite(masked).any():
        second = float(np.nanmax(masked))
    else:
        second = -1.0
    peak_margin = best_score - second
    side = masked[np.isfinite(masked)]
    sidelobe = float(np.median(side)) if side.size else 0.0
    psr = (best_score - sidelobe) / max(1e-6, float(np.std(side)) if side.size > 2 else 1e-3)

    # Independent profiles: max over the other three parameters.
    score_dx = np.nanmax(norm_score, axis=(0, 1, 2))  # → Nx
    score_dy = np.nanmax(norm_score, axis=(0, 1, 3))  # → Ny
    score_sc = np.nanmax(norm_score, axis=(0, 2, 3))  # → n_sc
    score_rot = np.nanmax(norm_score, axis=(1, 2, 3))  # → n_rot

    def _prof_conf(
        prof: np.ndarray,
        idx: int,
        margin_need: float,
        *,
        axis_vals: Optional[np.ndarray] = None,
        origin: float = 0.0,
    ) -> Tuple[float, bool]:
        """1D peak confidence.

        When ``axis_vals`` is provided and the best excluded competitor lies on the
        same side of ``origin`` as the winner (same direction), low peak-margin does
        not invalidate the profile or penalize confidence — same idea as scale
        same-side neighbors not triggering scale_translation_coupled.
        """
        if prof.size < 3 or idx < 0 or idx >= prof.size:
            # Single-bin rotation grid: treat as unknown sharpness, not a failure of dx/dy.
            if prof.size == 1 and idx == 0 and np.isfinite(prof[0]):
                best = float(prof[0])
                return float(np.clip(best / max(1e-6, JOINT_MIN_SCORE), 0.0, 1.0)), best >= JOINT_MIN_SCORE * 0.8
            return 0.0, False
        best = float(prof[idx])
        m = prof.copy()
        a = max(0, idx - excl)
        b = min(prof.size, idx + excl + 1)
        m[a:b] = -np.inf
        sec_idx = int(np.nanargmax(m)) if np.isfinite(m).any() else -1
        sec = float(m[sec_idx]) if sec_idx >= 0 else -1.0
        margin = best - sec
        same_dir = False
        if (
            axis_vals is not None
            and sec_idx >= 0
            and sec_idx < int(axis_vals.shape[0])
            and np.isfinite(sec)
            and sec > -np.inf
        ):
            w = float(axis_vals[idx]) - float(origin)
            c = float(axis_vals[sec_idx]) - float(origin)
            # Near-zero either side is not an opposing competitor.
            same_dir = (w * c > 0.0) or abs(w) < 2.0 or abs(c) < 2.0
        if 0 < idx < prof.size - 1:
            curv = 2.0 * best - float(prof[idx - 1]) - float(prof[idx + 1])
        else:
            curv = 0.0
        margin_term = 1.0 if same_dir else min(1.0, margin / max(1e-6, margin_need * 2))
        conf = float(
            np.clip(
                0.5 * margin_term
                + 0.3 * min(1.0, max(0.0, curv) / 0.04)
                + 0.2 * min(1.0, max(0.0, best) / 0.2),
                0.0,
                1.0,
            )
        )
        sharp_ok = best >= JOINT_MIN_SCORE * 0.8
        if same_dir:
            return conf, sharp_ok
        return conf, (margin >= margin_need and sharp_ok)

    raw_conf_dx, dx_profile_ok = _prof_conf(
        score_dx, int(xi_b), JOINT_AXIS_MARGIN, axis_vals=np.asarray(dx_vals, dtype=np.float64)
    )
    raw_conf_dy, dy_profile_ok = _prof_conf(
        score_dy, int(yi_b), JOINT_AXIS_MARGIN, axis_vals=np.asarray(dy_vals, dtype=np.float64)
    )
    raw_conf_sc, scale_profile_ok = _prof_conf(
        score_sc,
        int(si_b),
        JOINT_SCALE_MARGIN,
        axis_vals=np.asarray(scales, dtype=np.float64),
        origin=1.0,
    )
    raw_conf_rot, rot_profile_ok = _prof_conf(score_rot, int(ri_b), JOINT_ROT_MARGIN)

    translation_boundary = int(
        xi_b <= 0 or yi_b <= 0 or xi_b >= len(dx_vals) - 1 or yi_b >= len(dy_vals) - 1
    )
    rotation_boundary = int(n_rot > 1 and (ri_b == 0 or ri_b == n_rot - 1))
    scale_boundary = int(si_b == 0 or si_b == n_sc - 1)
    boundary_peak = int(translation_boundary or scale_boundary or rotation_boundary)

    win_dx_grid = float(dx_vals[xi_b])
    win_dy_grid = float(dy_vals[yi_b])
    win_sc_grid = float(scales[si_b])
    win_rot_grid = float(rots_deg[ri_b])
    excl_t = float(TRANSLATION_EXCLUSION_PX)
    excl_s = float(SCALE_EXCLUSION)
    excl_r = float(ROTATION_EXCLUSION_DEG)

    def _best_competitor(
        mask: np.ndarray,
    ) -> Tuple[Optional[float], Optional[Tuple[float, float, float, float]]]:
        if not np.any(mask) or not np.isfinite(norm_score[mask]).any():
            return None, None
        masked_sc = np.where(mask, norm_score, -np.inf)
        fi = int(np.nanargmax(masked_sc))
        ri, si, yi, xi = np.unravel_index(fi, masked_sc.shape)
        return float(masked_sc[ri, si, yi, xi]), (
            float(dx_vals[xi]),
            float(dy_vals[yi]),
            float(scales[si]),
            float(rots_deg[ri]),
        )

    # Broadcast grids for exclusion; other parameters free (incl. rotation).
    dx_b = DX[None, None, :, :]
    dy_b = DY[None, None, :, :]
    scale_arr = np.asarray(scales, dtype=np.float32).reshape(1, -1, 1, 1)
    rot_arr = np.asarray(rots_deg, dtype=np.float32).reshape(-1, 1, 1, 1)
    mask_x = np.broadcast_to(np.abs(dx_b - win_dx_grid) >= excl_t, norm_score.shape)
    mask_y = np.broadcast_to(np.abs(dy_b - win_dy_grid) >= excl_t, norm_score.shape)
    mask_s = np.broadcast_to(np.abs(scale_arr - win_sc_grid) >= excl_s, norm_score.shape)
    mask_r = np.broadcast_to(np.abs(rot_arr - win_rot_grid) >= excl_r, norm_score.shape)

    comp_x_score, comp_x_at = _best_competitor(mask_x)
    comp_y_score, comp_y_at = _best_competitor(mask_y)
    comp_s_score, comp_s_at = _best_competitor(mask_s)
    comp_r_score, comp_r_at = _best_competitor(mask_r)

    margin_x: Optional[float] = (best_score - comp_x_score) if comp_x_score is not None else None
    margin_y: Optional[float] = (best_score - comp_y_score) if comp_y_score is not None else None
    margin_scale: Optional[float] = (best_score - comp_s_score) if comp_s_score is not None else None
    margin_rot: Optional[float] = (best_score - comp_r_score) if comp_r_score is not None else None

    def _axis_direction_agree(
        winner: float,
        competitor: Optional[Tuple[float, float, float, float]],
        axis: str,
    ) -> Optional[bool]:
        """None = no competitor; True = same direction; False = opposing signs."""
        if competitor is None:
            return None
        cdx, cdy, _csc, _crt = competitor
        cval = float(cdx if axis == "x" else cdy)
        w = float(winner)
        # Near-zero on either side is not a directional conflict.
        if abs(w) < 2.0 or abs(cval) < 2.0:
            return (w * cval) >= 0.0
        return (w * cval) > 0.0

    def _same_axis_direction(
        winner: float,
        competitor: Optional[Tuple[float, float, float, float]],
        axis: str,
    ) -> bool:
        """True only when a competitor exists and agrees on sign (waiver for low margin)."""
        return _axis_direction_agree(winner, competitor, axis) is True

    def _opposing_axis(
        winner: float,
        competitor: Optional[Tuple[float, float, float, float]],
        axis: str,
    ) -> bool:
        return _axis_direction_agree(winner, competitor, axis) is False

    pts = [(p.cx, p.cy) for p, *_ in heatmaps]
    baseline = 0.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            baseline = max(baseline, math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]))
    diag_len = math.hypot(w, h)
    scale_baseline_ok = baseline >= JOINT_SCALE_BASELINE_FRAC * diag_len
    # Rotation observability needs spatial spread similar to scale.
    rotation_spread_ok = scale_baseline_ok

    # Neighboring scale with similar score + different translation: only reject when
    # the two peaks disagree on s>1 vs s<1. Same-side peaks keep the highest (winner).
    scale_coupled = False
    if n_sc >= 3 and 0 < si_b < n_sc - 1:
        for sj in (si_b - 1, si_b + 1):
            pl = norm_score[ri_b, sj]
            if not np.isfinite(pl).any():
                continue
            jj = int(np.nanargmax(pl))
            yj, xj = np.unravel_index(jj, pl.shape)
            scn = float(pl[yj, xj])
            dxn = float(dx_vals[xj])
            dyn = float(dy_vals[yj])
            neigh_scale = float(scales[sj])
            same_side = (best_scale - 1.0) * (neigh_scale - 1.0) > 0.0
            if (
                abs(scn - best_score) < JOINT_SCALE_MARGIN
                and (abs(dxn - best_dx) > 2.0 or abs(dyn - best_dy) > 2.0)
                and not same_side
            ):
                scale_coupled = True

    # ---- Zero-rotation comparison (extracted; no rematch) ----
    zero_plane = norm_score[zero_ri]
    zero_overlap = overlap[zero_ri]
    if np.isfinite(zero_plane).any():
        zfi = int(np.nanargmax(zero_plane))
        zsi, zyi, zxi = np.unravel_index(zfi, zero_plane.shape)
        z_score = float(zero_plane[zsi, zyi, zxi])
        z_dx = float(dx_vals[zxi])
        z_dy = float(dy_vals[zyi])
        z_sc = float(scales[zsi])
        z_ov = float(zero_overlap[zsi, zyi, zxi])
        z_mask_x = np.broadcast_to(np.abs(DX - z_dx) >= excl_t, zero_plane.shape)
        z_mask_y = np.broadcast_to(np.abs(DY - z_dy) >= excl_t, zero_plane.shape)
        z_scale_arr = np.asarray(scales, dtype=np.float32).reshape(-1, 1, 1)
        z_mask_s = np.broadcast_to(np.abs(z_scale_arr - z_sc) >= excl_s, zero_plane.shape)

        def _z_comp(mask: np.ndarray) -> Optional[float]:
            if not np.any(mask) or not np.isfinite(zero_plane[mask]).any():
                return None
            return float(np.nanmax(np.where(mask, zero_plane, -np.inf)))

        zx = _z_comp(z_mask_x)
        zy = _z_comp(z_mask_y)
        zs = _z_comp(z_mask_s)
        z_mx = (z_score - zx) if zx is not None else None
        z_my = (z_score - zy) if zy is not None else None
        z_ms = (z_score - zs) if zs is not None else None
    else:
        z_score = z_dx = z_dy = z_sc = z_ov = float("nan")
        z_mx = z_my = z_ms = None

    # Full-quality overlap vs control-usable soft band [CONTROL_MIN, OVERLAP_MIN).
    soft_overlap = bool(
        best_overlap + 1e-12 >= float(JOINT_OVERLAP_CONTROL_MIN)
        and best_overlap + 1e-12 < float(JOINT_OVERLAP_MIN)
    )
    global_ok = (
        best_score >= JOINT_MIN_SCORE
        and best_overlap >= float(JOINT_OVERLAP_CONTROL_MIN)
        and len(heatmaps) >= JOINT_MIN_CONTRIBUTING
    )

    dx_rej = ""
    dy_rej = ""
    scale_rej = ""

    if not global_ok:
        if best_score < JOINT_MIN_SCORE:
            dx_rej = dy_rej = scale_rej = f"joint_score={best_score:.3f}<{JOINT_MIN_SCORE}"
        elif best_overlap < float(JOINT_OVERLAP_CONTROL_MIN):
            dx_rej = dy_rej = scale_rej = (
                f"joint_overlap={best_overlap:.2f}<{float(JOINT_OVERLAP_CONTROL_MIN):.2f}"
            )
        else:
            dx_rej = dy_rej = scale_rej = "joint_global_failed"
    else:
        if not dx_profile_ok:
            dx_rej = "dx_profile_ambiguous"
        elif margin_x is None:
            dx_rej = "dx_margin_unknown_coverage"
        elif margin_x < MIN_MARGIN_X and _opposing_axis(best_dx, comp_x_at, "x"):
            dx_rej = "dx_opposing_competitor"
        elif margin_x < MIN_MARGIN_X and not _same_axis_direction(best_dx, comp_x_at, "x"):
            dx_rej = f"dx_margin={margin_x:.4f}<{MIN_MARGIN_X}"
        # else: low margin + same-direction competitor → keep dx (scale analogue)

        if not dy_profile_ok:
            dy_rej = "dy_profile_ambiguous"
        elif margin_y is None:
            dy_rej = "dy_margin_unknown_coverage"
        elif margin_y < MIN_MARGIN_Y and _opposing_axis(best_dy, comp_y_at, "y"):
            dy_rej = "dy_opposing_competitor"
        elif margin_y < MIN_MARGIN_Y and not _same_axis_direction(best_dy, comp_y_at, "y"):
            dy_rej = f"dy_margin={margin_y:.4f}<{MIN_MARGIN_Y}"

        if not scale_profile_ok:
            scale_rej = "scale_peak_ambiguous"
        elif margin_scale is None:
            scale_rej = "scale_margin_unknown_coverage"
        elif margin_scale < MIN_MARGIN_SCALE:
            scale_rej = f"scale_margin={margin_scale:.4f}<{MIN_MARGIN_SCALE}"
        elif not scale_baseline_ok:
            scale_rej = f"scale_baseline={baseline:.1f}<{JOINT_SCALE_BASELINE_FRAC * diag_len:.1f}"
        elif scale_coupled:
            scale_rej = "scale_translation_coupled"
        elif scale_boundary:
            scale_rej = f"scale_boundary={best_scale:.3f}"
        elif abs(best_scale - 1.0) < 1e-6 and raw_conf_sc < 0.35:
            scale_rej = "scale_indistinguishable"

    # Translation/scale validity: rotation uncertainty must NOT auto-invalidate.
    # Same-direction competitors do not fail the axis on low margin (scale analogue).
    dx_valid = bool(
        global_ok
        and dx_profile_ok
        and margin_x is not None
        and (margin_x >= MIN_MARGIN_X or _same_axis_direction(best_dx, comp_x_at, "x"))
    )
    dy_valid = bool(
        global_ok
        and dy_profile_ok
        and margin_y is not None
        and (margin_y >= MIN_MARGIN_Y or _same_axis_direction(best_dy, comp_y_at, "y"))
    )
    if global_ok:
        if dx_valid:
            dx_rej = ""
        elif not dx_rej:
            dx_rej = "dx_rejected"
        if dy_valid:
            dy_rej = ""
        elif not dy_rej:
            dy_rej = "dy_rejected"

    translation_valid = bool(dx_valid and dy_valid)
    scale_valid = bool(
        global_ok
        and scale_profile_ok
        and margin_scale is not None
        and margin_scale >= MIN_MARGIN_SCALE
        and scale_baseline_ok
        and not scale_coupled
        and not scale_boundary
        and not (abs(best_scale - 1.0) < 1e-6 and raw_conf_sc < 0.35)
    )
    if scale_valid:
        scale_rej = ""
    elif global_ok and not scale_rej:
        scale_rej = "scale_rejected"

    # Diagnostic-only rotation observability (never gates translation/scale; never commands).
    rotation_valid_diag = bool(
        global_ok
        and n_rot > 1
        and rot_profile_ok
        and margin_rot is not None
        and margin_rot >= JOINT_ROT_MARGIN
        and rotation_spread_ok
        and not rotation_boundary
    )

    conf_dx = raw_conf_dx if dx_valid else 0.0
    conf_dy = raw_conf_dy if dy_valid else 0.0
    conf_sc = raw_conf_sc if scale_valid else 0.0
    conf_rot = raw_conf_rot if rotation_valid_diag else 0.0

    result = JointResult(False, diag=diag)
    result.n = int(len(heatmaps))
    result.coverage = float(best_overlap)
    result.soft_overlap = bool(soft_overlap and global_ok)
    result.reproj = float(
        max(0.0, 3.0 * (1.0 - min(1.0, max(0.0, (margin_x or 0.0), (margin_y or 0.0)) / 0.1)))
    )
    result.dx_valid = dx_valid
    result.dy_valid = dy_valid
    result.translation_valid = translation_valid
    result.scale_valid = scale_valid
    result.scale_available = scale_valid
    result.rotation_valid = False  # never used for flight commands
    result.scale_rejection_reason = scale_rej
    result.conf_x = conf_dx
    result.conf_y = conf_dy
    result.conf_s = conf_sc
    diag["joint_soft_overlap"] = int(result.soft_overlap)
    diag["joint_overlap_control_min"] = f"{float(JOINT_OVERLAP_CONTROL_MIN):.3f}"
    diag["joint_overlap_min"] = f"{float(JOINT_OVERLAP_MIN):.3f}"

    if translation_valid:
        result.x = best_dx
        result.y = best_dy
        result.s = best_scale if scale_valid else 1.0
        result.ok = True
        result.method = "joint_gradient_scale" if scale_valid else "joint_gradient_translation"
        if result.soft_overlap:
            result.method += "+soft_overlap"
        result.conf_track = float(
            np.clip(
                0.35 * min(1.0, min(margin_x or 0.0, margin_y or 0.0) / 0.08)
                + 0.25 * min(1.0, best_score / 0.25)
                + 0.20 * min(1.0, best_overlap)
                + 0.20 * min(1.0, len(heatmaps) / 8.0),
                0.0,
                1.0,
            )
        )
        if result.soft_overlap:
            result.conf_track = float(np.clip(result.conf_track * 0.85, 0.0, 1.0))
        if not scale_valid:
            result.rejection_reason = ""
    elif dx_valid or dy_valid or scale_valid:
        # Per-axis accept: clear axes drive control; ambiguous axes stay undecided (0 / s=1).
        result.x = best_dx if dx_valid else 0.0
        result.y = best_dy if dy_valid else 0.0
        result.s = best_scale if scale_valid else 1.0
        result.ok = True
        axis_tags = []
        if dx_valid:
            axis_tags.append("dx")
        if dy_valid:
            axis_tags.append("dy")
        if scale_valid:
            axis_tags.append("scale")
        result.method = "joint_gradient_partial_" + "+".join(axis_tags)
        if result.soft_overlap:
            result.method += "+soft_overlap"
        missing = []
        if not dx_valid:
            missing.append(dx_rej or "dx")
        if not dy_valid:
            missing.append(dy_rej or "dy")
        if not scale_valid:
            missing.append(scale_rej or "scale")
        result.rejection_reason = ""
        diag["joint_partial_missing"] = "+".join(missing)
        confs = [c for c, ok in ((conf_dx, dx_valid), (conf_dy, dy_valid), (conf_sc, scale_valid)) if ok]
        result.conf_track = float(np.clip(max(confs) if confs else 0.0, 0.0, 1.0))
        if result.soft_overlap:
            result.conf_track = float(np.clip(result.conf_track * 0.85, 0.0, 1.0))
    else:
        result.method = "joint_gradient_failed"
        if not global_ok:
            if best_score < JOINT_MIN_SCORE:
                result.rejection_reason = f"joint_score={best_score:.3f}<{JOINT_MIN_SCORE}"
            elif best_overlap < float(JOINT_OVERLAP_CONTROL_MIN):
                result.rejection_reason = (
                    f"joint_overlap={best_overlap:.2f}<{float(JOINT_OVERLAP_CONTROL_MIN):.2f}"
                )
            else:
                result.rejection_reason = "joint_global_failed"
        else:
            parts = [r for r in (dx_rej, dy_rej) if r]
            result.rejection_reason = "+".join(parts) if parts else "joint_rejected"

    viz = None
    if JOINT_STORE_VIZ:
        pl = plane.copy()
        finite = pl[np.isfinite(pl)]
        if finite.size:
            lo, hi = float(np.percentile(finite, 5)), float(np.percentile(finite, 99))
            if hi <= lo:
                hi = lo + 1e-3
            norm = np.clip((pl - lo) / (hi - lo), 0, 1)
            viz = (norm * 255).astype(np.uint8)
            viz = cv2.applyColorMap(viz, cv2.COLORMAP_TURBO)
            cv2.drawMarker(viz, (int(xi_b), int(yi_b)), (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
        result.viz_heatmap = viz

    parts = []
    for hi, (p, resp, ox, oy, bg, wgt) in enumerate(heatmaps):
        ox_sr = float(off_x[ri_b, si_b, hi])
        oy_sr = float(off_y[ri_b, si_b, hi])
        tl_x = (p.cx + ox_sr + best_dx) - half
        tl_y = (p.cy + oy_sr + best_dy) - half
        hx = tl_x - ox
        hy = tl_y - oy
        scv = _bilinear_sample(resp, np.array([hx], np.float32), np.array([hy], np.float32))[0]
        role = "contrib" if np.isfinite(scv) else "oob"
        parts.append(
            f"{p.cx:.1f},{p.cy:.1f},{p.cx + ox_sr + best_dx:.1f},{p.cy + oy_sr + best_dy:.1f},{role}"
        )
    diag["joint_patch_viz"] = ";".join(parts[:24])
    diag["joint_scale_profile"] = ",".join(f"{s:.3f}:{float(v):.4f}" for s, v in zip(scales, score_sc))
    diag["joint_rotation_profile"] = ",".join(
        f"{d:.2f}:{float(v):.4f}" for d, v in zip(rots_deg, score_rot)
    )

    if viz is not None:
        try:
            import base64

            ok_enc, buf = cv2.imencode(".png", viz)
            if ok_enc:
                diag["joint_heatmap_b64"] = base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception:
            pass

    def _fmt_comp(
        at: Optional[Tuple[float, float, float, float]], sc: Optional[float]
    ) -> str:
        if at is None or sc is None:
            return ""
        return f"{at[0]:.2f},{at[1]:.2f},{at[2]:.3f},{at[3]:.2f}:{sc:.4f}"

    confidence_ms = 1000.0 * (time.monotonic() - t_cf0)
    diag["joint_confidence_ms"] = f"{confidence_ms:.2f}"
    ms = 1000.0 * (time.monotonic() - t0)
    result.processing_ms = ms
    if capture_t is not None and np.isfinite(float(capture_t)):
        diag["joint_frame_age_end_ms"] = f"{1000.0 * max(0.0, time.monotonic() - float(capture_t)):.1f}"

    diag["joint_contributing_patches"] = len(heatmaps)
    diag["joint_best_score"] = f"{best_score:.4f}"
    diag["joint_second_best_score"] = f"{second:.4f}"
    diag["joint_peak_margin"] = f"{peak_margin:.4f}"
    diag["joint_peak_to_sidelobe_ratio"] = f"{psr:.3f}"
    diag["joint_dx"] = f"{best_dx:.3f}" if dx_valid else ""
    diag["joint_dy"] = f"{best_dy:.3f}" if dy_valid else ""
    diag["joint_scale"] = f"{best_scale:.4f}" if scale_valid else ""
    # Always show winning rotation (even when measurement rejected).
    diag["joint_rotation_deg"] = f"{best_rot:.3f}"
    diag["joint_dx_valid"] = int(dx_valid)
    diag["joint_dy_valid"] = int(dy_valid)
    diag["joint_scale_valid"] = int(scale_valid)
    diag["joint_rotation_valid"] = int(rotation_valid_diag)
    diag["joint_dx_confidence"] = f"{conf_dx:.3f}"
    diag["joint_dy_confidence"] = f"{conf_dy:.3f}"
    diag["joint_scale_confidence"] = f"{conf_sc:.3f}"
    diag["joint_rotation_confidence"] = f"{raw_conf_rot:.3f}"
    diag["joint_raw_dx_confidence"] = f"{raw_conf_dx:.3f}"
    diag["joint_raw_dy_confidence"] = f"{raw_conf_dy:.3f}"
    diag["joint_raw_scale_confidence"] = f"{raw_conf_sc:.3f}"
    diag["joint_raw_rotation_confidence"] = f"{raw_conf_rot:.3f}"
    diag["joint_raw_dx"] = f"{best_dx:.3f}"
    diag["joint_raw_dy"] = f"{best_dy:.3f}"
    diag["joint_raw_scale"] = f"{best_scale:.4f}"
    diag["joint_raw_rotation_deg"] = f"{best_rot:.3f}"
    diag["joint_margin_x"] = "" if margin_x is None else f"{margin_x:.4f}"
    diag["joint_margin_y"] = "" if margin_y is None else f"{margin_y:.4f}"
    diag["joint_margin_scale"] = "" if margin_scale is None else f"{margin_scale:.4f}"
    diag["joint_margin_rotation"] = "" if margin_rot is None else f"{margin_rot:.4f}"
    diag["joint_competitor_x"] = _fmt_comp(comp_x_at, comp_x_score)
    diag["joint_competitor_y"] = _fmt_comp(comp_y_at, comp_y_score)
    diag["joint_competitor_scale"] = _fmt_comp(comp_s_at, comp_s_score)
    diag["joint_competitor_rotation"] = _fmt_comp(comp_r_at, comp_r_score)
    diag["joint_dx_rejection_reason"] = dx_rej
    diag["joint_dy_rejection_reason"] = dy_rej
    diag["joint_overlap"] = f"{best_overlap:.3f}"
    diag["joint_boundary_peak"] = int(boundary_peak)
    diag["joint_rotation_boundary"] = int(rotation_boundary)
    diag["joint_translation_boundary"] = int(translation_boundary)
    diag["joint_total_ms"] = f"{ms:.2f}"
    diag["joint_rejection_reason"] = result.rejection_reason
    diag["joint_scale_rejection_reason"] = scale_rej
    diag["n_detected"] = int(n_detected)

    if np.isfinite(z_score):
        diag["joint_zero_rotation_score"] = f"{z_score:.4f}"
        diag["joint_zero_rotation_dx"] = f"{z_dx:.3f}"
        diag["joint_zero_rotation_dy"] = f"{z_dy:.3f}"
        diag["joint_zero_rotation_scale"] = f"{z_sc:.4f}"
        diag["joint_zero_rotation_margin_x"] = "" if z_mx is None else f"{z_mx:.4f}"
        diag["joint_zero_rotation_margin_y"] = "" if z_my is None else f"{z_my:.4f}"
        diag["joint_zero_rotation_margin_scale"] = "" if z_ms is None else f"{z_ms:.4f}"
        diag["joint_zero_rotation_overlap"] = f"{z_ov:.3f}"
        diag["joint_rotation_score_gain"] = f"{(best_score - z_score):.4f}"
    else:
        diag["joint_rotation_score_gain"] = ""

    result.diag = diag
    _LAST_JOINT_DIAG = diag
    return result


def joint_result_to_hit(result: JointResult, pose_cls: Any) -> Optional[Dict[str, Any]]:
    """Build a control hit from any clear axis (dx / dy / scale).

    Full xy translation is not required: ambiguous axes are zeroed with conf=0 so
    the controller leaves that channel undecided. Reference acquisition should still
    require translation_valid via _local_hit_ok.
    """
    if not result.ok:
        return None
    if not (result.dx_valid or result.dy_valid or result.scale_valid):
        return None
    pose = pose_cls(
        float(result.x),
        float(result.y),
        float(result.s if result.scale_valid else 1.0),
        0.0,
    )
    try:
        raw_s = float(result.diag.get("joint_raw_scale") or result.s)
    except (TypeError, ValueError):
        raw_s = float(result.s)
    return dict(
        x=float(result.x),
        y=float(result.y),
        s=float(result.s if result.scale_valid else 1.0),
        raw_s=float(raw_s),
        n=int(max(1, result.n)),
        method=result.method,
        coverage=float(result.coverage),
        reproj=float(result.reproj),
        conf_x=float(result.conf_x),
        conf_y=float(result.conf_y),
        conf_s=float(result.conf_s),
        conf_track=float(result.conf_track),
        H=None,
        wide=False,
        pose=pose,
        n_detected=int(result.diag.get("n_detected") or 0),
        n_tracked=int(result.n),
        fb_median=None,
        inlier_cell_fraction=0.0,
        scale_available=bool(result.scale_valid),
        translation_valid=bool(result.translation_valid),
        scale_valid=bool(result.scale_valid),
        rotation_valid=False,
        dx_valid=bool(result.dx_valid),
        dy_valid=bool(result.dy_valid),
        soft_overlap=bool(result.soft_overlap),
        joint_diag=dict(result.diag),
    )
