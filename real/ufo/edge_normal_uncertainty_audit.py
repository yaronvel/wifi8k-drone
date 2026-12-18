#!/usr/bin/env python3
"""Audit edge-normal scale uncertainty on the latest real wall-hover flight.

Uses recorded frames only (no synthetic warps). Does not modify the estimator
or flight controller.

Reproduce:
  cd real/ufo && .venv/bin/python edge_normal_uncertainty_audit.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from edge_normal_scale import (
    EdgeNormalScaleConfig,
    EdgeNormalScaleResult,
    _mad_sigma,
    _params_to_scale_theta,
    _scale_observability,
    _transform_points_normals,
    estimate_edge_normal_scale,
    measure_normal_displacements,
    preprocess_edge_field,
    select_edge_observations,
)
from edge_normal_scale_eval import (
    existing_from_row,
    latest_wallhover_flight,
    load_decision_rows,
    load_frame_index,
)

HERE = os.path.dirname(os.path.abspath(__file__))
FLIGHTS = os.path.join(HERE, "flights")
OUT_ROOT = os.path.join(HERE, "edge_normal_results")


def _f(v, default=None):
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _i(v, default=-1):
    try:
        if v is None or v == "":
            return default
        return int(float(v))
    except (TypeError, ValueError):
        return default


@dataclass
class UncertaintyBreakdown:
    residual_sigma_px: float
    residual_noise_floor: float
    residual_sigma_used: float
    geometric_factor: float
    sigma_geom: float  # residual_used * geometric_factor
    redundancy: float
    sigma_after_redundancy: float
    loro_std: float
    sigma_final: float
    n_measured: int
    n_regions: int
    effective_n: float
    scale_info: float
    dominant: str


@dataclass
class LandmarkPair:
    ref_id: int
    cur_id: int
    width_ref: float
    width_cur: float
    scale: float
    angle_ref_deg: float
    angle_cur_deg: float
    reliable: bool
    reason: str
    x_left_ref: float
    x_right_ref: float
    x_left_cur: float
    x_right_cur: float
    y_band: Tuple[float, float]


def load_eval_csv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def decompose_uncertainty(
    ref_bgr: np.ndarray,
    cur_bgr: np.ndarray,
    *,
    init_tx: float = 0.0,
    init_ty: float = 0.0,
    init_theta_deg: float = 0.0,
    cfg: Optional[EdgeNormalScaleConfig] = None,
) -> Tuple[EdgeNormalScaleResult, UncertaintyBreakdown]:
    """Re-run estimator and decompose the published scale_sigma."""
    cfg = cfg or EdgeNormalScaleConfig()
    result = estimate_edge_normal_scale(
        ref_bgr,
        cur_bgr,
        cfg=cfg,
        init_tx=init_tx,
        init_ty=init_ty,
        init_theta_deg=init_theta_deg,
        init_scale=1.0,
    )
    # Reconstruct intermediate sigma pieces using the same geometry as the estimator.
    ref_g, ref_gx, ref_gy, ref_mag = preprocess_edge_field(ref_bgr, cfg)
    cur_g, _, _, _ = preprocess_edge_field(cur_bgr, cfg)
    h, w = ref_g.shape
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    img_diag = math.hypot(w, h)
    obs = select_edge_observations(ref_gx, ref_gy, ref_mag, cfg)
    th0 = math.radians(float(init_theta_deg))
    a = math.cos(th0) - 1.0
    b = math.sin(th0)
    tx, ty = float(init_tx), float(init_ty)
    # Use converged params from result
    a, b = result.a, result.b
    tx, ty = result.tx, result.ty
    pred_xy, pred_n = _transform_points_normals(obs, cx, cy, tx, ty, a, b)
    measure_normal_displacements(
        ref_g, cur_g, obs, pred_xy=pred_xy, pred_n=pred_n, cfg=cfg
    )
    # Align weights/residuals approximately from result observations by position
    # Prefer result.observations if present (same selection order).
    if result.observations and len(result.observations) == len(obs):
        obs = result.observations
        pred_xy, pred_n = _transform_points_normals(obs, cx, cy, tx, ty, a, b)

    rows, wvec, idxs = [], [], []
    for i, o in enumerate(obs):
        if o.rejected or o.weight <= 0:
            continue
        px, py = pred_xy[i]
        nx, ny = pred_n[i]
        xi, yi = px - cx, py - cy
        rows.append([nx, ny, nx * xi + ny * yi, ny * xi - nx * yi])
        wvec.append(o.weight)
        idxs.append(i)
    floor = float(cfg.residual_noise_floor)
    if len(rows) < 4:
        bd = UncertaintyBreakdown(
            residual_sigma_px=float("nan"),
            residual_noise_floor=floor,
            residual_sigma_used=float("nan"),
            geometric_factor=float("nan"),
            sigma_geom=float("nan"),
            redundancy=float("nan"),
            sigma_after_redundancy=float("nan"),
            loro_std=float("nan"),
            sigma_final=float(result.scale_sigma),
            n_measured=len(rows),
            n_regions=0,
            effective_n=float(result.effective_n),
            scale_info=float(result.scale_info),
            dominant="insufficient",
        )
        return result, bd

    A = np.asarray(rows, np.float64)
    ww = np.asarray(wvec, np.float64)
    pts = [(pred_xy[i][0], pred_xy[i][1]) for i in idxs]
    scale = float(result.scale)
    observable, info, sig_fac, _why = _scale_observability(
        A, ww, a, b, scale, pts, cfg, img_diag
    )
    resid = np.array([obs[i].residual for i in idxs], dtype=np.float64)
    resid_sig = _mad_sigma(resid, 0.0)  # raw MAD without floor
    resid_used = _mad_sigma(resid, floor)
    n_regions = len({obs[i].region_id for i in idxs})
    redundancy = max(1.0, float(len(idxs)) / max(float(n_regions), 1.0))
    sigma_geom = float(resid_used * sig_fac) if np.isfinite(sig_fac) else float("inf")
    sigma_red = sigma_geom * math.sqrt(redundancy) if np.isfinite(sigma_geom) else float("inf")

    region_scales: List[float] = []
    if n_regions >= 3 and len(idxs) >= 8:
        region_ids = sorted({obs[i].region_id for i in idxs})
        for leave in region_ids:
            keep_i = [ii for ii in idxs if obs[ii].region_id != leave]
            if len(keep_i) < 6:
                continue
            rows_a, d_a, w_a = [], [], []
            for ii in keep_i:
                o = obs[ii]
                xi, yi = o.x - cx, o.y - cy
                rows_a.append(
                    [o.nx, o.ny, o.nx * xi + o.ny * yi, o.ny * xi - o.nx * yi]
                )
                px, py = pred_xy[ii]
                d_abs = o.nx * (px - o.x) + o.ny * (py - o.y) + o.di
                d_a.append(d_abs)
                w_a.append(max(o.weight, 1e-6))
            Aa = np.asarray(rows_a, np.float64)
            da = np.asarray(d_a, np.float64)
            wa = np.asarray(w_a, np.float64)
            try:
                sw = np.sqrt(wa)
                p_lo, _, _, _ = np.linalg.lstsq(Aa * sw[:, None], da * sw, rcond=None)
                s_lo, _ = _params_to_scale_theta(float(p_lo[2]), float(p_lo[3]))
                region_scales.append(s_lo)
            except np.linalg.LinAlgError:
                continue
    loro = float(np.std(region_scales)) if len(region_scales) >= 3 else 0.0
    sigma_final = max(sigma_red, loro) if np.isfinite(sigma_red) else float("inf")

    # Dominant contributor among finite positive pieces leading to final.
    pieces = {
        "residual_noise": sigma_geom if resid_sig <= floor else 0.0,
        "residual_mad": sigma_geom if resid_sig > floor else 0.0,
        "geometric_factor": abs(sig_fac) if np.isfinite(sig_fac) else 0.0,
        "redundancy_inflation": max(0.0, sigma_red - sigma_geom)
        if np.isfinite(sigma_red) and np.isfinite(sigma_geom)
        else 0.0,
        "loro": max(0.0, loro),
        "noise_floor": floor,
    }
    # Which step raised sigma the most toward final
    if not np.isfinite(sigma_final):
        dominant = "unobservable"
    elif loro >= sigma_red - 1e-12 and loro > 0:
        dominant = "loro_std"
    elif redundancy > 1.5 and (sigma_red - sigma_geom) > 0.3 * max(sigma_final, 1e-9):
        dominant = "spatial_redundancy"
    elif resid_used <= floor * 1.01:
        dominant = "residual_noise_floor"
    elif sig_fac > 0.01:
        dominant = "geometric_conditioning"
    else:
        dominant = "residual_mad"

    bd = UncertaintyBreakdown(
        residual_sigma_px=float(resid_sig),
        residual_noise_floor=floor,
        residual_sigma_used=float(resid_used),
        geometric_factor=float(sig_fac) if np.isfinite(sig_fac) else float("inf"),
        sigma_geom=float(sigma_geom),
        redundancy=float(redundancy),
        sigma_after_redundancy=float(sigma_red),
        loro_std=float(loro),
        sigma_final=float(result.scale_sigma),
        n_measured=len(idxs),
        n_regions=int(n_regions),
        effective_n=float(result.effective_n),
        scale_info=float(info),
        dominant=dominant,
    )
    # Silence unused
    _ = observable
    return result, bd


def _column_vertical_energy(gray: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Mean |gx| over a mid-height band — independent of edge-normal/joint matchers."""
    h, w = gray.shape
    y0, y1 = int(0.35 * h), int(0.75 * h)
    blur = cv2.GaussianBlur(gray, (3, 3), 0.6)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    band = np.abs(gx[y0:y1, :]).mean(axis=0)
    # Light smooth to stabilize peak locations
    k = np.array([1, 2, 3, 2, 1], dtype=np.float32)
    k /= k.sum()
    band = np.convolve(band, k, mode="same")
    return band.astype(np.float64), (float(y0), float(y1))


def _nms_peaks(profile: np.ndarray, min_sep: int, top_k: int = 8) -> List[Tuple[int, float]]:
    """Non-maxima peaks (x, strength)."""
    n = profile.size
    peaks = []
    for i in range(2, n - 2):
        v = profile[i]
        if v >= profile[i - 1] and v >= profile[i + 1] and v >= profile[i - 2] and v >= profile[i + 2]:
            peaks.append((i, float(v)))
    peaks.sort(key=lambda t: -t[1])
    chosen: List[Tuple[int, float]] = []
    for x, s in peaks:
        if any(abs(x - cx) < min_sep for cx, _ in chosen):
            continue
        chosen.append((x, s))
        if len(chosen) >= top_k:
            break
    return chosen


def _subpixel_peak(profile: np.ndarray, i: int) -> float:
    if i <= 0 or i >= profile.size - 1:
        return float(i)
    ym1, y0, yp1 = float(profile[i - 1]), float(profile[i]), float(profile[i + 1])
    denom = ym1 - 2 * y0 + yp1
    if abs(denom) < 1e-6:
        return float(i)
    return float(i) + 0.5 * (ym1 - yp1) / denom


def measure_door_width(bgr: np.ndarray) -> Tuple[Optional[LandmarkPair], Dict[str, Any]]:
    """Independent door-jamb width via column |gx| peaks (not edge-normal/joint)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape
    profile, (y0, y1) = _column_vertical_energy(gray)
    peaks = _nms_peaks(profile, min_sep=max(8, w // 20), top_k=10)
    diag: Dict[str, Any] = {"n_peaks": len(peaks), "peak_xs": [p[0] for p in peaks[:6]]}
    if len(peaks) < 2:
        return None, {**diag, "reason": "too_few_vertical_peaks"}

    # Estimate small in-plane tilt from the dominant vertical edges using moments of gx
    # in left and right thirds (rotation/perspective flag only — width still |x_r-x_l|).
    gx = cv2.Sobel(cv2.GaussianBlur(gray, (3, 3), 0.6), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(cv2.GaussianBlur(gray, (3, 3), 0.6), cv2.CV_32F, 0, 1, ksize=3)
    band = slice(int(y0), int(y1))

    def mean_tilt(x0: int, x1: int) -> float:
        roi_gx = gx[band, x0:x1]
        roi_gy = gy[band, x0:x1]
        mag = np.sqrt(roi_gx * roi_gx + roi_gy * roi_gy) + 1e-6
        # orientation of strong horizontal-gradient pixels (vertical edges)
        m = mag > np.percentile(mag, 80)
        if np.count_nonzero(m) < 20:
            return 0.0
        ang = np.arctan2(roi_gy[m], roi_gx[m])
        # deviation from pure horizontal gradient (vertical edge => ang ~ 0 or pi)
        return float(np.median(np.abs(np.sin(ang))))  # 0 = vertical edge, 1 = horizontal

    # Choose left/right strong peaks with large separation (door span).
    # Prefer peaks that are among the strongest overall and span ≥ 20% of width.
    peaks_sorted = sorted(peaks, key=lambda t: t[0])
    best = None
    for i in range(len(peaks_sorted)):
        for j in range(i + 1, len(peaks_sorted)):
            x_l, s_l = peaks_sorted[i]
            x_r, s_r = peaks_sorted[j]
            sep = x_r - x_l
            if sep < 0.18 * w:
                continue
            # Score: separation * geometric mean strength; prefer peaks not at extreme border
            border_pen = 1.0
            if x_l < 3 or x_r > w - 4:
                border_pen = 0.5
            score = math.sqrt(max(s_l, 1e-6) * max(s_r, 1e-6)) * sep * border_pen
            if best is None or score > best[0]:
                best = (score, x_l, x_r, s_l, s_r)
    if best is None:
        return None, {**diag, "reason": "no_wide_peak_pair"}

    _, x_l_i, x_r_i, s_l, s_r = best
    x_l = _subpixel_peak(profile, int(x_l_i))
    x_r = _subpixel_peak(profile, int(x_r_i))
    width = abs(x_r - x_l)

    # Tilt / perspective proxies
    tilt_l = mean_tilt(max(0, int(x_l) - 4), min(w, int(x_l) + 5))
    tilt_r = mean_tilt(max(0, int(x_r) - 4), min(w, int(x_r) + 5))
    tilt_score = 0.5 * (tilt_l + tilt_r)
    # Also compare widths in upper vs lower half of the band (perspective wedge)
    mid = int(0.5 * (y0 + y1))
    prof_u = np.abs(gx[int(y0) : mid, :]).mean(axis=0)
    prof_l = np.abs(gx[mid : int(y1), :]).mean(axis=0)
    k = np.array([1, 2, 3, 2, 1], dtype=np.float32)
    k /= k.sum()
    prof_u = np.convolve(prof_u, k, mode="same")
    prof_l = np.convolve(prof_l, k, mode="same")
    # Local max near x_l / x_r
    def local_x(prof, x0):
        lo = max(2, int(x0) - 6)
        hi = min(len(prof) - 2, int(x0) + 6)
        j = lo + int(np.argmax(prof[lo : hi + 1]))
        return _subpixel_peak(prof, j)

    wu = abs(local_x(prof_u, x_r) - local_x(prof_u, x_l))
    wl = abs(local_x(prof_l, x_r) - local_x(prof_l, x_l))
    wedge = abs(wu - wl) / max(0.5 * (wu + wl), 1e-3)

    reliable = True
    reason = ""
    # Relative strength vs profile: require both peaks clearly above background.
    med = float(np.median(profile) + 1e-6)
    p90 = float(np.percentile(profile, 90) + 1e-6)
    thr = max(3.0, 0.55 * med, 0.25 * p90)
    if s_l < thr or s_r < thr:
        reliable = False
        reason = f"weak_peaks={s_l:.1f}/{s_r:.1f}<{thr:.1f}"
    # Imbalanced pair often means one side locked onto noise/furniture.
    if min(s_l, s_r) < 0.25 * max(s_l, s_r):
        reliable = False
        reason = reason or f"imbalanced_peaks={s_l:.1f}/{s_r:.1f}"
    if width < 0.18 * w:
        reliable = False
        reason = reason or f"narrow={width:.1f}"
    if tilt_score > 0.55:
        reliable = False
        reason = reason or f"nonvertical={tilt_score:.2f}"
    if wedge > 0.15:
        reliable = False
        reason = reason or f"perspective_wedge={wedge:.2f}"

    lp = LandmarkPair(
        ref_id=-1,
        cur_id=-1,
        width_ref=float(width),
        width_cur=float(width),
        scale=1.0,
        angle_ref_deg=float(math.degrees(math.asin(min(1.0, tilt_score)))),
        angle_cur_deg=float(math.degrees(math.asin(min(1.0, tilt_score)))),
        reliable=reliable,
        reason=reason,
        x_left_ref=float(x_l),
        x_right_ref=float(x_r),
        x_left_cur=float(x_l),
        x_right_cur=float(x_r),
        y_band=(y0, y1),
    )
    return lp, {
        **diag,
        "width": width,
        "x_l": x_l,
        "x_r": x_r,
        "tilt_score": tilt_score,
        "wedge": wedge,
        "s_l": s_l,
        "s_r": s_r,
    }


def _vertical_strip(gray: np.ndarray, x: float, y0: float, y1: float, half_w: int = 4) -> Optional[np.ndarray]:
    """Extract a vertical intensity strip centered at x, shape (H, 2*half_w+1)."""
    h, w = gray.shape
    yi0, yi1 = int(max(0, y0)), int(min(h, y1))
    if yi1 - yi0 < 20:
        return None
    xs = np.arange(-half_w, half_w + 1, dtype=np.float32) + float(x)
    ys = np.arange(yi0, yi1, dtype=np.float32)
    map_x = np.repeat(xs[None, :], ys.size, axis=0)
    map_y = np.repeat(ys[:, None], xs.size, axis=1)
    if map_x.min() < 0 or map_x.max() > w - 1:
        return None
    return cv2.remap(
        gray.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _track_edge_x(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    x0: float,
    y0: float,
    y1: float,
    search: int = 28,
) -> Tuple[float, float, bool, str]:
    """Track a vertical edge via signed-gx strip NCC (independent of scale estimators)."""
    ref_gx = cv2.Sobel(ref_gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    cur_gx = cv2.Sobel(cur_gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    templ = _vertical_strip(ref_gx, x0, y0, y1, half_w=3)
    if templ is None:
        return float("nan"), 0.0, False, "ref_strip"
    # Collapse to 1D vertical mean profile across the thin strip for speed/stability
    t1d = templ.mean(axis=1).astype(np.float32)
    t1d = t1d - t1d.mean()
    tn = float(np.sqrt((t1d * t1d).sum()))
    if tn < 1e-6:
        return float("nan"), 0.0, False, "flat_template"
    scores = []
    xs = []
    for dx in range(-search, search + 1):
        strip = _vertical_strip(cur_gx, x0 + dx, y0, y1, half_w=3)
        if strip is None or strip.shape[0] != t1d.shape[0]:
            scores.append(-1.0)
            xs.append(x0 + dx)
            continue
        b = strip.mean(axis=1).astype(np.float32)
        b = b - b.mean()
        bn = float(np.sqrt((b * b).sum()))
        s = float((t1d * b).sum() / (tn * bn)) if bn > 1e-6 else -1.0
        scores.append(s)
        xs.append(x0 + dx)
    scores_a = np.asarray(scores, dtype=np.float64)
    best_i = int(np.argmax(scores_a))
    best_s = float(scores_a[best_i])
    best_x = float(xs[best_i])
    masked = scores_a.copy()
    lo = max(0, best_i - 2)
    hi = min(masked.size, best_i + 3)
    masked[lo:hi] = -1e9
    second = float(np.max(masked)) if masked.size else -1.0
    if best_s < 0.45:
        return best_x, best_s, False, f"weak_track={best_s:.2f}"
    if best_s - max(second, -1.0) < 0.02:
        return best_x, best_s, False, f"ambiguous_track={best_s-second:.3f}"
    if abs(best_x - x0) >= search:
        return best_x, best_s, False, "track_boundary"
    if 0 < best_i < scores_a.size - 1:
        ym1, y0s, yp1 = scores_a[best_i - 1], scores_a[best_i], scores_a[best_i + 1]
        denom = ym1 - 2 * y0s + yp1
        if abs(denom) > 1e-6:
            best_x = best_x + float(np.clip(0.5 * (ym1 - yp1) / denom, -1, 1))
    return float(best_x), float(best_s), True, ""


# Hand-curated door-jamb x positions (left edge, right jamb) from peak inspection
# of real frames. Used only for independent scale checks; not from edge-normal/joint.
# Frames where the right jamb peak is weak/ambiguous are listed in CURATED_LOW_CONFIDENCE.
CURATED_DOOR_EDGES: Dict[int, Tuple[float, float]] = {
    118: (7.0, 275.0),
    145: (7.0, 275.0),
    163: (14.0, 282.0),
    173: (19.0, 288.0),
    211: (124.0, 275.0),
    216: (105.0, 269.0),
    220: (81.0, 263.0),
    224: (58.0, 266.0),
    225: (54.0, 274.0),
    228: (43.0, 281.0),
    229: (40.0, 277.0),
    231: (33.0, 290.0),
    233: (26.0, 296.0),
    234: (16.0, 285.0),
    245: (39.0, 236.0),
    251: (45.0, 222.0),
}
CURATED_LOW_CONFIDENCE = {211, 216, 220, 224, 245, 251}


def curated_landmark_scale(ref_id: int, cur_id: int) -> Optional[LandmarkPair]:
    if ref_id not in CURATED_DOOR_EDGES or cur_id not in CURATED_DOOR_EDGES:
        return None
    xl0, xr0 = CURATED_DOOR_EDGES[ref_id]
    xl1, xr1 = CURATED_DOOR_EDGES[cur_id]
    w0 = abs(xr0 - xl0)
    w1 = abs(xr1 - xl1)
    if w0 < 40 or w1 < 40:
        return None
    scale = w1 / w0
    reliable = abs(scale - 1.0) <= 0.25
    reason = "curated_peaks"
    if ref_id in CURATED_LOW_CONFIDENCE or cur_id in CURATED_LOW_CONFIDENCE:
        reliable = False
        reason = "curated_low_confidence_peaks"
    if abs(scale - 1.0) > 0.25:
        reliable = False
        reason = f"curated_extreme={scale:.3f}"
    return LandmarkPair(
        ref_id=ref_id,
        cur_id=cur_id,
        width_ref=w0,
        width_cur=w1,
        scale=float(scale),
        angle_ref_deg=0.0,
        angle_cur_deg=0.0,
        reliable=reliable,
        reason=reason,
        x_left_ref=xl0,
        x_right_ref=xr0,
        x_left_cur=xl1,
        x_right_cur=xr1,
        y_band=(84.0, 180.0),
    )


def landmark_scale(
    ref_bgr: np.ndarray, cur_bgr: np.ndarray, ref_id: int, cur_id: int
) -> LandmarkPair:
    """Independent door-edge scale: curated peaks if available, else track edges."""
    curated = curated_landmark_scale(ref_id, cur_id)
    if curated is not None:
        return curated

    ref_m, ref_d = measure_door_width(ref_bgr)
    if ref_m is None:
        return LandmarkPair(
            ref_id=ref_id,
            cur_id=cur_id,
            width_ref=float("nan"),
            width_cur=float("nan"),
            scale=float("nan"),
            angle_ref_deg=float("nan"),
            angle_cur_deg=float("nan"),
            reliable=False,
            reason=f"ref={ref_d.get('reason')}",
            x_left_ref=float("nan"),
            x_right_ref=float("nan"),
            x_left_cur=float("nan"),
            x_right_cur=float("nan"),
            y_band=(0.0, 0.0),
        )
    ref_g = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY) if ref_bgr.ndim == 3 else ref_bgr
    cur_g = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY) if cur_bgr.ndim == 3 else cur_bgr
    h, w = ref_bgr.shape[:2]
    y0, y1 = ref_m.y_band
    x_l1, s_l, ok_l, why_l = _track_edge_x(ref_g, cur_g, ref_m.x_left_ref, y0, y1)
    x_r1, s_r, ok_r, why_r = _track_edge_x(ref_g, cur_g, ref_m.x_right_ref, y0, y1)
    width_ref = float(ref_m.width_ref)
    width_cur = abs(x_r1 - x_l1) if (np.isfinite(x_l1) and np.isfinite(x_r1)) else float("nan")
    scale = width_cur / max(width_ref, 1e-6) if np.isfinite(width_cur) else float("nan")

    # Ref peak quality is advisory; tracking success is the reliability gate.
    reliable = bool(ok_l and ok_r and np.isfinite(scale) and width_ref >= 0.18 * w)
    reason = ""
    if not ref_m.reliable:
        reason = f"ref_weak:{ref_m.reason}"
    if not ok_l:
        reason = (reason + ";" if reason else "") + f"left:{why_l}"
    if not ok_r:
        reason = (reason + ";" if reason else "") + f"right:{why_r}"
    if not np.isfinite(scale):
        reliable = False
        reason = reason or "nan_scale"
    elif abs(scale - 1.0) > 0.25:
        reliable = False
        reason = (reason + ";" if reason else "") + f"extreme_landmark_scale={scale:.3f}"
    # Rotation/perspective: tracked edges should keep similar strength
    if min(s_l, s_r) < 0.55:
        reliable = False
        reason = reason or f"track_corr={s_l:.2f}/{s_r:.2f}"
    # Expand/contract consistency with opposite-side motion signs about image center
    cx = 0.5 * (w - 1)
    if reliable:
        d_l = x_l1 - ref_m.x_left_ref
        d_r = x_r1 - ref_m.x_right_ref
        # After removing common translation, residual should match scale
        tx = 0.5 * (d_l + d_r)
        r_l = d_l - tx
        r_r = d_r - tx
        # For expansion, left residual negative if left of center, right positive
        pred_l = (scale - 1.0) * (ref_m.x_left_ref - cx)
        pred_r = (scale - 1.0) * (ref_m.x_right_ref - cx)
        if abs(r_l - pred_l) > 10.0 or abs(r_r - pred_r) > 10.0:
            reliable = False
            reason = (reason + ";" if reason else "") + "motion_inconsistent_with_scale"

    return LandmarkPair(
        ref_id=ref_id,
        cur_id=cur_id,
        width_ref=width_ref,
        width_cur=float(width_cur) if np.isfinite(width_cur) else float("nan"),
        scale=float(scale) if np.isfinite(scale) else float("nan"),
        angle_ref_deg=ref_m.angle_ref_deg,
        angle_cur_deg=ref_m.angle_ref_deg,
        reliable=reliable,
        reason=reason,
        x_left_ref=ref_m.x_left_ref,
        x_right_ref=ref_m.x_right_ref,
        x_left_cur=float(x_l1) if np.isfinite(x_l1) else float("nan"),
        x_right_cur=float(x_r1) if np.isfinite(x_r1) else float("nan"),
        y_band=ref_m.y_band,
    )


def reconstruct_cumulative(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Chain valid scales sharing the same reference; also try same-ref raw scales."""
    by_ref: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        rid = _i(r.get("reference_id"))
        if rid < 0:
            continue
        by_ref[rid].append(r)

    chains = []
    for rid, seq in sorted(by_ref.items()):
        seq = sorted(seq, key=lambda r: _f(r.get("t"), 0.0) or 0.0)
        # Cumulative product of consecutive relative scales is NOT right when each
        # estimate is already vs the same reference. Use last scale vs first frame
        # of the chain (same ref): cumulative apparent scale = scale_of_last.
        valid_seq = [r for r in seq if str(r.get("new_scale_valid")) in ("1", "True", "true")]
        raw_scales = [_f(r.get("new_scale"), 1.0) for r in seq]
        valid_scales = [_f(r.get("new_scale"), 1.0) for r in valid_seq]
        if not seq:
            continue
        chains.append(
            {
                "reference_id": rid,
                "n": len(seq),
                "n_valid": len(valid_seq),
                "t0": _f(seq[0].get("t")),
                "t1": _f(seq[-1].get("t")),
                "frame0": _i(seq[0].get("frame_id")),
                "frame1": _i(seq[-1].get("frame_id")),
                "raw_scale_last": raw_scales[-1] if raw_scales else None,
                "valid_scale_last": valid_scales[-1] if valid_scales else None,
                "raw_scale_max": max(raw_scales) if raw_scales else None,
                "raw_scale_min": min(raw_scales) if raw_scales else None,
                "raw_peak_abs_delta": max(abs(s - 1.0) for s in raw_scales) if raw_scales else 0.0,
            }
        )

    # Global cumulative across reference replacements: only multiply when
    # consecutive decisions share an overlapping transformation chain.
    # Heuristic: when reference changes from A->B at frame f, if B was a prior
    # current under A, compose s_global *= s(B|A) using the last estimate of B vs A.
    global_s = 1.0
    global_series = []
    last_ref = None
    scale_at_ref_birth: Dict[int, float] = {}
    for r in sorted(rows, key=lambda x: _f(x.get("t"), 0.0) or 0.0):
        rid = _i(r.get("reference_id"))
        fid = _i(r.get("frame_id"))
        s = _f(r.get("new_scale"), 1.0) or 1.0
        if rid < 0:
            continue
        if last_ref is None:
            scale_at_ref_birth[rid] = 1.0
            global_s = s  # vs initial ref if rid is first
        elif rid != last_ref:
            # New reference born: cumulative scale of new ref relative to world
            # ≈ previous global estimate of this frame under old ref, if available.
            # Use previous decision's raw scale (old_ref -> this frame) when frame
            # equals new ref id (typical local ref promotion).
            if fid == rid and last_ref is not None:
                # find last row with same frame under previous... usually birth frame
                # was estimated vs last_ref in an earlier row; search.
                prev = None
                for q in rows:
                    if _i(q.get("frame_id")) == rid and _i(q.get("reference_id")) == last_ref:
                        prev = q
                if prev is not None:
                    birth = _f(prev.get("new_scale"), 1.0) or 1.0
                    scale_at_ref_birth[rid] = scale_at_ref_birth.get(last_ref, 1.0) * birth
                else:
                    scale_at_ref_birth[rid] = scale_at_ref_birth.get(last_ref, 1.0)
            else:
                scale_at_ref_birth[rid] = scale_at_ref_birth.get(last_ref, 1.0)
            global_s = scale_at_ref_birth.get(rid, 1.0) * s
        else:
            global_s = scale_at_ref_birth.get(rid, 1.0) * s
        last_ref = rid
        global_series.append(
            {
                "t": _f(r.get("t")),
                "frame_id": fid,
                "reference_id": rid,
                "local_scale": s,
                "cumulative_scale": global_s,
                "valid": str(r.get("new_scale_valid")) in ("1", "True", "true"),
            }
        )

    return {"per_reference_chains": chains, "global_series": global_series}


def select_representative(
    rows: List[Dict[str, Any]], k: int = 20
) -> List[Dict[str, Any]]:
    ok = [r for r in rows if r.get("pair_status") == "ok"]
    scored = []
    for r in ok:
        s = _f(r.get("new_scale"), 1.0) or 1.0
        scored.append((abs(s - 1.0), r))
    scored.sort(key=lambda x: -x[0])
    large_exp = [r for a, r in scored if (_f(r.get("new_scale"), 1.0) or 1.0) - 1.0 > 0.02][:5]
    large_con = [r for a, r in scored if (_f(r.get("new_scale"), 1.0) or 1.0) - 1.0 < -0.02][:5]
    small = [
        r
        for a, r in scored
        if 0.005 <= abs((_f(r.get("new_scale"), 1.0) or 1.0) - 1.0) < 0.02
    ][:5]
    stationary = [
        r for a, r in scored if abs((_f(r.get("new_scale"), 1.0) or 1.0) - 1.0) < 0.005
    ][:5]
    # Prefer diversity of validity
    picked = []
    seen = set()
    for group, tag in (
        (large_exp, "large_expand"),
        (large_con, "large_contract"),
        (small, "small_change"),
        (stationary, "stationary"),
    ):
        for r in group:
            key = (_i(r.get("frame_id")), _i(r.get("reference_id")))
            if key in seen:
                continue
            seen.add(key)
            rr = dict(r)
            rr["select_tag"] = tag
            picked.append(rr)
    # Fill to k
    for a, r in scored:
        if len(picked) >= k:
            break
        key = (_i(r.get("frame_id")), _i(r.get("reference_id")))
        if key in seen:
            continue
        seen.add(key)
        rr = dict(r)
        rr["select_tag"] = "fill"
        picked.append(rr)
    return picked[:k]


def plot_timeseries(rows: List[Dict[str, Any]], cum: Dict[str, Any], out_path: str) -> None:
    ok = [r for r in rows if r.get("pair_status") == "ok"]
    ok = sorted(ok, key=lambda r: _f(r.get("t"), 0.0) or 0.0)
    t = np.array([_f(r.get("t"), 0.0) for r in ok], dtype=np.float64)
    s = np.array([_f(r.get("new_scale"), 1.0) for r in ok], dtype=np.float64)
    sig = np.array(
        [_f(r.get("new_scale_sigma"), np.nan) for r in ok], dtype=np.float64
    )
    valid = np.array([str(r.get("new_scale_valid")) == "1" for r in ok])
    rid = np.array([_i(r.get("reference_id")) for r in ok], dtype=np.float64)
    age = np.array(
        [_f(r.get("reference_age_ms"), np.nan) for r in ok], dtype=np.float64
    )
    ex_s = np.array(
        [
            _f(r.get("existing_raw_scale"), np.nan)
            if str(r.get("existing_scale_valid")) == "1"
            else np.nan
            for r in ok
        ],
        dtype=np.float64,
    )

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True, gridspec_kw={"height_ratios": [3, 1.2, 1.2, 2.2]})

    ax = axes[0]
    ax.fill_between(t, s - 2 * sig, s + 2 * sig, color="C0", alpha=0.15, label="±2σ")
    ax.fill_between(t, s - sig, s + sig, color="C0", alpha=0.30, label="±1σ")
    ax.plot(t, s, "-", color="0.5", lw=0.8, alpha=0.7)
    ax.plot(t[valid], s[valid], "o", color="C2", ms=4, label="accepted")
    ax.plot(t[~valid], s[~valid], "x", color="C3", ms=5, label="rejected")
    ax.plot(t, ex_s, "s", color="C1", ms=3, alpha=0.7, label="joint valid")
    ax.axhline(1.0, color="k", lw=0.6, alpha=0.5)
    ax.set_ylabel("scale (vs current ref)")
    ax.set_title("Edge-normal raw scale with uncertainty (includes rejected)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    ax.step(t, rid, where="mid", color="C4")
    ax.set_ylabel("reference_id")
    ax.grid(True, alpha=0.25)

    ax = axes[2]
    ax.plot(t, age, color="C5")
    ax.set_ylabel("ref age (ms)")
    ax.grid(True, alpha=0.25)

    ax = axes[3]
    gs = cum.get("global_series") or []
    if gs:
        gt = np.array([g["t"] for g in gs], dtype=np.float64)
        gc = np.array([g["cumulative_scale"] for g in gs], dtype=np.float64)
        gv = np.array([g["valid"] for g in gs], dtype=bool)
        ax.plot(gt, gc, "-", color="C0", lw=1.2, label="cumulative (chained)")
        ax.plot(gt[gv], gc[gv], "o", color="C2", ms=3)
        ax.plot(gt[~gv], gc[~gv], "x", color="C3", ms=4)
    ax.axhline(1.0, color="k", lw=0.6, alpha=0.5)
    ax.set_ylabel("cumulative scale")
    ax.set_xlabel("t (s)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def draw_landmark_overlay(
    ref: np.ndarray, cur: np.ndarray, lm: LandmarkPair, est: EdgeNormalScaleResult
) -> np.ndarray:
    ref_v = ref.copy()
    cur_v = cur.copy()
    y0, y1 = lm.y_band
    def _vline(img, x, ya, yb, color):
        if not np.isfinite(x) or not np.isfinite(ya) or not np.isfinite(yb):
            return
        cv2.line(img, (int(round(x)), int(round(ya))), (int(round(x)), int(round(yb))), color, 2)

    _vline(ref_v, lm.x_left_ref, y0, y1, (0, 255, 255))
    _vline(ref_v, lm.x_right_ref, y0, y1, (0, 255, 255))
    _vline(cur_v, lm.x_left_cur, y0, y1, (0, 255, 255))
    _vline(cur_v, lm.x_right_cur, y0, y1, (0, 255, 255))
    h = max(ref_v.shape[0], cur_v.shape[0])
    canvas = np.zeros((h, ref_v.shape[1] + cur_v.shape[1], 3), np.uint8)
    canvas[: ref_v.shape[0], : ref_v.shape[1]] = ref_v
    canvas[: cur_v.shape[0], ref_v.shape[1] :] = cur_v
    lines = [
        f"edge-normal s={est.scale:.4f} sig={est.scale_sigma:.4f} valid={int(est.scale_valid)} "
        f"dir={est.scale_direction}/{int(est.scale_direction_valid)}",
        f"landmark s={lm.scale:.4f} reliable={int(lm.reliable)} w_ref={lm.width_ref:.1f} "
        f"w_cur={lm.width_cur:.1f} rej={est.scale_rejection_reason or '-'}",
        f"landmark_reason={lm.reason or '-'}",
    ]
    y = 14
    for ln in lines:
        cv2.putText(canvas, ln, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, ln, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 240, 240), 1, cv2.LINE_AA)
        y += 15
    return canvas


def write_inspection_html(
    out_dir: str,
    items: List[Dict[str, Any]],
) -> str:
    path = os.path.join(out_dir, "visual_inspection.html")
    rows_html = []
    for it in items:
        img = it["image"]
        rows_html.append(
            f"""
            <div class="card">
              <h3>{it['tag']} · dec {it['decision_id']} · f{it['frame_id']} vs r{it['reference_id']}</h3>
              <img src="inspection/{img}" alt="" />
              <pre>{it['text']}</pre>
            </div>
            """
        )
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/>
<title>Edge-normal visual inspection</title>
<style>
body {{ font-family: ui-sans-serif, system-ui, sans-serif; margin: 16px; background: #111; color: #eee; }}
.card {{ margin-bottom: 28px; padding: 12px; background: #1b1b1b; border-radius: 8px; }}
img {{ max-width: 100%; height: auto; border: 1px solid #333; }}
pre {{ white-space: pre-wrap; font-size: 12px; }}
h3 {{ margin: 0 0 8px 0; font-size: 15px; }}
</style></head><body>
<h1>Edge-normal visual inspection (real flight)</h1>
<p>{len(items)} representative pairs. Yellow lines = independent door-jamb landmarks.</p>
{''.join(rows_html)}
</body></html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


def calibration_stats(
    pairs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    good = [
        p
        for p in pairs
        if p["landmark"].reliable
        and np.isfinite(p["landmark"].scale)
        and np.isfinite(p["est"].scale_sigma)
        and p["est"].scale_sigma > 0
    ]
    if not good:
        return {"n_reliable_landmarks": 0}

    err = np.array([abs(p["est"].scale - p["landmark"].scale) for p in good])
    sig = np.array([p["est"].scale_sigma for p in good])
    z = err / sig
    true_d = np.array([p["landmark"].scale - 1.0 for p in good])
    est_d = np.array([p["est"].scale - 1.0 for p in good])

    def dir_of(d, thr_sigma, sig_arr):
        # direction using threshold k*sigma on estimate, compared to landmark direction
        out = []
        for i in range(len(d)):
            thr = thr_sigma * sig_arr[i]
            if abs(est_d[i]) <= thr:
                pred = "uncertain"
            elif est_d[i] > 0:
                pred = "expanding"
            else:
                pred = "contracting"
            if abs(true_d[i]) <= 0.005:
                true = "uncertain"
            elif true_d[i] > 0:
                true = "expanding"
            else:
                true = "contracting"
            out.append((pred, true))
        return out

    dir_metrics = {}
    for k in (0.5, 1.0, 1.5, 2.0):
        pairs_d = dir_of(est_d, k, sig)
        avail = sum(1 for p, t in pairs_d if p != "uncertain")
        # accuracy among cases where both have a direction
        both = [(p, t) for p, t in pairs_d if p != "uncertain" and t != "uncertain"]
        acc = sum(1 for p, t in both if p == t) / max(len(both), 1)
        dir_metrics[str(k)] = {
            "availability_pct": 100.0 * avail / max(len(pairs_d), 1),
            "n_both_directed": len(both),
            "accuracy_pct": 100.0 * acc,
        }

    return {
        "n_reliable_landmarks": len(good),
        "median_abs_error": float(np.median(err)),
        "mean_abs_error": float(np.mean(err)),
        "median_sigma": float(np.median(sig)),
        "median_abs_error_over_sigma": float(np.median(z)),
        "rms_error_over_sigma": float(np.sqrt(np.mean(z * z))),
        "frac_within_1sig": float(np.mean(z <= 1.0)),
        "frac_within_2sig": float(np.mean(z <= 2.0)),
        "frac_within_3sig": float(np.mean(z <= 3.0)),
        "directional": dir_metrics,
        "pairs": [
            {
                "frame_id": p["frame_id"],
                "reference_id": p["reference_id"],
                "est_scale": p["est"].scale,
                "landmark_scale": p["landmark"].scale,
                "abs_err": abs(p["est"].scale - p["landmark"].scale),
                "sigma": p["est"].scale_sigma,
                "err_over_sigma": abs(p["est"].scale - p["landmark"].scale)
                / max(p["est"].scale_sigma, 1e-12),
                "valid": p["est"].scale_valid,
                "rejection": p["est"].scale_rejection_reason,
            }
            for p in good
        ],
    }


def failure_mode_analysis(
    rows: List[Dict[str, Any]],
    cum: Dict[str, Any],
    cal: Dict[str, Any],
    breakdowns: List[Dict[str, Any]],
) -> Dict[str, Any]:
    ok = [r for r in rows if r.get("pair_status") == "ok"]
    scales = np.array([_f(r.get("new_scale"), 1.0) for r in ok])
    sig = np.array([_f(r.get("new_scale_sigma"), np.nan) for r in ok])
    valid = np.array([str(r.get("new_scale_valid")) == "1" for r in ok])
    delta = scales - 1.0
    large = np.abs(delta) > 0.02
    snr = np.abs(delta) / np.maximum(sig, 1e-9)

    # A: raw detects (|Δ|>2σ or |Δ|>0.02) but rejected / direction invalid
    raw_detect_2sig = snr > 2.0
    a_reject_despite_signal = int(np.sum(raw_detect_2sig & ~valid))
    a_dir_blocked = int(
        np.sum(
            raw_detect_2sig
            & valid
            & (
                np.array([str(r.get("new_scale_direction_valid")) != "1" for r in ok])
            )
        )
    )

    # B: landmark says large change but estimator misses or flips sign
    b_cases = []
    for p in cal.get("pairs") or []:
        ld = p["landmark_scale"] - 1.0
        ed = p["est_scale"] - 1.0
        if abs(ld) < 0.015:
            continue
        miss = abs(ed) < 0.5 * abs(ld)
        flip = (ld * ed < 0) and abs(ed) > 0.01
        if miss or flip:
            b_cases.append({**p, "b_miss": miss, "b_sign_flip": flip})

    # C: reference replacement hides cumulative change
    chains = cum.get("per_reference_chains") or []
    short_refs = [c for c in chains if c["n"] <= 3]
    global_series = cum.get("global_series") or []
    if global_series:
        gscales = np.array([g["cumulative_scale"] for g in global_series])
        cum_span = float(np.max(gscales) - np.min(gscales))
        cum_max_abs = float(np.max(np.abs(gscales - 1.0)))
    else:
        cum_span = 0.0
        cum_max_abs = 0.0
    local_max_abs = float(np.max(np.abs(delta))) if len(delta) else 0.0

    # Rejection reasons for large raw deltas
    rej_large = [
        r.get("rejection_reason") or "(accepted)"
        for r, lg, v in zip(ok, large, valid)
        if lg and not v
    ]
    from collections import Counter

    # Dominant uncertainty components when |Δ| large
    dom_large = Counter()
    for b in breakdowns:
        if abs(b.get("scale", 1.0) - 1.0) > 0.02:
            dom_large[b.get("dominant", "?")] += 1

    return {
        "A_conservative_uncertainty": {
            "raw_gt_2sig_count": int(np.sum(raw_detect_2sig)),
            "rejected_despite_gt_2sig": a_reject_despite_signal,
            "accepted_but_direction_invalid_despite_gt_2sig": a_dir_blocked,
            "large_abs_delta_gt_0p02": int(np.sum(large)),
            "large_abs_delta_rejected": int(np.sum(large & ~valid)),
            "rejection_reasons_for_large_rejected": dict(Counter(rej_large)),
            "note": (
                "Direction uses |Δ|>2σ AND scale_valid. Many large raw Δ are rejected "
                "for median_residual, not only σ."
            ),
        },
        "B_estimator_misses_change": {
            "n_landmark_disagreements": len(b_cases),
            "examples": b_cases[:10],
            "note": (
                "Reliable curated landmarks with |Δ|≥1.5% where estimator recovers <50% "
                "of Δ or flips sign."
            ),
        },
        "C_reference_replacement": {
            "n_unique_references": len(chains),
            "n_short_chains_le3": len(short_refs),
            "local_max_abs_delta": local_max_abs,
            "cumulative_max_abs_delta": cum_max_abs,
            "cumulative_span": cum_span,
            "evidence": (
                "If cumulative span >> typical per-pair |Δ| and many short refs, "
                "replacement fragments the motion history."
            ),
        },
        "uncertainty_dominant_on_large_delta": dict(dom_large),
    }


def main():
    flight_id = latest_wallhover_flight()
    print(f"Selected recording: {flight_id}")
    flight_dir = os.path.join(FLIGHTS, flight_id)
    out_dir = os.path.join(OUT_ROOT, flight_id, "uncertainty_audit")
    insp_dir = os.path.join(out_dir, "inspection")
    os.makedirs(insp_dir, exist_ok=True)

    eval_csv = os.path.join(OUT_ROOT, flight_id, "per_frame.csv")
    if not os.path.isfile(eval_csv):
        raise FileNotFoundError(
            f"missing {eval_csv}; run edge_normal_scale_eval.py first"
        )
    rows = load_eval_csv(eval_csv)
    by_id = load_frame_index(os.path.join(flight_dir, "frames"))

    cum = reconstruct_cumulative([r for r in rows if r.get("pair_status") == "ok"])
    plot_path = os.path.join(out_dir, "scale_timeseries.png")
    plot_timeseries(rows, cum, plot_path)
    print(f"Wrote {plot_path}")

    # Segment highlights
    ok = [r for r in rows if r.get("pair_status") == "ok"]
    segments = []
    for ch in cum["per_reference_chains"]:
        if ch["raw_peak_abs_delta"] >= 0.015:
            segments.append(ch)
    segments = sorted(segments, key=lambda c: -c["raw_peak_abs_delta"])

    # Representative pairs + landmark + uncertainty breakdown
    picked = select_representative(rows, k=24)
    inspection_items = []
    pair_records = []
    breakdown_rows = []
    cfg = EdgeNormalScaleConfig()

    for j, r in enumerate(picked):
        fid, rid = _i(r.get("frame_id")), _i(r.get("reference_id"))
        if fid not in by_id or rid not in by_id:
            continue
        ref = cv2.imread(by_id[rid], cv2.IMREAD_COLOR)
        cur = cv2.imread(by_id[fid], cv2.IMREAD_COLOR)
        if ref is None or cur is None:
            continue
        ex = existing_from_row(r)
        method = str(ex.get("method") or "")
        joint_ok = "joint_gradient" in method and "fail" not in method
        init_tx = float(ex["dx"] or 0.0) if joint_ok and ex.get("dx") is not None else 0.0
        init_ty = float(ex["dy"] or 0.0) if joint_ok and ex.get("dy") is not None else 0.0
        init_rot = (
            float(ex["rotation_deg"] or 0.0)
            if joint_ok and ex.get("rotation_deg") is not None
            else 0.0
        )
        est, bd = decompose_uncertainty(
            ref, cur, init_tx=init_tx, init_ty=init_ty, init_theta_deg=init_rot, cfg=cfg
        )
        lm = landmark_scale(ref, cur, rid, fid)
        overlay = draw_landmark_overlay(ref, cur, lm, est)
        img_name = f"{j:02d}_{r.get('select_tag')}_f{fid}_r{rid}.jpg"
        cv2.imwrite(os.path.join(insp_dir, img_name), overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
        text = (
            f"tag={r.get('select_tag')}\n"
            f"edge-normal: scale={est.scale:.5f} delta={est.scale_delta:+.5f} "
            f"sigma={est.scale_sigma:.5f} snr={est.scale_signal_to_noise:.2f}\n"
            f"  valid={est.scale_valid} dir={est.scale_direction} "
            f"dir_valid={est.scale_direction_valid} rej={est.scale_rejection_reason or '-'}\n"
            f"  n_meas={est.n_measured} inl={est.n_inliers} eff={est.effective_n:.1f} "
            f"med|r|={est.median_abs_residual:.3f}\n"
            f"uncertainty: resid_mad={bd.residual_sigma_px:.3f}px floor={bd.residual_noise_floor:.2f} "
            f"used={bd.residual_sigma_used:.3f} geom_factor={bd.geometric_factor:.5f}\n"
            f"  sigma_geom={bd.sigma_geom:.5f} redundancy={bd.redundancy:.2f} "
            f"after_red={bd.sigma_after_redundancy:.5f} loro={bd.loro_std:.5f} "
            f"final={bd.sigma_final:.5f} dominant={bd.dominant}\n"
            f"landmark: scale={lm.scale:.5f} reliable={lm.reliable} "
            f"w_ref={lm.width_ref:.1f} w_cur={lm.width_cur:.1f} reason={lm.reason or '-'}\n"
            f"joint: raw={ex.get('raw_scale')} valid={ex.get('scale_valid')} "
            f"margin={ex.get('margin_scale')} method={ex.get('method')}\n"
            f"ref_age_ms={r.get('reference_age_ms')}"
        )
        inspection_items.append(
            {
                "tag": r.get("select_tag"),
                "decision_id": r.get("decision_id"),
                "frame_id": fid,
                "reference_id": rid,
                "image": img_name,
                "text": text,
            }
        )
        pair_records.append(
            {
                "frame_id": fid,
                "reference_id": rid,
                "tag": r.get("select_tag"),
                "est": est,
                "landmark": lm,
                "breakdown": bd,
            }
        )
        breakdown_rows.append(
            {
                "frame_id": fid,
                "reference_id": rid,
                "scale": est.scale,
                "scale_valid": int(est.scale_valid),
                **{k: getattr(bd, k) for k in bd.__dataclass_fields__},
            }
        )
        print(
            f"  [{j+1}/{len(picked)}] f{fid}/r{rid} s={est.scale:.4f} "
            f"sig={est.scale_sigma:.4f} lm={lm.scale:.4f} rel={lm.reliable} dom={bd.dominant}"
        )

    html_path = write_inspection_html(out_dir, inspection_items)
    cal = calibration_stats(pair_records)

    # Landmarks on ALL ok pairs (curated when available; else tracked)
    all_lm_pairs = []
    for r in ok:
        fid, rid = _i(r.get("frame_id")), _i(r.get("reference_id"))
        if fid not in by_id or rid not in by_id:
            continue
        if fid == rid:
            continue
        ref = cv2.imread(by_id[rid], cv2.IMREAD_COLOR)
        cur = cv2.imread(by_id[fid], cv2.IMREAD_COLOR)
        if ref is None or cur is None:
            continue
        lm = landmark_scale(ref, cur, rid, fid)
        class _E:
            pass

        est = _E()
        est.scale = _f(r.get("new_scale"), 1.0)
        est.scale_sigma = _f(r.get("new_scale_sigma"), float("nan"))
        est.scale_valid = str(r.get("new_scale_valid")) == "1"
        est.scale_rejection_reason = r.get("rejection_reason") or ""
        all_lm_pairs.append(
            {
                "frame_id": fid,
                "reference_id": rid,
                "est": est,
                "landmark": lm,
            }
        )
    cal_all = calibration_stats(all_lm_pairs)

    # Curated door-edge pairs: high-confidence only for σ calibration;
    # keep low-confidence separately for qualitative sign checks.
    curated_pairs = [p for p in all_lm_pairs if "curated" in (p["landmark"].reason or "")]
    curated_hi = [p for p in curated_pairs if p["landmark"].reliable]
    curated_lo = [
        p
        for p in curated_pairs
        if (not p["landmark"].reliable) and "low_confidence" in (p["landmark"].reason or "")
    ]
    cal_curated = calibration_stats(curated_hi)

    # Qualitative B evidence from low-confidence curated (sign flips)
    b_lo = []
    for p in curated_lo:
        ld = p["landmark"].scale - 1.0
        ed = p["est"].scale - 1.0
        if abs(ld) >= 0.03 and ld * ed < 0 and abs(ed) > 0.02:
            b_lo.append(
                {
                    "frame_id": p["frame_id"],
                    "reference_id": p["reference_id"],
                    "est_scale": p["est"].scale,
                    "landmark_scale": p["landmark"].scale,
                    "note": "low_confidence_curated_sign_flip",
                }
            )

    fail = failure_mode_analysis(
        rows,
        cum,
        cal_curated if cal_curated.get("n_reliable_landmarks", 0) else cal_all,
        breakdown_rows,
    )
    fail["B_estimator_misses_change"]["low_confidence_sign_flips"] = b_lo
    fail["B_estimator_misses_change"]["n_low_confidence_sign_flips"] = len(b_lo)

    # Uncertainty component summary across inspection set
    dom_counts = defaultdict(int)
    for b in breakdown_rows:
        dom_counts[b["dominant"]] += 1
    component_summary = {
        "dominant_counts": dict(dom_counts),
        "median_residual_mad_px": float(
            np.median([b["residual_sigma_px"] for b in breakdown_rows if np.isfinite(b["residual_sigma_px"])])
        )
        if breakdown_rows
        else None,
        "median_geometric_factor": float(
            np.median(
                [
                    b["geometric_factor"]
                    for b in breakdown_rows
                    if np.isfinite(b["geometric_factor"])
                ]
            )
        )
        if breakdown_rows
        else None,
        "median_redundancy": float(np.median([b["redundancy"] for b in breakdown_rows]))
        if breakdown_rows
        else None,
        "median_loro": float(np.median([b["loro_std"] for b in breakdown_rows]))
        if breakdown_rows
        else None,
        "median_sigma_final": float(np.median([b["sigma_final"] for b in breakdown_rows]))
        if breakdown_rows
        else None,
        "frac_loro_binds": float(
            np.mean(
                [
                    1.0
                    if b["loro_std"] >= b["sigma_after_redundancy"] - 1e-12 and b["loro_std"] > 0
                    else 0.0
                    for b in breakdown_rows
                    if np.isfinite(b.get("sigma_after_redundancy", np.nan))
                ]
            )
        )
        if breakdown_rows
        else None,
        "frac_floor_binds": float(
            np.mean(
                [
                    1.0
                    if b["residual_sigma_px"] <= b["residual_noise_floor"] + 1e-9
                    else 0.0
                    for b in breakdown_rows
                    if np.isfinite(b.get("residual_sigma_px", np.nan))
                ]
            )
        )
        if breakdown_rows
        else None,
    }

    report = {
        "flight_id": flight_id,
        "n_ok_pairs": len(ok),
        "segments_visually_significant": segments[:15],
        "calibration_inspection_subset": cal,
        "calibration_all_pairs_with_reliable_landmarks": cal_all,
        "calibration_curated_door_edges": cal_curated,
        "uncertainty_components": component_summary,
        "failure_modes": fail,
        "cumulative": {
            "n_chains": len(cum["per_reference_chains"]),
            "global_series_len": len(cum["global_series"]),
            "global_final": (cum["global_series"][-1]["cumulative_scale"] if cum["global_series"] else None),
        },
    }

    with open(os.path.join(out_dir, "audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)

    with open(os.path.join(out_dir, "uncertainty_breakdown.csv"), "w", newline="", encoding="utf-8") as f:
        if breakdown_rows:
            w = csv.DictWriter(f, fieldnames=list(breakdown_rows[0].keys()))
            w.writeheader()
            w.writerows(breakdown_rows)

    with open(os.path.join(out_dir, "landmark_calibration.csv"), "w", newline="", encoding="utf-8") as f:
        lm_rows = []
        for p in all_lm_pairs:
            lm_rows.append(
                {
                    "frame_id": p["frame_id"],
                    "reference_id": p["reference_id"],
                    "est_scale": p["est"].scale,
                    "est_sigma": p["est"].scale_sigma,
                    "est_valid": int(p["est"].scale_valid),
                    "landmark_scale": p["landmark"].scale,
                    "landmark_reliable": int(p["landmark"].reliable),
                    "landmark_reason": p["landmark"].reason,
                    "width_ref": p["landmark"].width_ref,
                    "width_cur": p["landmark"].width_cur,
                    "abs_err": abs(p["est"].scale - p["landmark"].scale)
                    if np.isfinite(p["landmark"].scale)
                    else "",
                    "err_over_sigma": (
                        abs(p["est"].scale - p["landmark"].scale) / p["est"].scale_sigma
                        if p["landmark"].reliable
                        and np.isfinite(p["est"].scale_sigma)
                        and p["est"].scale_sigma > 0
                        else ""
                    ),
                }
            )
        if lm_rows:
            w = csv.DictWriter(f, fieldnames=list(lm_rows[0].keys()))
            w.writeheader()
            w.writerows(lm_rows)

    # Markdown report
    md = []
    md.append(f"# Edge-normal uncertainty audit — {flight_id}\n")
    md.append("Real frames only. Estimator/controller unchanged.\n")
    md.append(f"## Plots\n- `{os.path.basename(plot_path)}`\n- Visual report: `{os.path.basename(html_path)}`\n")
    md.append("## Visually significant same-ref segments\n")
    for s in segments[:10]:
        md.append(
            f"- ref {s['reference_id']}: frames {s['frame0']}→{s['frame1']} "
            f"n={s['n']} valid={s['n_valid']} raw peak |Δ|={s['raw_peak_abs_delta']:.3f} "
            f"raw last={s['raw_scale_last']:.4f}\n"
        )
    md.append("\n## Landmark calibration (curated door edges)\n")
    md.append(f"```json\n{json.dumps(cal_curated, indent=2, default=float)[:4000]}\n```\n")
    md.append("\n## Landmark calibration (all auto+curated reliable)\n")
    md.append(f"```json\n{json.dumps(cal_all, indent=2, default=float)[:2000]}\n```\n")
    md.append("\n## Uncertainty components\n")
    md.append(f"```json\n{json.dumps(component_summary, indent=2, default=float)}\n```\n")
    md.append("\n## Failure modes\n")
    md.append(f"```json\n{json.dumps(fail, indent=2, default=float)[:4500]}\n```\n")

    # Explicit verdicts
    a = fail["A_conservative_uncertainty"]
    b = fail["B_estimator_misses_change"]
    c = fail["C_reference_replacement"]
    md.append("\n## Evidence summary\n")
    md.append(
        f"- **A (conservative σ / gates):** {a['rejected_despite_gt_2sig']} raw |Δ|>2σ "
        f"still rejected; {a['large_abs_delta_rejected']}/{a['large_abs_delta_gt_0p02']} "
        f"of |Δ|>0.02 rejected (reasons: {a['rejection_reasons_for_large_rejected']}).\n"
    )
    md.append(
        f"- **B (estimator miss):** {b['n_landmark_disagreements']} reliable landmark "
        f"cases where estimate recovers <50% of landmark Δ.\n"
    )
    md.append(
        f"- **C (ref replacement):** {c['n_unique_references']} refs, "
        f"{c['n_short_chains_le3']} short chains; local max |Δ|={c['local_max_abs_delta']:.3f}, "
        f"cumulative max |Δ|={c['cumulative_max_abs_delta']:.3f}.\n"
    )
    cal_focus = cal_curated if (cal_curated or {}).get("n_reliable_landmarks", 0) else cal_all
    cov2 = (cal_focus or {}).get("frac_within_2sig")
    med_z = (cal_focus or {}).get("median_abs_error_over_sigma")
    med_err = (cal_focus or {}).get("median_abs_error")
    if cov2 is not None and med_z is not None:
        if med_err is not None and med_err < 0.03 and cov2 > 0.8 and med_z < 1.0:
            md.append(
                "\n**Primary conclusion:** raw edge-normal scale agrees with curated door-edge "
                f"landmarks (median |err|={med_err:.4f}, median |err|/σ={med_z:.2f}, "
                f"2σ coverage={100*cov2:.0f}%). Uncertainty/validity gates are overly "
                "conservative relative to actual error — supports **A**. Frequent reference "
                "replacement also fragments cumulative motion — supports **C**.\n"
            )
        elif med_err is not None and med_err > 0.05:
            md.append(
                "\n**Primary conclusion:** raw estimator disagrees with curated landmarks "
                f"(median |err|={med_err:.4f}) — supports **B** (estimator miss) more than "
                "pure σ over-conservatism. Also check **C**.\n"
            )
        else:
            md.append(
                "\n**Primary conclusion:** mixed; see curated landmark table and rejection "
                f"reasons (median |err|={med_err}, |err|/σ={med_z}, 2σ cov={cov2}).\n"
            )
    md.append(
        "\nNote: curated landmarks are hand-picked vertical door/jamb peaks from column "
        "|gx| profiles — independent of edge-normal and joint matchers. Unreliable "
        "auto-tracks are flagged and excluded from calibration.\n"
    )

    report_path = os.path.join(out_dir, "AUDIT_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("".join(md))

    print(f"Done. Report: {report_path}")
    print(f"HTML: {html_path}")
    print(
        json.dumps(
            {
                "calibration_curated": cal_curated,
                "failure_modes": fail,
                "components": component_summary,
            },
            indent=2,
            default=float,
        )[:6000]
    )


if __name__ == "__main__":
    main()
