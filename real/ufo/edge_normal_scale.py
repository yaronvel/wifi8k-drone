"""Edge-normal optical-flow scale estimator (similarity around image center).

Independent of the joint-gradient matcher. Estimates continuous scale from
1D normal displacements along strong edges via linear similarity parameters:

  ui = tx + a * xi - b * yi
  vi = ty + a * yi + b * xi
  scale = sqrt((1+a)^2 + b^2)

Does not modify flight control.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class EdgeNormalScaleConfig:
    gaussian_sigma: float = 0.8
    max_observations: int = 150
    min_separation_px: float = 6.0
    grid_cols: int = 8
    grid_rows: int = 6
    grad_percentile: float = 70.0
    min_grad_abs: float = 8.0
    profile_length: int = 15
    tangential_width: int = 5
    search_radius: int = 12
    min_correlation: float = 0.35
    min_peak_margin: float = 0.04
    max_refine_iters: int = 4
    max_irls_iters: int = 5
    huber_delta_k: float = 1.5
    residual_noise_floor: float = 0.35
    min_inliers: int = 12
    min_effective_n: float = 8.0
    min_spatial_baseline_frac: float = 0.18
    min_scale_info: float = 25.0
    scale_deadband: float = 0.005
    max_scale: float = 1.25
    min_scale: float = 0.80
    border: int = 4
    # Direction-only policy (independent of scale_valid magnitude acceptance).
    # Calibrated on 20261217-004034-wallhover: residual≤3, ≥2σ, spatial veto.
    direction_require_scale_valid: bool = False
    direction_max_median_residual: float = 3.0
    direction_min_significance: float = 2.0
    direction_max_sigma: float = 0.05
    direction_min_inliers: int = 12
    direction_spatial_veto: bool = True


@dataclass
class EdgeObservation:
    x: float
    y: float
    nx: float
    ny: float
    grad_mag: float
    coherence: float
    region_id: int
    di: float = 0.0
    corr: float = 0.0
    corr2: float = 0.0
    peak_margin: float = 0.0
    peak_curvature: float = 0.0
    confidence: float = 0.0
    weight: float = 0.0
    residual: float = 0.0
    on_boundary: bool = False
    rejected: bool = False
    reject_reason: str = ""


@dataclass
class EdgeNormalScaleResult:
    ok: bool = False
    scale: float = 1.0
    scale_delta: float = 0.0
    scale_sigma: float = float("inf")
    scale_observable: bool = False
    scale_valid: bool = False
    scale_direction: str = "uncertain"
    scale_direction_valid: bool = False
    scale_signal_to_noise: float = 0.0
    scale_rejection_reason: str = ""
    tx: float = 0.0
    ty: float = 0.0
    theta_deg: float = 0.0
    a: float = 0.0
    b: float = 0.0
    n_obs: int = 0
    n_measured: int = 0
    n_inliers: int = 0
    effective_n: float = 0.0
    median_abs_residual: float = float("nan")
    rms_residual: float = float("nan")
    spatial_coverage: float = 0.0
    orientation_entropy: float = 0.0
    condition_number: float = float("inf")
    scale_info: float = 0.0
    processing_ms: float = 0.0
    observations: List[EdgeObservation] = field(default_factory=list)
    diag: Dict[str, Any] = field(default_factory=dict)


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img is None:
        raise ValueError("image is None")
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] >= 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"unsupported image shape {getattr(img, 'shape', None)}")


def preprocess_edge_field(
    gray: np.ndarray, cfg: EdgeNormalScaleConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """-> smooth, gx, gy, mag (float32)."""
    g = _to_gray(gray).astype(np.float32)
    if cfg.gaussian_sigma > 0:
        k = max(3, int(round(cfg.gaussian_sigma * 6)) | 1)
        g = cv2.GaussianBlur(g, (k, k), float(cfg.gaussian_sigma))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return g, gx, gy, mag


def _nms_edge_mask(mag: np.ndarray, gx: np.ndarray, gy: np.ndarray, thr: float) -> np.ndarray:
    """Simple 3-point NMS along gradient direction."""
    h, w = mag.shape
    ang = np.arctan2(gy, gx)
    # Quantize to 4 directions
    q = ((np.round(ang / (np.pi / 4)) % 4 + 4) % 4).astype(np.int32)
    # neighbors along gradient
    shifts = {
        0: ((0, 1), (0, -1)),  # E-W
        1: ((-1, 1), (1, -1)),  # NE-SW
        2: ((-1, 0), (1, 0)),  # N-S
        3: ((-1, -1), (1, 1)),  # NW-SE
    }
    keep = mag >= thr
    out = np.zeros_like(mag, dtype=bool)
    yy, xx = np.mgrid[1 : h - 1, 1 : w - 1]
    for qi, ((dy1, dx1), (dy2, dx2)) in shifts.items():
        m = keep[1:-1, 1:-1] & (q[1:-1, 1:-1] == qi)
        if not np.any(m):
            continue
        c = mag[1:-1, 1:-1]
        n1 = mag[1 + dy1 : h - 1 + dy1, 1 + dx1 : w - 1 + dx1]
        n2 = mag[1 + dy2 : h - 1 + dy2, 1 + dx2 : w - 1 + dx2]
        ok = m & (c >= n1) & (c >= n2)
        out[1:-1, 1:-1] |= ok
    return out


def select_edge_observations(
    gx: np.ndarray,
    gy: np.ndarray,
    mag: np.ndarray,
    cfg: EdgeNormalScaleConfig,
) -> List[EdgeObservation]:
    h, w = mag.shape
    border = int(cfg.border)
    valid = np.zeros_like(mag, dtype=bool)
    valid[border : h - border, border : w - border] = True
    vals = mag[valid]
    if vals.size < 50:
        return []
    thr = max(float(cfg.min_grad_abs), float(np.percentile(vals, cfg.grad_percentile)))
    nms = _nms_edge_mask(mag, gx, gy, thr) & valid
    ys, xs = np.where(nms)
    if ys.size == 0:
        return []
    strengths = mag[ys, xs]
    order = np.argsort(-strengths)
    xs, ys, strengths = xs[order], ys[order], strengths[order]

    # Local orientation coherence in 5x5
    gx2 = gx * gx
    gy2 = gy * gy
    gxy = gx * gy
    k = np.ones((5, 5), np.float32)
    sxx = cv2.filter2D(gx2, -1, k)
    syy = cv2.filter2D(gy2, -1, k)
    sxy = cv2.filter2D(gxy, -1, k)
    # coherence = (l1-l2)/(l1+l2)
    tmp = np.sqrt(np.maximum((sxx - syy) ** 2 + 4 * sxy * sxy, 0))
    l1 = 0.5 * (sxx + syy + tmp)
    l2 = 0.5 * (sxx + syy - tmp)
    coh = np.where((l1 + l2) > 1e-6, (l1 - l2) / (l1 + l2 + 1e-6), 0.0)

    cell_h = max(1, h // cfg.grid_rows)
    cell_w = max(1, w // cfg.grid_cols)
    per_cell = max(2, int(math.ceil(cfg.max_observations / float(cfg.grid_cols * cfg.grid_rows))))
    cell_counts = np.zeros((cfg.grid_rows, cfg.grid_cols), dtype=np.int32)
    chosen: List[EdgeObservation] = []
    chosen_xy: List[Tuple[float, float]] = []
    sep2 = float(cfg.min_separation_px) ** 2

    # Orientation bins for diversity pressure
    orient_bins = np.zeros(6, dtype=np.int32)
    max_per_orient = max(8, cfg.max_observations // 3)

    for x, y, s in zip(xs.tolist(), ys.tolist(), strengths.tolist()):
        if len(chosen) >= cfg.max_observations:
            break
        ci = min(cfg.grid_cols - 1, int(x) // cell_w)
        ri = min(cfg.grid_rows - 1, int(y) // cell_h)
        if cell_counts[ri, ci] >= per_cell:
            continue
        gx_v = float(gx[y, x])
        gy_v = float(gy[y, x])
        nrm = math.hypot(gx_v, gy_v)
        if nrm < 1e-6:
            continue
        nx, ny = gx_v / nrm, gy_v / nrm
        ob = int(((math.atan2(ny, nx) + math.pi) / (2 * math.pi) * 6)) % 6
        if orient_bins[ob] >= max_per_orient:
            continue
        too_close = False
        for px, py in chosen_xy[-40:]:
            if (x - px) ** 2 + (y - py) ** 2 < sep2:
                too_close = True
                break
        if too_close:
            continue
        region_id = ri * cfg.grid_cols + ci
        chosen.append(
            EdgeObservation(
                x=float(x),
                y=float(y),
                nx=float(nx),
                ny=float(ny),
                grad_mag=float(s),
                coherence=float(coh[y, x]),
                region_id=int(region_id),
            )
        )
        chosen_xy.append((float(x), float(y)))
        cell_counts[ri, ci] += 1
        orient_bins[ob] += 1
    return chosen


def _sample_profile(
    img: np.ndarray,
    x: float,
    y: float,
    nx: float,
    ny: float,
    half: int,
    tan_half: int,
) -> Optional[np.ndarray]:
    """Extract 1D profile along normal, averaged over a thin tangential strip."""
    h, w = img.shape[:2]
    tx, ty = -ny, nx
    offs = np.arange(-half, half + 1, dtype=np.float32)
    tan_offs = np.arange(-tan_half, tan_half + 1, dtype=np.float32)
    # (P, T) sample grid
    xx = x + nx * offs[:, None] + tx * tan_offs[None, :]
    yy = y + ny * offs[:, None] + ty * tan_offs[None, :]
    if (
        xx.min() < 0
        or yy.min() < 0
        or xx.max() > w - 1
        or yy.max() > h - 1
    ):
        # still try with border replicate via remap
        pass
    map_x = xx.astype(np.float32)
    map_y = yy.astype(np.float32)
    sampled = cv2.remap(
        img,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    prof = sampled.mean(axis=1).astype(np.float32)
    return prof


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    a = a - a.mean()
    b = b - b.mean()
    da = float(np.sqrt((a * a).sum()))
    db = float(np.sqrt((b * b).sum()))
    if da < 1e-6 or db < 1e-6:
        return 0.0
    return float((a * b).sum() / (da * db))


def _batch_profiles(
    img: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    nxs: np.ndarray,
    nys: np.ndarray,
    half: int,
    tan_half: int,
) -> np.ndarray:
    """Sample tangential-averaged normal profiles for many points. Shape (N, P)."""
    n = int(xs.shape[0])
    p_len = 2 * half + 1
    if n == 0:
        return np.zeros((0, p_len), np.float32)
    offs = np.arange(-half, half + 1, dtype=np.float32)
    tan_offs = np.arange(-tan_half, tan_half + 1, dtype=np.float32)
    tx = -nys
    ty = nxs
    # (N, P, T)
    xx = xs[:, None, None] + nxs[:, None, None] * offs[None, :, None] + tx[:, None, None] * tan_offs[None, None, :]
    yy = ys[:, None, None] + nys[:, None, None] * offs[None, :, None] + ty[:, None, None] * tan_offs[None, None, :]
    flat_x = xx.reshape(1, -1).astype(np.float32)
    flat_y = yy.reshape(1, -1).astype(np.float32)
    sampled = cv2.remap(
        img,
        flat_x,
        flat_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    sampled = sampled.reshape(n, p_len, tan_offs.size)
    return sampled.mean(axis=2).astype(np.float32)


def _ncc_template_strip(ref_prof: np.ndarray, strip: np.ndarray) -> np.ndarray:
    """NCC of fixed profile against every contiguous window of strip. -> (S,) scores."""
    p = int(ref_prof.shape[0])
    s_len = int(strip.shape[0])
    n_win = s_len - p + 1
    if n_win <= 0:
        return np.zeros((0,), np.float32)
    # Sliding windows via stride trick
    as_strided = np.lib.stride_tricks.as_strided
    wins = as_strided(
        strip,
        shape=(n_win, p),
        strides=(strip.strides[0], strip.strides[0]),
    ).astype(np.float32, copy=False)
    r = ref_prof.astype(np.float32)
    r = r - r.mean()
    rn = float(np.sqrt((r * r).sum()))
    if rn < 1e-6:
        return np.zeros((n_win,), np.float32)
    wm = wins.mean(axis=1, keepdims=True)
    wc = wins - wm
    wn = np.sqrt((wc * wc).sum(axis=1))
    denom = wn * rn
    scores = np.where(denom > 1e-6, (wc @ r) / np.maximum(denom, 1e-6), 0.0)
    return scores.astype(np.float32)


def measure_normal_displacements(
    ref_img: np.ndarray,
    cur_img: np.ndarray,
    obs: List[EdgeObservation],
    *,
    pred_xy: Sequence[Tuple[float, float]],
    pred_n: Sequence[Tuple[float, float]],
    cfg: EdgeNormalScaleConfig,
) -> None:
    """Fill di / confidence fields on observations (in-place)."""
    half = cfg.profile_length // 2
    tan_half = cfg.tangential_width // 2
    radius = int(cfg.search_radius)
    n_obs = len(obs)
    if n_obs == 0:
        return

    # Reference profiles (fixed geometry)
    ref_xs = np.array([o.x for o in obs], np.float32)
    ref_ys = np.array([o.y for o in obs], np.float32)
    ref_nx = np.array([o.nx for o in obs], np.float32)
    ref_ny = np.array([o.ny for o in obs], np.float32)
    ref_profs = _batch_profiles(ref_img, ref_xs, ref_ys, ref_nx, ref_ny, half, tan_half)

    # Long strips in current image centered on prediction, along transformed normals
    px = np.array([p[0] for p in pred_xy], np.float32)
    py = np.array([p[1] for p in pred_xy], np.float32)
    nx = np.array([n[0] for n in pred_n], np.float32)
    ny = np.array([n[1] for n in pred_n], np.float32)
    nn = np.sqrt(nx * nx + ny * ny)
    good_n = nn > 1e-6
    nx = np.where(good_n, nx / np.maximum(nn, 1e-6), 0.0)
    ny = np.where(good_n, ny / np.maximum(nn, 1e-6), 0.0)
    strip_half = radius + half
    strips = _batch_profiles(cur_img, px, py, nx, ny, strip_half, tan_half)

    for i, o in enumerate(obs):
        o.rejected = False
        o.reject_reason = ""
        if not good_n[i]:
            o.rejected = True
            o.reject_reason = "bad_normal"
            continue
        ref_prof = ref_profs[i]
        if not np.isfinite(ref_prof).all():
            o.rejected = True
            o.reject_reason = "ref_profile"
            continue
        scores = _ncc_template_strip(ref_prof, strips[i])
        # scores[k] corresponds to displacement d = k - radius
        if scores.size < 2 * radius + 1:
            o.rejected = True
            o.reject_reason = "strip_short"
            continue
        # Exact window for d in [-radius, radius]
        scores = scores[: 2 * radius + 1]
        best_i = int(np.argmax(scores))
        best_s = float(scores[best_i])
        best_d = best_i - radius
        # Second-best distinct peak (suppress ±1 neighborhood of best)
        masked = scores.copy()
        lo = max(0, best_i - 1)
        hi = min(masked.size, best_i + 2)
        masked[lo:hi] = -1e9
        second = float(np.max(masked)) if masked.size else -1.0
        if best_s < cfg.min_correlation:
            o.rejected = True
            o.reject_reason = f"weak_corr={best_s:.3f}"
            o.corr = best_s
            continue
        margin = float(best_s - max(second, -1.0))
        if margin < cfg.min_peak_margin:
            o.rejected = True
            o.reject_reason = f"ambiguous_margin={margin:.3f}"
            o.corr = best_s
            o.peak_margin = margin
            continue
        on_boundary = abs(best_d) >= radius
        if on_boundary:
            o.rejected = True
            o.reject_reason = "search_boundary"
            o.on_boundary = True
            o.corr = best_s
            continue
        di = float(best_d)
        curv = 0.0
        if 0 < best_i < scores.size - 1:
            ym1, y0, yp1 = float(scores[best_i - 1]), float(scores[best_i]), float(scores[best_i + 1])
            denom = ym1 - 2 * y0 + yp1
            if abs(denom) > 1e-6:
                delta = 0.5 * (ym1 - yp1) / denom
                delta = float(np.clip(delta, -1.0, 1.0))
                di = best_d + delta
                curv = float(-denom)
        o.di = di
        o.corr = best_s
        o.corr2 = second
        o.peak_margin = margin
        o.peak_curvature = curv
        o.on_boundary = False
        o.confidence = float(
            np.clip(
                0.45 * best_s
                + 0.30 * min(1.0, margin / 0.1)
                + 0.15 * min(1.0, o.grad_mag / 40.0)
                + 0.10 * min(1.0, max(0.0, o.coherence)),
                0.0,
                1.0,
            )
        )


def _build_design(
    obs: Sequence[EdgeObservation],
    cx: float,
    cy: float,
    *,
    measured_only: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    rows = []
    d = []
    w = []
    idxs = []
    for i, o in enumerate(obs):
        if measured_only and (o.rejected or o.confidence <= 0):
            continue
        xi = o.x - cx
        yi = o.y - cy
        nx, ny = o.nx, o.ny
        rows.append([nx, ny, nx * xi + ny * yi, ny * xi - nx * yi])
        d.append(o.di)
        # Initial weight
        region_pen = 1.0
        ww = (
            max(0.05, o.confidence)
            * (0.5 + 0.5 * min(1.0, o.grad_mag / 40.0))
            * (0.5 + 0.5 * max(0.0, o.coherence))
            * region_pen
        )
        w.append(ww)
        idxs.append(i)
    if not rows:
        return (
            np.zeros((0, 4), np.float64),
            np.zeros((0,), np.float64),
            np.zeros((0,), np.float64),
            [],
        )
    return (
        np.asarray(rows, dtype=np.float64),
        np.asarray(d, dtype=np.float64),
        np.asarray(w, dtype=np.float64),
        idxs,
    )


def _huber_weights(residuals: np.ndarray, delta: float) -> np.ndarray:
    a = np.abs(residuals)
    w = np.ones_like(a)
    mask = a > delta
    w[mask] = delta / np.maximum(a[mask], 1e-6)
    return w


def _mad_sigma(residuals: np.ndarray, floor: float) -> float:
    if residuals.size == 0:
        return floor
    med = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - med)))
    return max(floor, 1.4826 * mad)


def solve_similarity_irls(
    A: np.ndarray,
    d: np.ndarray,
    w0: np.ndarray,
    cfg: EdgeNormalScaleConfig,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """-> params[4], final_weights, sigma, cond."""
    if A.shape[0] < 4:
        return np.zeros(4), w0, float("inf"), float("inf")
    # Normalize a,b columns for conditioning
    scale_norm = max(1.0, float(np.median(np.abs(A[:, 2:4]))) if A.size else 1.0)
    An = A.copy()
    An[:, 2:4] /= scale_norm
    w = w0.copy()
    p = np.zeros(4, dtype=np.float64)
    cond = float("inf")
    sigma = float(cfg.residual_noise_floor)
    for _ in range(cfg.max_irls_iters):
        sw = np.sqrt(np.maximum(w, 1e-8))
        Aw = An * sw[:, None]
        dw = d * sw
        try:
            p_n, _, _, svals = np.linalg.lstsq(Aw, dw, rcond=None)
            cond = float(svals[0] / max(svals[-1], 1e-12)) if svals.size else float("inf")
        except np.linalg.LinAlgError:
            break
        # Un-normalize
        p = p_n.copy()
        p[2:4] /= scale_norm
        resid = d - A @ p
        sigma = _mad_sigma(resid, cfg.residual_noise_floor)
        delta = cfg.huber_delta_k * sigma
        w = w0 * _huber_weights(resid, delta)
    return p, w, sigma, cond


def _params_to_scale_theta(a: float, b: float) -> Tuple[float, float]:
    scale = math.sqrt((1.0 + a) ** 2 + b ** 2)
    theta = math.atan2(b, 1.0 + a)
    return float(scale), float(theta)


def _compose_similarity(
    tx: float, ty: float, a: float, b: float,
    dtx: float, dty: float, da: float, db: float,
) -> Tuple[float, float, float, float]:
    """Compose T_new = T_inc ∘ T_cur for similarity around center.

    Current maps ref->cur: x'=(1+a)x - b y + tx, etc.
    Incremental is residual in current frame coordinates expressed as
    another similarity on already-warped points. For small residuals we
    use first-order composition on (a,b,tx,ty).
    """
    # Exact composition of similarities:
    # R_c,s_c then R_i,s_i:
    # s = s_i * s_c, theta = theta_i + theta_c
    # t = R_i s_i * t_c + t_i
    s_c, th_c = _params_to_scale_theta(a, b)
    s_i, th_i = _params_to_scale_theta(da, db)
    s = s_i * s_c
    th = th_i + th_c
    c, sines = math.cos(th_i), math.sin(th_i)
    # rotate+scale current translation by incremental
    ntx = s_i * (c * tx - sines * ty) + dtx
    nty = s_i * (sines * tx + c * ty) + dty
    na = s * math.cos(th) - 1.0
    nb = s * math.sin(th)
    return float(ntx), float(nty), float(na), float(nb)


def _transform_points_normals(
    obs: Sequence[EdgeObservation],
    cx: float,
    cy: float,
    tx: float,
    ty: float,
    a: float,
    b: float,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    s, th = _params_to_scale_theta(a, b)
    c, si = math.cos(th), math.sin(th)
    xy = []
    nn = []
    for o in obs:
        xi, yi = o.x - cx, o.y - cy
        # position in current
        xr = (1.0 + a) * xi - b * yi + tx
        yr = b * xi + (1.0 + a) * yi + ty
        xy.append((cx + xr, cy + yr))
        # rotate normal by theta
        nx = c * o.nx - si * o.ny
        ny = si * o.nx + c * o.ny
        nn.append((nx, ny))
    return xy, nn


def _scale_observability(
    A: np.ndarray,
    w: np.ndarray,
    a: float,
    b: float,
    scale: float,
    pts: Sequence[Tuple[float, float]],
    cfg: EdgeNormalScaleConfig,
    img_diag: float,
) -> Tuple[bool, float, float, str]:
    """-> (observable, scale_info, scale_sigma_factor, reason).

    scale_sigma_factor multiplies residual sigma to get scale sigma (pre-residual).
    """
    if A.shape[0] < 4 or scale < 1e-6:
        return False, 0.0, float("inf"), "insufficient_rows"
    # Spatial baseline
    if len(pts) >= 2:
        arr = np.asarray(pts, dtype=np.float64)
        baseline = float(
            np.sqrt(
                ((arr[:, 0] - arr[:, 0].mean()) ** 2 + (arr[:, 1] - arr[:, 1].mean()) ** 2).max()
            )
        )
    else:
        baseline = 0.0
    if baseline < cfg.min_spatial_baseline_frac * img_diag:
        return False, 0.0, float("inf"), f"baseline={baseline:.1f}"

    W = np.maximum(w, 1e-8)
    # Schur complement for [a,b] after eliminating [tx,ty]
    At = A[:, :2]
    Ap = A[:, 2:4]
    # At^T W At
    Gtt = At.T @ (At * W[:, None])
    Gtp = At.T @ (Ap * W[:, None])
    Gpp = Ap.T @ (Ap * W[:, None])
    try:
        # Use pseudo-inverse for possibly rank-deficient translation
        Gtt_inv = np.linalg.pinv(Gtt, rcond=1e-8)
        S = Gpp - Gtp.T @ Gtt_inv @ Gtp
    except np.linalg.LinAlgError:
        return False, 0.0, float("inf"), "schur_failed"

    # Direction of scale change in (a,b)
    # ds = ((1+a) da + b db) / s  => v_ab proportional to [(1+a), b]
    v = np.array([1.0 + a, b], dtype=np.float64)
    vn = float(np.linalg.norm(v))
    if vn < 1e-8:
        v = np.array([1.0, 0.0])
        vn = 1.0
    v = v / vn
    info = float(v @ S @ v)
    if info < cfg.min_scale_info:
        return False, info, float("inf"), f"scale_info={info:.2f}"

    # ds/dparam: ds = (v_raw · dab) / s with v_raw=[1+a,b], |v_raw|=s
    # so unit v above: ds = s * (v · dab) wait:
    # grad_{[a,b]} s = [(1+a)/s, b/s], |grad|=1.
    # sigma_s^2 ~= grad @ cov_ab @ grad
    # cov_ab ~= sigma^2 * S^+
    try:
        S_inv = np.linalg.pinv(S, rcond=1e-8)
    except np.linalg.LinAlgError:
        return False, info, float("inf"), "cov_failed"
    grad = np.array([(1.0 + a) / scale, b / scale], dtype=np.float64)
    # factor such that sigma_s = sigma_resid * factor
    factor = float(np.sqrt(max(0.0, grad @ S_inv @ grad)))
    return True, info, factor, ""


def apply_direction_policy(
    result: EdgeNormalScaleResult,
    cfg: Optional[EdgeNormalScaleConfig] = None,
    *,
    max_median_residual: Optional[float] = None,
    min_significance: Optional[float] = None,
    require_scale_valid: Optional[bool] = None,
    max_sigma: Optional[float] = None,
    min_inliers: Optional[int] = None,
) -> EdgeNormalScaleResult:
    """Set scale_direction / scale_direction_valid without altering scale_valid.

    Direction may be accepted when magnitude scale_valid fails, if
    ``require_scale_valid`` is False and residual/significance gates pass.
    """
    cfg = cfg or EdgeNormalScaleConfig()
    r_max = (
        float(cfg.direction_max_median_residual)
        if max_median_residual is None
        else float(max_median_residual)
    )
    k_sig = (
        float(cfg.direction_min_significance)
        if min_significance is None
        else float(min_significance)
    )
    req_valid = (
        bool(cfg.direction_require_scale_valid)
        if require_scale_valid is None
        else bool(require_scale_valid)
    )
    sig_max = (
        float(cfg.direction_max_sigma) if max_sigma is None else float(max_sigma)
    )
    n_inl = int(cfg.direction_min_inliers if min_inliers is None else min_inliers)

    delta = float(result.scale_delta)
    sigma = float(result.scale_sigma)
    snr = abs(delta) / max(sigma, 1e-9) if np.isfinite(sigma) else 0.0
    result.scale_signal_to_noise = float(snr)

    if delta > k_sig * sigma and np.isfinite(sigma):
        direction = "expanding"
    elif delta < -k_sig * sigma and np.isfinite(sigma):
        direction = "contracting"
    else:
        direction = "uncertain"
    result.scale_direction = direction

    ok = direction != "uncertain"
    if req_valid and not result.scale_valid:
        ok = False
    if not result.scale_observable:
        ok = False
    if not np.isfinite(sigma) or sigma > sig_max:
        ok = False
    if not np.isfinite(result.median_abs_residual) or result.median_abs_residual > r_max:
        ok = False
    if result.n_inliers < n_inl:
        ok = False
    if not (cfg.min_scale <= result.scale <= cfg.max_scale):
        ok = False
    result.scale_direction_valid = bool(ok)
    result.diag = dict(result.diag or {})
    result.diag.update(
        {
            "direction_policy_residual_max": r_max,
            "direction_policy_min_significance": k_sig,
            "direction_policy_require_scale_valid": int(req_valid),
            "direction_policy_accepted": int(result.scale_direction_valid),
        }
    )
    return result


def estimate_edge_normal_scale(
    ref_bgr: np.ndarray,
    cur_bgr: np.ndarray,
    *,
    cfg: Optional[EdgeNormalScaleConfig] = None,
    init_tx: float = 0.0,
    init_ty: float = 0.0,
    init_theta_deg: float = 0.0,
    init_scale: float = 1.0,
) -> EdgeNormalScaleResult:
    """Estimate similarity scale from edge-normal flow. init_scale should be 1.0 for fair eval."""
    cfg = cfg or EdgeNormalScaleConfig()
    t0 = time.perf_counter()
    result = EdgeNormalScaleResult()
    ref_g, ref_gx, ref_gy, ref_mag = preprocess_edge_field(ref_bgr, cfg)
    cur_g, _, _, _ = preprocess_edge_field(cur_bgr, cfg)
    h, w = ref_g.shape
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    img_diag = math.hypot(w, h)

    obs = select_edge_observations(ref_gx, ref_gy, ref_mag, cfg)
    result.n_obs = len(obs)
    result.observations = obs
    if len(obs) < cfg.min_inliers:
        result.scale_rejection_reason = f"too_few_edges={len(obs)}"
        result.processing_ms = 1000.0 * (time.perf_counter() - t0)
        return result

    # Initialize similarity from optional translation/rotation; scale forced to init_scale.
    th0 = math.radians(float(init_theta_deg))
    s0 = float(init_scale)
    a = s0 * math.cos(th0) - 1.0
    b = s0 * math.sin(th0)
    tx, ty = float(init_tx), float(init_ty)

    # Downweight spatially redundant observations (same region)
    region_counts: Dict[int, int] = {}
    for o in obs:
        region_counts[o.region_id] = region_counts.get(o.region_id, 0) + 1

    for _it in range(cfg.max_refine_iters):
        pred_xy, pred_n = _transform_points_normals(obs, cx, cy, tx, ty, a, b)
        # Residual search around the predicted current pose (ref profiles stay fixed).
        for o in obs:
            o.rejected = False
            o.reject_reason = ""
        measure_normal_displacements(
            ref_g,
            cur_g,
            obs,
            pred_xy=pred_xy,
            pred_n=pred_n,
            cfg=cfg,
        )
        # Build residual design at predicted coordinates with transformed normals
        rows = []
        dvec = []
        w0 = []
        idxs = []
        for i, o in enumerate(obs):
            if o.rejected:
                continue
            px, py = pred_xy[i]
            nx, ny = pred_n[i]
            xi, yi = px - cx, py - cy
            rows.append([nx, ny, nx * xi + ny * yi, ny * xi - nx * yi])
            dvec.append(o.di)
            rc = region_counts.get(o.region_id, 1)
            ww = o.confidence * (0.5 + 0.5 * min(1.0, o.grad_mag / 40.0)) / math.sqrt(rc)
            w0.append(max(0.05, ww))
            idxs.append(i)
        if len(rows) < cfg.min_inliers:
            result.scale_rejection_reason = f"too_few_measured={len(rows)}"
            break
        A = np.asarray(rows, np.float64)
        d = np.asarray(dvec, np.float64)
        w_init = np.asarray(w0, np.float64)
        dp, w_final, sigma, cond = solve_similarity_irls(A, d, w_init, cfg)
        dtx, dty, da, db = [float(x) for x in dp]
        tx, ty, a, b = _compose_similarity(tx, ty, a, b, dtx, dty, da, db)
        result.condition_number = cond
        # Write residuals/weights back
        resid = d - A @ dp
        for j, ii in enumerate(idxs):
            obs[ii].residual = float(resid[j])
            obs[ii].weight = float(w_final[j])
        result.n_measured = len(idxs)
        # Convergence: small incremental scale/translation
        if abs(da) < 2e-4 and abs(db) < 2e-4 and abs(dtx) < 0.05 and abs(dty) < 0.05:
            break

    scale, theta = _params_to_scale_theta(a, b)
    result.scale = float(scale)
    result.scale_delta = float(scale - 1.0)
    result.tx, result.ty = float(tx), float(ty)
    result.a, result.b = float(a), float(b)
    result.theta_deg = float(math.degrees(theta))

    # Final residual stats on last weights
    measured = [o for o in obs if not o.rejected and o.confidence > 0]
    if measured:
        res = np.array([o.residual for o in measured], dtype=np.float64)
        ww = np.array([max(o.weight, 0.0) for o in measured], dtype=np.float64)
        result.median_abs_residual = float(np.median(np.abs(res)))
        result.rms_residual = float(np.sqrt(np.mean(res * res)))
        result.effective_n = float((ww.sum() ** 2) / max((ww * ww).sum(), 1e-8))
        inlier_mask = ww > 0.25 * (np.median(ww) if np.any(ww > 0) else 1.0)
        result.n_inliers = int(np.count_nonzero(inlier_mask))
        # Coverage / orientation entropy
        pts = np.array([[o.x, o.y] for o in measured], dtype=np.float64)
        if len(pts) >= 2:
            result.spatial_coverage = float(
                np.sqrt(
                    ((pts[:, 0] - pts[:, 0].mean()) ** 2 + (pts[:, 1] - pts[:, 1].mean()) ** 2).mean()
                )
                / max(img_diag, 1.0)
            )
        angs = np.array([math.atan2(o.ny, o.nx) for o in measured])
        hist, _ = np.histogram(angs, bins=6, range=(-math.pi, math.pi))
        p = hist.astype(np.float64)
        p = p / max(p.sum(), 1.0)
        result.orientation_entropy = float(-(p[p > 0] * np.log(p[p > 0] + 1e-12)).sum())

    # Rebuild final A,w for observability at converged pose
    pred_xy, pred_n = _transform_points_normals(obs, cx, cy, tx, ty, a, b)
    rows, dvec, wvec, idxs = [], [], [], []
    for i, o in enumerate(obs):
        if o.rejected or o.weight <= 0:
            continue
        px, py = pred_xy[i]
        nx, ny = pred_n[i]
        xi, yi = px - cx, py - cy
        rows.append([nx, ny, nx * xi + ny * yi, ny * xi - nx * yi])
        dvec.append(o.residual + (nx * result.tx + ny * result.ty))  # unused
        wvec.append(o.weight)
        idxs.append(i)
    if len(rows) >= 4:
        A = np.asarray(rows, np.float64)
        w = np.asarray(wvec, np.float64)
        pts = [(pred_xy[i][0], pred_xy[i][1]) for i in idxs]
        observable, info, sig_fac, why = _scale_observability(
            A, w, a, b, scale, pts, cfg, img_diag
        )
        result.scale_observable = bool(observable)
        result.scale_info = float(info)
        sigma = _mad_sigma(
            np.array([obs[i].residual for i in idxs], dtype=np.float64),
            cfg.residual_noise_floor,
        )
        # Inflate uncertainty for spatial redundancy (correlated edge samples).
        n_regions = len({obs[i].region_id for i in idxs})
        redundancy = max(1.0, float(len(idxs)) / max(float(n_regions), 1.0))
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
                    # Absolute normal displacement from identity pose.
                    d_abs = o.nx * (px - o.x) + o.ny * (py - o.y) + o.di
                    d_a.append(d_abs)
                    w_a.append(max(o.weight, 1e-6))
                Aa = np.asarray(rows_a, np.float64)
                da = np.asarray(d_a, np.float64)
                wa = np.asarray(w_a, np.float64)
                try:
                    sw = np.sqrt(wa)
                    p_lo, _, _, _ = np.linalg.lstsq(
                        Aa * sw[:, None], da * sw, rcond=None
                    )
                    s_lo, _ = _params_to_scale_theta(float(p_lo[2]), float(p_lo[3]))
                    region_scales.append(s_lo)
                except np.linalg.LinAlgError:
                    continue
        sigma_s = float(sigma * sig_fac) if np.isfinite(sig_fac) else float("inf")
        if np.isfinite(sigma_s):
            sigma_s *= math.sqrt(redundancy)
        if len(region_scales) >= 3:
            sigma_s = max(sigma_s, float(np.std(region_scales)))
        result.scale_sigma = float(sigma_s)
        result.diag["region_scales"] = [float(s) for s in region_scales]
        if not observable:
            result.scale_rejection_reason = why or "unobservable"
    else:
        result.scale_rejection_reason = "too_few_for_observability"
        result.scale_observable = False

    # Validity gates (strict magnitude — keep residual ≤2.5 for scale_valid)
    reason = result.scale_rejection_reason
    if result.n_inliers < cfg.min_inliers:
        reason = reason or f"inliers={result.n_inliers}"
    if result.effective_n < cfg.min_effective_n:
        reason = reason or f"effective_n={result.effective_n:.1f}"
    if not (cfg.min_scale <= scale <= cfg.max_scale):
        reason = reason or f"scale_range={scale:.4f}"
    if not result.scale_observable:
        reason = reason or "unobservable"
    if not np.isfinite(result.scale_sigma) or result.scale_sigma > 0.05:
        reason = reason or f"sigma={result.scale_sigma}"
    if not np.isfinite(result.median_abs_residual) or result.median_abs_residual > 2.5:
        reason = reason or f"median_residual={result.median_abs_residual}"

    result.scale_valid = bool(
        result.scale_observable
        and result.n_inliers >= cfg.min_inliers
        and result.effective_n >= cfg.min_effective_n
        and cfg.min_scale <= scale <= cfg.max_scale
        and np.isfinite(result.scale_sigma)
        and result.scale_sigma <= 0.05
        and np.isfinite(result.median_abs_residual)
        and result.median_abs_residual <= 2.5
    )
    if result.scale_valid:
        reason = ""
    result.scale_rejection_reason = reason
    result.ok = bool(result.n_measured >= cfg.min_inliers)

    snr = abs(result.scale_delta) / max(result.scale_sigma, 1e-6)
    result.scale_signal_to_noise = float(snr)
    apply_direction_policy(result, cfg)
    _apply_spatial_direction_veto(result, cfg)

    # Stationary deadband note in diag
    result.diag = {
        **dict(result.diag or {}),
        "scale_deadband": cfg.scale_deadband,
        "within_deadband": abs(result.scale_delta) <= cfg.scale_deadband,
        "init_tx": init_tx,
        "init_ty": init_ty,
        "init_theta_deg": init_theta_deg,
        "init_scale": init_scale,
        "direction_require_scale_valid": cfg.direction_require_scale_valid,
        "direction_max_median_residual": cfg.direction_max_median_residual,
        "direction_min_significance": cfg.direction_min_significance,
        "direction_spatial_veto": int(cfg.direction_spatial_veto),
        "direction_spatial_ok": int(result.diag.get("direction_spatial_ok", 1)),
    }
    result.processing_ms = 1000.0 * (time.perf_counter() - t0)
    return result


def _apply_spatial_direction_veto(
    result: EdgeNormalScaleResult, cfg: EdgeNormalScaleConfig
) -> None:
    """Reject direction_valid when leave-one-region subsets disagree on sign."""
    result.diag = dict(result.diag or {})
    result.diag.setdefault("direction_spatial_ok", 1)
    if not cfg.direction_spatial_veto or not result.scale_direction_valid:
        return
    region_scales = result.diag.get("region_scales") or []
    if len(region_scales) < 3:
        return
    sig = result.scale_sigma if np.isfinite(result.scale_sigma) else 0.02
    k = float(cfg.direction_min_significance)
    n_exp = n_con = 0
    for s in region_scales:
        dlt = float(s) - 1.0
        if dlt > k * sig:
            n_exp += 1
        elif dlt < -k * sig:
            n_con += 1
    if n_exp > 0 and n_con > 0:
        result.scale_direction_valid = False
        result.diag["direction_spatial_ok"] = 0
        result.diag["direction_spatial_note"] = "conflicting_subset_directions"
    else:
        result.diag["direction_spatial_ok"] = 1
        result.diag["direction_spatial_note"] = "stable"


def controller_edge_config() -> EdgeNormalScaleConfig:
    """Build EdgeNormalScaleConfig from drone_config (with safe defaults)."""
    cfg = EdgeNormalScaleConfig()
    try:
        import drone_config as dc

        if hasattr(dc, "EDGE_NORMAL_DIRECTION_REQUIRE_SCALE_VALID"):
            cfg.direction_require_scale_valid = bool(
                dc.EDGE_NORMAL_DIRECTION_REQUIRE_SCALE_VALID
            )
        if hasattr(dc, "EDGE_NORMAL_DIRECTION_MAX_MEDIAN_RESIDUAL"):
            cfg.direction_max_median_residual = float(
                dc.EDGE_NORMAL_DIRECTION_MAX_MEDIAN_RESIDUAL
            )
        if hasattr(dc, "EDGE_NORMAL_DIRECTION_MIN_SIGNIFICANCE"):
            cfg.direction_min_significance = float(
                dc.EDGE_NORMAL_DIRECTION_MIN_SIGNIFICANCE
            )
        if hasattr(dc, "EDGE_NORMAL_SPATIAL_DIRECTION_VETO"):
            cfg.direction_spatial_veto = bool(dc.EDGE_NORMAL_SPATIAL_DIRECTION_VETO)
    except Exception:
        pass
    return cfg


def edge_normal_conf_s(result: EdgeNormalScaleResult) -> float:
    """Map strict scale_valid + sigma into a monocular conf_s for PD scale_weight."""
    if not result.scale_valid or not np.isfinite(result.scale_sigma):
        return 0.0
    # sigma gate is 0.05; tighter sigma → higher confidence (floor 0.35, cap 1.0)
    return float(np.clip(1.0 - (float(result.scale_sigma) / 0.05) * 0.65, 0.35, 1.0))


def edge_normal_diag_dict(result: Optional[EdgeNormalScaleResult]) -> Dict[str, Any]:
    """Flat diagnostic dict for Measurement / CSV (edge_normal_* keys)."""
    empty = {
        "edge_normal_invoked": 0,
        "edge_normal_scale": "",
        "edge_normal_scale_delta": "",
        "edge_normal_scale_sigma": "",
        "edge_normal_scale_valid": 0,
        "edge_normal_scale_observable": 0,
        "edge_normal_direction": "",
        "edge_normal_direction_valid": 0,
        "edge_normal_snr": "",
        "edge_normal_median_residual": "",
        "edge_normal_n_inliers": 0,
        "edge_normal_ms": "",
        "edge_normal_rejection_reason": "",
        "edge_normal_spatial_ok": 0,
        "edge_normal_used": 0,
        "scale_source": "",
    }
    if result is None:
        return empty
    return {
        "edge_normal_invoked": 1,
        "edge_normal_scale": f"{result.scale:.6f}",
        "edge_normal_scale_delta": f"{result.scale_delta:.6f}",
        "edge_normal_scale_sigma": (
            f"{result.scale_sigma:.6f}" if np.isfinite(result.scale_sigma) else ""
        ),
        "edge_normal_scale_valid": int(result.scale_valid),
        "edge_normal_scale_observable": int(result.scale_observable),
        "edge_normal_direction": str(result.scale_direction or ""),
        "edge_normal_direction_valid": int(result.scale_direction_valid),
        "edge_normal_snr": f"{result.scale_signal_to_noise:.3f}",
        "edge_normal_median_residual": (
            f"{result.median_abs_residual:.4f}"
            if np.isfinite(result.median_abs_residual)
            else ""
        ),
        "edge_normal_n_inliers": int(result.n_inliers),
        "edge_normal_ms": f"{result.processing_ms:.2f}",
        "edge_normal_rejection_reason": str(result.scale_rejection_reason or ""),
        "edge_normal_spatial_ok": int((result.diag or {}).get("direction_spatial_ok", 1)),
        "edge_normal_used": 0,
        "scale_source": "",
    }


def complement_joint_hit_with_edge_normal(
    hit: Dict[str, Any],
    result: EdgeNormalScaleResult,
    *,
    enable_complement: bool = True,
) -> Dict[str, Any]:
    """Apply edge-normal scale as the exclusive scale authority for control.

    Translation (x, y) always stays from joint. When ``enable_complement`` is
    set, a valid edge estimate overwrites s/conf_s even if joint scale was
    valid; an invalid edge clears joint scale (no joint-scale fallback).
    """
    diag = edge_normal_diag_dict(result)
    joint_valid = bool(hit.get("scale_valid"))
    used = False
    if not enable_complement:
        diag["scale_source"] = "joint" if joint_valid else "none"
        diag["edge_normal_used"] = 0
        hit["edge_normal_diag"] = diag
        return hit

    if bool(result.scale_valid):
        s = float(result.scale)
        hit["s"] = s
        hit["raw_s"] = s
        hit["scale_valid"] = True
        hit["scale_available"] = True
        hit["conf_s"] = edge_normal_conf_s(result)
        pose = hit.get("pose")
        if pose is not None:
            if hasattr(pose, "s"):
                try:
                    pose.s = s
                except Exception:
                    pass
            if hasattr(pose, "scale"):
                try:
                    pose.scale = s
                except Exception:
                    pass
        method = str(hit.get("method") or "joint_gradient")
        if "edge_normal" not in method:
            hit["method"] = method + "+edge_normal_scale"
        used = True
        diag["scale_source"] = "edge_normal"
    else:
        # Exclusive: do not let joint scale drive pitch when edge is undecided.
        hit["s"] = 1.0
        hit["scale_valid"] = False
        hit["scale_available"] = False
        hit["conf_s"] = 0.0
        pose = hit.get("pose")
        if pose is not None:
            if hasattr(pose, "s"):
                try:
                    pose.s = 1.0
                except Exception:
                    pass
            if hasattr(pose, "scale"):
                try:
                    pose.scale = 1.0
                except Exception:
                    pass
        diag["scale_source"] = "none"
    diag["edge_normal_used"] = int(used)
    hit["edge_normal_diag"] = diag
    return hit


def render_edge_normal_overlay(
    ref_bgr: np.ndarray,
    cur_bgr: np.ndarray,
    result: EdgeNormalScaleResult,
    *,
    existing: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Side-by-side visualization of edge observations and fit."""
    ref = ref_bgr if ref_bgr.ndim == 3 else cv2.cvtColor(ref_bgr, cv2.COLOR_GRAY2BGR)
    cur = cur_bgr if cur_bgr.ndim == 3 else cv2.cvtColor(cur_bgr, cv2.COLOR_GRAY2BGR)
    h = max(ref.shape[0], cur.shape[0])
    w = ref.shape[1] + cur.shape[1]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[: ref.shape[0], : ref.shape[1]] = ref
    canvas[: cur.shape[0], ref.shape[1] : ref.shape[1] + cur.shape[1]] = cur
    off = ref.shape[1]
    for o in result.observations:
        if o.rejected:
            color = (80, 80, 80) if "weak" in o.reject_reason or "ambiguous" in o.reject_reason else (0, 0, 220)
        elif o.weight < 0.15:
            color = (0, 140, 255)
        else:
            color = (0, 220, 0)
        p0 = (int(round(o.x)), int(round(o.y)))
        p1 = (
            int(round(o.x + 8 * o.nx)),
            int(round(o.y + 8 * o.ny)),
        )
        cv2.circle(canvas, p0, 2, color, -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, p0, p1, color, 1, lineType=cv2.LINE_AA)
        # measured displacement on current
        qx = int(round(o.x + o.di * o.nx)) + off
        qy = int(round(o.y + o.di * o.ny))
        cv2.circle(canvas, (qx, qy), 2, color, -1, lineType=cv2.LINE_AA)
    lines = [
        f"edge-normal s={result.scale:.4f} ({result.scale_delta*100:+.2f}%) "
        f"sig={result.scale_sigma:.4f} dir={result.scale_direction}",
        f"valid={int(result.scale_valid)} obs={int(result.scale_observable)} "
        f"n={result.n_measured}/{result.n_obs} inl={result.n_inliers} "
        f"eff={result.effective_n:.1f} med|r|={result.median_abs_residual:.3f}",
        f"tx={result.tx:.2f} ty={result.ty:.2f} rot={result.theta_deg:.2f}deg "
        f"ms={result.processing_ms:.1f} rej={result.scale_rejection_reason or '-'}",
    ]
    if existing:
        lines.append(
            f"joint raw_s={existing.get('raw_scale','?')} valid={existing.get('scale_valid','?')} "
            f"margin={existing.get('margin_scale','?')} method={existing.get('method','?')}"
        )
    y = 16
    for ln in lines:
        cv2.putText(
            canvas,
            ln,
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            ln,
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        y += 16
    return canvas
