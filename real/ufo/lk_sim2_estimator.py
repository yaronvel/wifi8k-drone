"""Pyramidal Lucas-Kanade + robust Sim(2) visual motion estimator.

Primary estimator for dx/dy/scale/rotation between consecutive frames, with
accumulated ref→current composition. Scale confidence uses pairwise distance
ratios (not RANSAC alone).

Coordinate convention (matches wall-hover / joint): image x right, y down;
scale > 1 = image expansion (closer); rotation positive = clockwise (OpenCV
atan2 on similarity matrix).

Default flight path (override with WIFI8K_VISUAL_ESTIMATOR=joint to roll back):

    WIFI8K_VISUAL_ESTIMATOR=lk_sim2
    WIFI8K_LK_SIM2_XY=inc_sum
    WIFI8K_LK_SIM2_EDGE_NORMAL=async   # edge-normal owns s in background; LK keeps x/y fast
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def visual_estimator_mode() -> str:
    """Return 'lk_sim2' (default) or 'joint' (legacy rollback)."""
    try:
        import drone_config as dc

        mode = str(getattr(dc, "VISUAL_ESTIMATOR", "lk_sim2") or "lk_sim2")
    except Exception:
        mode = os.environ.get("WIFI8K_VISUAL_ESTIMATOR", "lk_sim2") or "lk_sim2"
    return mode.strip().lower()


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
    return int(round(_cfg(name, float(default))))


# --- Feature / LK / RANSAC ---
LK_MAX_CORNERS = _cfg_int("LK_MAX_CORNERS", 120)
LK_QUALITY = _cfg("LK_QUALITY", 0.006)
LK_MIN_DISTANCE = _cfg("LK_MIN_DISTANCE", 8.0)
LK_BLOCK_SIZE = _cfg_int("LK_BLOCK_SIZE", 5)
LK_WIN = _cfg_int("LK_WIN", 21)
LK_MAX_LEVEL = _cfg_int("LK_MAX_LEVEL", 3)
LK_MIN_EIG = _cfg("LK_MIN_EIG", 1e-5)
LK_FB_MAX_PX = _cfg("LK_FB_MAX_PX", 1.5)
LK_RANSAC_THRESH = _cfg("LK_RANSAC_THRESH", 2.5)
LK_MIN_INLIERS = _cfg_int("LK_MIN_INLIERS", 4)  # match OpenCV/prototype floor
LK_MIN_TRACKED = _cfg_int("LK_MIN_TRACKED", 4)

# --- Pairwise scale confidence ---
LK_PAIR_MIN_SEP = _cfg("LK_PAIR_MIN_SEP", 40.0)
LK_PAIR_MAX_SAMPLES = _cfg_int("LK_PAIR_MAX_SAMPLES", 300)
LK_SCALE_DEADBAND = _cfg("LK_SCALE_DEADBAND", 0.02)  # |s-1| below → STABLE
LK_SCALE_AGREE = _cfg("LK_SCALE_AGREE", 0.03)  # |pair−sim2| for agreement
LK_DIR_MIN_CONF = _cfg("LK_DIR_MIN_CONF", 0.35)
LK_MAG_MIN_CONF = _cfg("LK_MAG_MIN_CONF", 0.45)


class ScaleDirection(str, Enum):
    EXPANDING = "EXPANDING"
    CONTRACTING = "CONTRACTING"
    STABLE = "STABLE"
    UNKNOWN = "UNKNOWN"


@dataclass
class Sim2:
    """Similarity: x' = s R(theta) x + t  (about image origin; use with center offsets)."""

    scale: float = 1.0
    theta_rad: float = 0.0
    tx: float = 0.0
    ty: float = 0.0

    def as_matrix(self) -> np.ndarray:
        c, s = math.cos(self.theta_rad), math.sin(self.theta_rad)
        a = self.scale * c
        b = self.scale * s
        return np.array([[a, -b, self.tx], [b, a, self.ty], [0.0, 0.0, 1.0]], dtype=np.float64)

    @classmethod
    def from_matrix(cls, M: np.ndarray) -> "Sim2":
        a, mb = float(M[0, 0]), float(M[0, 1])
        b = float(M[1, 0])
        scale = math.sqrt(a * a + b * b)
        theta = math.atan2(b, a)
        return cls(scale=scale, theta_rad=theta, tx=float(M[0, 2]), ty=float(M[1, 2]))

    @classmethod
    def from_affine_partial(cls, mat: np.ndarray) -> "Sim2":
        """OpenCV estimateAffinePartial2D: [[a,-b,tx],[b,a,ty]]."""
        a, nb, tx = float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2])
        b, ty = float(mat[1, 0]), float(mat[1, 2])
        scale = math.sqrt(a * a + b * b)
        theta = math.atan2(b, a)
        return cls(scale=scale, theta_rad=theta, tx=tx, ty=ty)

    def compose(self, other: "Sim2") -> "Sim2":
        """self @ other  (apply other first, then self)."""
        return Sim2.from_matrix(self.as_matrix() @ other.as_matrix())

    def apply_points(self, pts: np.ndarray) -> np.ndarray:
        """pts (N,2) → (N,2)."""
        M = self.as_matrix()
        homo = np.concatenate([pts.astype(np.float64), np.ones((len(pts), 1))], axis=1)
        out = (M @ homo.T).T
        return out[:, :2]

    def center_displacement(self, cx: float, cy: float) -> Tuple[float, float]:
        """Displacement of image center under this transform (about origin form)."""
        # OpenCV affine maps absolute pixel coords; center maps to M @ [cx,cy,1]
        p = self.apply_points(np.array([[cx, cy]], dtype=np.float64))[0]
        return float(p[0] - cx), float(p[1] - cy)

    def inverse(self) -> "Sim2":
        return Sim2.from_matrix(np.linalg.inv(self.as_matrix()))

    def centered_translation(self, cx: float, cy: float) -> Tuple[float, float]:
        """t_c such that p'_cur = s R p'_ref + t_c  with p' = p - c."""
        dx, dy = self.center_displacement(cx, cy)
        return dx, dy

    def inverse_center_offset(self, cx: float, cy: float) -> Tuple[float, float]:
        """Current image center expressed in reference coords, minus c.

        For centered form p'_cur = A p'_ref + t_c with p'_cur=0:
            p'_ref = -A^{-1} t_c
        Sign: opposite of image-content motion (camera motion sense).
        """
        tc = np.array(self.centered_translation(cx, cy), dtype=np.float64)
        c, s = math.cos(self.theta_rad), math.sin(self.theta_rad)
        # A = s R ; R = [[c,-s],[s,c]] ; A^{-1} = (1/s) R^T
        sc = max(self.scale, 1e-9)
        # R^T @ tc
        rtx = c * tc[0] + s * tc[1]
        rty = -s * tc[0] + c * tc[1]
        return float(-rtx / sc), float(-rty / sc)

    def rotation_y_cross_x(self, cx: float, cy: float) -> float:
        """Approx contribution of -s*sin(theta)*y_center_disp path via forward map of (cx,cy+dy?).

        Diagnostic: -s*sin(θ)*ty_center for the accumulated center displacement's y.
        """
        _dx, dy = self.center_displacement(cx, cy)
        return float(-self.scale * math.sin(self.theta_rad) * dy)

    def opencv_translation_from_center_disp(
        self, dx: float, dy: float, cx: float, cy: float
    ) -> Tuple[float, float]:
        """Convert center displacement + this scale/rot into OpenCV (tx,ty)."""
        c, s = math.cos(self.theta_rad), math.sin(self.theta_rad)
        a = self.scale * c
        b = self.scale * s
        # p' = A p + t ; center_disp = A c + t - c ⇒ t = center_disp + c - A c
        tx = dx + cx - (a * cx - b * cy)
        ty = dy + cy - (b * cx + a * cy)
        return float(tx), float(ty)


def lk_sim2_xy_mode() -> str:
    """legacy | inc_sum | inverse_center. Default inc_sum (fixes rotation×Y into X)."""
    try:
        import drone_config as dc

        mode = str(getattr(dc, "LK_SIM2_XY", "inc_sum") or "inc_sum")
    except Exception:
        mode = os.environ.get("WIFI8K_LK_SIM2_XY", "inc_sum") or "inc_sum"
    return mode.strip().lower()


@dataclass
class LkSim2Result:
    ok: bool = False
    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    theta_deg: float = 0.0
    # Explicit rotation names
    theta_inc_deg: float = 0.0  # prev→cur
    theta_ref_deg: float = 0.0  # ref→cur accumulated
    dx_valid: bool = False
    dy_valid: bool = False
    scale_valid: bool = False
    rotation_valid: bool = False
    conf_x: float = 0.0
    conf_y: float = 0.0
    conf_s: float = 0.0
    conf_rot: float = 0.0
    scale_raw: float = 1.0
    scale_sigma: float = float("nan")
    scale_direction: str = ScaleDirection.UNKNOWN.value
    scale_direction_valid: bool = False
    scale_direction_confidence: float = 0.0
    scale_rejection_reason: str = ""
    scale_source: str = "UNKNOWN"
    n_tracked: int = 0
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    median_reproj: float = float("nan")
    p95_reproj: float = float("nan")
    median_fb_err: float = float("nan")
    pair_median_scale: float = float("nan")
    pair_scale_mad: float = float("nan")
    processing_ms: float = 0.0
    detect_ms: float = 0.0
    flow_fwd_ms: float = 0.0
    flow_bwd_ms: float = 0.0
    ransac_ms: float = 0.0
    scale_conf_ms: float = 0.0
    chain_ok: bool = True
    # Controller-facing XY (may differ from raw center_disp of accumulated warp)
    ctrl_dx: float = 0.0
    ctrl_dy: float = 0.0
    ctrl_xy_mode: str = "legacy"
    rot_cross_x: float = 0.0  # diagnostic: rotation×Y contribution into forward-x
    legacy_dx: float = 0.0
    legacy_dy: float = 0.0
    inv_dx: float = 0.0
    inv_dy: float = 0.0
    inc_dx: float = 0.0
    inc_dy: float = 0.0
    prev_pts: Optional[np.ndarray] = None
    cur_pts: Optional[np.ndarray] = None
    inlier_mask: Optional[np.ndarray] = None
    sim2: Optional[Sim2] = None
    diag: Dict[str, Any] = field(default_factory=dict)


def _mad(x: np.ndarray) -> float:
    if x.size == 0:
        return float("nan")
    med = float(np.median(x))
    return float(np.median(np.abs(x - med)))


def _pairwise_scale_stats(
    prev: np.ndarray,
    cur: np.ndarray,
    *,
    min_sep: float,
    max_pairs: int,
    rng: np.random.RandomState,
) -> Dict[str, float]:
    """Robust pairwise distance-ratio scale from FB-filtered correspondences."""
    out = {
        "median_pair_scale": float("nan"),
        "median_log_scale": float("nan"),
        "pair_scale_mad": float("nan"),
        "pair_scale_robust_sigma": float("nan"),
        "n_pairs": 0.0,
        "n_points_used": 0.0,
    }
    n = int(len(prev))
    if n < 4:
        return out
    # Subsample points for pair generation (spatial diversity via random).
    idx = np.arange(n)
    if n > 80:
        idx = rng.choice(n, size=80, replace=False)
    p = prev[idx]
    c = cur[idx]
    m = len(p)
    # Vectorized upper-triangle pairs
    i_ix, j_ix = np.triu_indices(m, k=1)
    d0 = np.linalg.norm(p[i_ix] - p[j_ix], axis=1)
    d1 = np.linalg.norm(c[i_ix] - c[j_ix], axis=1)
    keep = (d0 >= float(min_sep)) & (d1 > 1e-3) & np.isfinite(d0) & np.isfinite(d1)
    if not np.any(keep):
        return out
    d0, d1 = d0[keep], d1[keep]
    if d0.size > max_pairs:
        sel = rng.choice(d0.size, size=int(max_pairs), replace=False)
        d0, d1 = d0[sel], d1[sel]
    ratios = d1 / d0
    log_r = np.log(np.clip(ratios, 1e-6, 1e6))
    med_log = float(np.median(log_r))
    mad_log = _mad(log_r)
    # Do NOT divide by sqrt(n_pairs) — pairs are highly correlated.
    sigma = 1.4826 * mad_log if np.isfinite(mad_log) else float("nan")
    out.update(
        median_pair_scale=float(np.exp(med_log)),
        median_log_scale=med_log,
        pair_scale_mad=float(np.exp(mad_log) - 1.0) if np.isfinite(mad_log) else float("nan"),
        pair_scale_robust_sigma=float(sigma),
        n_pairs=float(d0.size),
        n_points_used=float(m),
    )
    return out


def estimate_lk_sim2(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    *,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
) -> LkSim2Result:
    """Estimate Sim(2) from prev→cur using LK + RANSAC affine-partial."""
    t0 = time.perf_counter()
    res = LkSim2Result()
    if prev_gray is None or cur_gray is None:
        res.scale_rejection_reason = "missing_image"
        return res
    if prev_gray.ndim == 3:
        prev_gray = cv2.cvtColor(prev_gray, cv2.COLOR_BGR2GRAY)
    if cur_gray.ndim == 3:
        cur_gray = cv2.cvtColor(cur_gray, cv2.COLOR_BGR2GRAY)
    h, w = prev_gray.shape[:2]
    if cx is None:
        cx = 0.5 * (w - 1)
    if cy is None:
        cy = 0.5 * (h - 1)

    t_d0 = time.perf_counter()
    pts = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=int(LK_MAX_CORNERS),
        qualityLevel=float(LK_QUALITY),
        minDistance=float(LK_MIN_DISTANCE),
        blockSize=int(LK_BLOCK_SIZE),
    )
    res.detect_ms = 1000.0 * (time.perf_counter() - t_d0)
    if pts is None or len(pts) < LK_MIN_TRACKED:
        res.scale_rejection_reason = "too_few_features"
        res.processing_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    lk_params = dict(
        winSize=(int(LK_WIN), int(LK_WIN)),
        maxLevel=int(LK_MAX_LEVEL),
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        minEigThreshold=float(LK_MIN_EIG),
    )
    t_f0 = time.perf_counter()
    nxt, st, _err = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts, None, **lk_params)
    res.flow_fwd_ms = 1000.0 * (time.perf_counter() - t_f0)
    if nxt is None or st is None:
        res.scale_rejection_reason = "lk_forward_failed"
        res.processing_ms = 1000.0 * (time.perf_counter() - t0)
        return res
    t_b0 = time.perf_counter()
    back, st2, _err2 = cv2.calcOpticalFlowPyrLK(cur_gray, prev_gray, nxt, None, **lk_params)
    res.flow_bwd_ms = 1000.0 * (time.perf_counter() - t_b0)
    if back is None or st2 is None:
        res.scale_rejection_reason = "lk_backward_failed"
        res.processing_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    pts0 = pts.reshape(-1, 2).astype(np.float64)
    pts1 = nxt.reshape(-1, 2).astype(np.float64)
    pts_b = back.reshape(-1, 2).astype(np.float64)
    st = st.reshape(-1)
    st2 = st2.reshape(-1)
    fb = np.linalg.norm(pts_b - pts0, axis=1)
    finite = (
        np.isfinite(pts0).all(axis=1)
        & np.isfinite(pts1).all(axis=1)
        & np.isfinite(pts_b).all(axis=1)
    )
    in_img = (
        (pts1[:, 0] >= 0)
        & (pts1[:, 0] < w)
        & (pts1[:, 1] >= 0)
        & (pts1[:, 1] < h)
        & (pts0[:, 0] >= 0)
        & (pts0[:, 0] < w)
        & (pts0[:, 1] >= 0)
        & (pts0[:, 1] < h)
    )
    keep = (st > 0) & (st2 > 0) & (fb < float(LK_FB_MAX_PX)) & finite & in_img
    res.n_tracked = int(keep.sum())
    res.median_fb_err = float(np.median(fb[keep])) if res.n_tracked else float("nan")
    if res.n_tracked < LK_MIN_TRACKED:
        res.scale_rejection_reason = f"too_few_tracked={res.n_tracked}"
        res.processing_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    p0 = pts0[keep]
    p1 = pts1[keep]
    res.prev_pts = p0.copy()
    res.cur_pts = p1.copy()

    t_r0 = time.perf_counter()
    mat, mask = cv2.estimateAffinePartial2D(
        p0.astype(np.float32),
        p1.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=float(LK_RANSAC_THRESH),
        maxIters=2000,
        confidence=0.99,
        refineIters=10,
    )
    res.ransac_ms = 1000.0 * (time.perf_counter() - t_r0)
    if mat is None or mask is None:
        res.scale_rejection_reason = "ransac_failed"
        res.processing_ms = 1000.0 * (time.perf_counter() - t0)
        return res
    inl = mask.ravel().astype(bool)
    res.n_inliers = int(inl.sum())
    res.inlier_ratio = float(res.n_inliers) / float(max(1, res.n_tracked))
    res.inlier_mask = inl
    if res.n_inliers < LK_MIN_INLIERS:
        res.scale_rejection_reason = f"too_few_inliers={res.n_inliers}"
        res.processing_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    sim = Sim2.from_affine_partial(mat)
    res.sim2 = sim
    dx, dy = sim.center_displacement(float(cx), float(cy))
    res.dx, res.dy = dx, dy
    res.scale_raw = float(sim.scale)
    res.scale = float(sim.scale)
    res.theta_deg = float(math.degrees(sim.theta_rad))

    # Reprojection residuals on inliers
    pred = sim.apply_points(p0[inl])
    resid = np.linalg.norm(pred - p1[inl], axis=1)
    res.median_reproj = float(np.median(resid)) if resid.size else float("nan")
    res.p95_reproj = float(np.percentile(resid, 95)) if resid.size else float("nan")

    # Pairwise scale from FB-filtered points (before RANSAC mask) for cross-check
    t_s0 = time.perf_counter()
    rng = np.random.RandomState(0)
    pair = _pairwise_scale_stats(
        p0, p1, min_sep=float(LK_PAIR_MIN_SEP), max_pairs=int(LK_PAIR_MAX_SAMPLES), rng=rng
    )
    res.pair_median_scale = float(pair["median_pair_scale"])
    res.pair_scale_mad = float(pair["pair_scale_mad"])
    pair_sigma = float(pair["pair_scale_robust_sigma"])
    # Convert log-sigma to multiplicative scale sigma approximately
    if np.isfinite(pair_sigma):
        res.scale_sigma = float(abs(math.exp(pair_sigma) - 1.0) * max(res.scale_raw, 1e-6))
    else:
        res.scale_sigma = float("nan")

    agree = (
        np.isfinite(res.pair_median_scale)
        and abs(res.pair_median_scale - res.scale_raw) <= float(LK_SCALE_AGREE)
    )
    spread_x = float(np.ptp(p0[:, 0])) if len(p0) else 0.0
    spread_y = float(np.ptp(p0[:, 1])) if len(p0) else 0.0
    spatial_ok = spread_x >= 40.0 and spread_y >= 30.0

    # Translation / rotation validity
    res.dx_valid = res.dy_valid = True
    res.rotation_valid = abs(res.theta_deg) < 45.0  # sanity; LK can handle large rot
    res.conf_x = res.conf_y = float(
        np.clip(0.35 + 0.4 * res.inlier_ratio + 0.25 * min(1.0, res.n_inliers / 40.0), 0, 1)
    )
    res.conf_rot = float(np.clip(0.3 + 0.5 * res.inlier_ratio, 0, 1)) if res.rotation_valid else 0.0

    # Scale magnitude + direction
    dead = float(LK_SCALE_DEADBAND)
    s = res.scale_raw
    if abs(s - 1.0) < dead:
        direction = ScaleDirection.STABLE
    elif s > 1.0:
        direction = ScaleDirection.EXPANDING
    else:
        direction = ScaleDirection.CONTRACTING

    reasons = []
    if not spatial_ok:
        reasons.append("poor_spatial_spread")
    if not agree:
        reasons.append("pair_sim2_disagree")
    if res.inlier_ratio < 0.35:
        reasons.append("low_inlier_ratio")
    if res.n_inliers < 12:
        reasons.append("few_inliers")
    if np.isfinite(res.median_reproj) and res.median_reproj > 2.0:
        reasons.append("high_reproj")
    if not np.isfinite(res.pair_median_scale):
        reasons.append("no_pair_scale")

    # Direction can be accepted with weaker evidence than magnitude
    dir_conf = float(
        np.clip(
            0.25 * res.inlier_ratio
            + 0.25 * (1.0 if agree else 0.0)
            + 0.25 * (1.0 if spatial_ok else 0.0)
            + 0.25 * min(1.0, res.n_inliers / 30.0),
            0,
            1,
        )
    )
    mag_conf = float(
        np.clip(
            dir_conf
            * (0.85 if agree else 0.5)
            * (0.9 if np.isfinite(res.scale_sigma) and res.scale_sigma < 0.05 else 0.7),
            0,
            1,
        )
    )

    if abs(s - 1.0) < dead and spatial_ok and res.n_inliers >= 8:
        res.scale_direction = ScaleDirection.STABLE.value
        res.scale_direction_valid = True
        res.scale_direction_confidence = max(dir_conf, 0.5)
    elif dir_conf >= float(LK_DIR_MIN_CONF) and spatial_ok:
        res.scale_direction = direction.value
        res.scale_direction_valid = True
        res.scale_direction_confidence = dir_conf
    else:
        res.scale_direction = ScaleDirection.UNKNOWN.value
        res.scale_direction_valid = False
        res.scale_direction_confidence = dir_conf

    if mag_conf >= float(LK_MAG_MIN_CONF) and agree and spatial_ok and not reasons:
        res.scale_valid = True
        res.conf_s = mag_conf
        res.scale_source = "LK_SIM2"
        res.scale_rejection_reason = ""
    elif mag_conf >= float(LK_MAG_MIN_CONF) and agree and spatial_ok:
        # Mild issues: still accept magnitude with reduced conf
        res.scale_valid = True
        res.conf_s = mag_conf * 0.85
        res.scale_source = "LK_SIM2"
        res.scale_rejection_reason = "+".join(reasons) if reasons else ""
    else:
        res.scale_valid = False
        res.conf_s = 0.0
        res.scale_source = "UNKNOWN"
        # Never publish invalid scale as 1.0 — keep scale_raw but mark invalid
        res.scale_rejection_reason = "+".join(reasons) if reasons else "scale_unreliable"

    res.scale_conf_ms = 1000.0 * (time.perf_counter() - t_s0)
    res.ok = True
    res.diag = {
        "pair": pair,
        "agree": int(agree),
        "spread_x": spread_x,
        "spread_y": spread_y,
        "cx": float(cx),
        "cy": float(cy),
    }
    res.processing_ms = 1000.0 * (time.perf_counter() - t0)
    return res


@dataclass
class LkSim2Tracker:
    """Consecutive-frame LK tracker with accumulated ref→current Sim(2)."""

    reference_id: int = -1
    reference_generation: int = 0
    ref_gray: Optional[np.ndarray] = None
    prev_gray: Optional[np.ndarray] = None
    prev_frame_id: int = -1
    prev_capture_t: float = float("nan")
    T_ref_prev: Sim2 = field(default_factory=Sim2)
    # Stabilized controller XY: sum of incremental center displacements (no rot×Y).
    ctrl_x: float = 0.0
    ctrl_y: float = 0.0
    chain_ok: bool = False
    last_incremental: Optional[LkSim2Result] = None
    last_accumulated: Optional[LkSim2Result] = None
    # When True, process_frame advances prev even on failure (legacy). Prefer False
    # so a failed hop can be retried / bridged without poisoning the chain.
    advance_prev_on_fail: bool = False

    def set_reference(self, gray: np.ndarray, frame_id: int, capture_t: float) -> None:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        self.ref_gray = gray.copy()
        self.prev_gray = gray.copy()
        self.reference_id = int(frame_id)
        self.reference_generation += 1
        self.prev_frame_id = int(frame_id)
        self.prev_capture_t = float(capture_t)
        self.T_ref_prev = Sim2()
        self.ctrl_x = 0.0
        self.ctrl_y = 0.0
        self.chain_ok = True
        self.last_incremental = None
        self.last_accumulated = None

    def bridge_translation(self, dx: float, dy: float) -> None:
        """Add an incremental translation into ctrl XY without touching Sim2 scale/θ."""
        self.ctrl_x += float(dx)
        self.ctrl_y += float(dy)

    def bridge_absolute_xy(
        self, x: float, y: float, *, cx: float, cy: float, replace_ctrl: bool = True
    ) -> None:
        """Adopt an external absolute center translation while preserving scale/θ.

        Updates ctrl XY and rewrites only the translational part of T_ref_prev so
        subsequent LK composition stays consistent with the bridged measurement.
        Scale and rotation are never reset to identity.
        """
        if replace_ctrl:
            self.ctrl_x = float(x)
            self.ctrl_y = float(y)
        s = float(self.T_ref_prev.scale) if self.T_ref_prev is not None else 1.0
        th = float(self.T_ref_prev.theta_rad) if self.T_ref_prev is not None else 0.0
        # Keep unknown scale as last value (even if invalid for control).
        stub = Sim2(scale=max(s, 1e-9), theta_rad=th, tx=0.0, ty=0.0)
        tx, ty = stub.opencv_translation_from_center_disp(float(x), float(y), cx, cy)
        self.T_ref_prev = Sim2(scale=s, theta_rad=th, tx=tx, ty=ty)

    def _fill_ctrl_fields(
        self, acc: LkSim2Result, inc: LkSim2Result, T_ref_cur: Sim2, cx: float, cy: float
    ) -> None:
        mode = lk_sim2_xy_mode()
        legacy_dx, legacy_dy = T_ref_cur.center_displacement(cx, cy)
        inv_dx, inv_dy = T_ref_cur.inverse_center_offset(cx, cy)
        inc_dx, inc_dy = (0.0, 0.0)
        if inc.sim2 is not None:
            inc_dx, inc_dy = inc.sim2.center_displacement(cx, cy)
        # Update running sum using incremental center motion only.
        self.ctrl_x += float(inc_dx)
        self.ctrl_y += float(inc_dy)

        acc.legacy_dx, acc.legacy_dy = float(legacy_dx), float(legacy_dy)
        acc.inv_dx, acc.inv_dy = float(inv_dx), float(inv_dy)
        acc.inc_dx, acc.inc_dy = float(inc_dx), float(inc_dy)
        acc.rot_cross_x = float(T_ref_cur.rotation_y_cross_x(cx, cy))
        acc.ctrl_xy_mode = mode
        if mode in ("legacy", "center_disp", "forward"):
            acc.ctrl_dx, acc.ctrl_dy = float(legacy_dx), float(legacy_dy)
        elif mode in ("inverse_center", "inverse", "camera"):
            # Image-motion sign: negate camera-frame inverse so +x = content right
            # (matches legacy/joint convention used by the roll PD).
            acc.ctrl_dx, acc.ctrl_dy = float(-inv_dx), float(-inv_dy)
        else:
            # inc_sum (default): stabilized accumulation of incremental center motion
            acc.ctrl_dx, acc.ctrl_dy = float(self.ctrl_x), float(self.ctrl_y)
        # Public dx/dy for controller / hit mapping = ctrl representation
        acc.dx, acc.dy = float(acc.ctrl_dx), float(acc.ctrl_dy)
        acc.diag = dict(acc.diag or {})
        acc.diag.update(
            {
                "ctrl_xy_mode": mode,
                "legacy_dx": acc.legacy_dx,
                "legacy_dy": acc.legacy_dy,
                "inv_dx": acc.inv_dx,
                "inv_dy": acc.inv_dy,
                "inc_dx": acc.inc_dx,
                "inc_dy": acc.inc_dy,
                "rot_cross_x": acc.rot_cross_x,
                "ctrl_x": float(self.ctrl_x),
                "ctrl_y": float(self.ctrl_y),
                "theta_inc_deg": float(inc.theta_deg),
                "theta_ref_deg": float(math.degrees(T_ref_cur.theta_rad)),
            }
        )

    def process_frame(
        self, gray: np.ndarray, frame_id: int, capture_t: float
    ) -> Tuple[LkSim2Result, LkSim2Result]:
        """Returns (incremental prev→cur, accumulated ref→cur)."""
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None or self.ref_gray is None:
            self.set_reference(gray, frame_id, capture_t)
            empty = LkSim2Result(ok=True, scale_valid=False, scale_source="UNKNOWN")
            empty.scale_rejection_reason = "new_reference"
            empty.dx_valid = empty.dy_valid = True
            empty.ctrl_xy_mode = lk_sim2_xy_mode()
            self.last_incremental = empty
            self.last_accumulated = empty
            return empty, empty

        if int(frame_id) == int(self.prev_frame_id):
            # Duplicate frame: return last
            inc = self.last_incremental or LkSim2Result()
            acc = self.last_accumulated or LkSim2Result()
            return inc, acc

        h, w = gray.shape[:2]
        cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
        inc = estimate_lk_sim2(self.prev_gray, gray, cx=cx, cy=cy)
        acc = LkSim2Result()
        inc.theta_inc_deg = float(inc.theta_deg)

        if not inc.ok or inc.sim2 is None:
            self.chain_ok = False
            acc.ok = False
            acc.chain_ok = False
            acc.scale_rejection_reason = "chain_broken:" + (inc.scale_rejection_reason or "inc_fail")
            acc.scale_source = "UNKNOWN"
            self.last_incremental = inc
            self.last_accumulated = acc
            if self.advance_prev_on_fail:
                self.prev_gray = gray.copy()
                self.prev_frame_id = int(frame_id)
                self.prev_capture_t = float(capture_t)
            return inc, acc

        # Compose: T_ref_cur = T_prev_cur @ T_ref_prev
        T_ref_cur = inc.sim2.compose(self.T_ref_prev)
        self.T_ref_prev = T_ref_cur
        self.chain_ok = True

        acc.ok = True
        acc.sim2 = T_ref_cur
        acc.scale_raw = float(T_ref_cur.scale)
        acc.scale = float(T_ref_cur.scale)
        acc.theta_deg = float(math.degrees(T_ref_cur.theta_rad))
        acc.theta_ref_deg = float(acc.theta_deg)
        acc.theta_inc_deg = float(inc.theta_deg)
        acc.dx_valid = acc.dy_valid = True
        acc.rotation_valid = inc.rotation_valid
        acc.conf_x = inc.conf_x
        acc.conf_y = inc.conf_y
        acc.conf_rot = inc.conf_rot
        # Accumulated scale inherits incremental validity but inflate sigma
        acc.scale_valid = bool(inc.scale_valid and self.chain_ok)
        acc.conf_s = float(inc.conf_s * 0.95) if acc.scale_valid else 0.0
        acc.scale_sigma = (
            float(inc.scale_sigma) * 1.2
            if np.isfinite(inc.scale_sigma)
            else float("nan")
        )
        # Direction from accumulated magnitude (not the last hop).
        dead = float(LK_SCALE_DEADBAND)
        s_acc = float(T_ref_cur.scale)
        if abs(s_acc - 1.0) < dead:
            acc.scale_direction = ScaleDirection.STABLE.value
        elif s_acc > 1.0:
            acc.scale_direction = ScaleDirection.EXPANDING.value
        else:
            acc.scale_direction = ScaleDirection.CONTRACTING.value
        acc.scale_direction_valid = bool(inc.scale_direction_valid)
        acc.scale_direction_confidence = float(inc.scale_direction_confidence)
        acc.scale_rejection_reason = inc.scale_rejection_reason
        acc.scale_source = inc.scale_source if acc.scale_valid else "UNKNOWN"
        acc.n_tracked = inc.n_tracked
        acc.n_inliers = inc.n_inliers
        acc.inlier_ratio = inc.inlier_ratio
        acc.median_reproj = inc.median_reproj
        acc.p95_reproj = inc.p95_reproj
        acc.median_fb_err = inc.median_fb_err
        acc.pair_median_scale = inc.pair_median_scale
        acc.pair_scale_mad = inc.pair_scale_mad
        acc.processing_ms = inc.processing_ms
        acc.detect_ms = inc.detect_ms
        acc.flow_fwd_ms = inc.flow_fwd_ms
        acc.flow_bwd_ms = inc.flow_bwd_ms
        acc.ransac_ms = inc.ransac_ms
        acc.scale_conf_ms = inc.scale_conf_ms
        acc.chain_ok = True
        acc.prev_pts = inc.prev_pts
        acc.cur_pts = inc.cur_pts
        acc.inlier_mask = inc.inlier_mask
        self._fill_ctrl_fields(acc, inc, T_ref_cur, cx, cy)

        self.prev_gray = gray.copy()
        self.prev_frame_id = int(frame_id)
        self.prev_capture_t = float(capture_t)
        self.last_incremental = inc
        self.last_accumulated = acc
        return inc, acc
