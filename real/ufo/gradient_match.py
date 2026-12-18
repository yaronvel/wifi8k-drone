"""Gradient multi-patch template matching (similarity / translation).

Live relocalization algorithm: independent patch displacements → RANSAC
similarity (dx, dy, scale, rotation) with translation-only fallback.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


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


# --- Tunables (also overridable via drone_config / WIFI8K_*) ---
GRAD_EPS = _cfg("GRAD_EPS", 8.0)
GRAD_PATCH = _cfg_int("GRAD_PATCH", 48)
GRAD_STRIDE = _cfg_int("GRAD_STRIDE", 24)
GRAD_MAX_PATCHES = _cfg_int("GRAD_MAX_PATCHES", 12)
GRAD_SEARCH_RADIUS = _cfg_int("GRAD_SEARCH_RADIUS", 24)
GRAD_MIN_SCORE = _cfg("GRAD_MIN_SCORE", 0.55)
GRAD_MIN_PEAK_MARGIN = _cfg("GRAD_MIN_PEAK_MARGIN", 0.05)
GRAD_SECOND_PEAK_EXCLUSION = _cfg_int("GRAD_SECOND_PEAK_EXCLUSION", 5)
GRAD_MIN_ENERGY = _cfg("GRAD_MIN_ENERGY", 0.35)
GRAD_MIN_EIGEN_RATIO = _cfg("GRAD_MIN_EIGEN_RATIO", 0.12)
GRAD_MIN_INLIERS = _cfg_int("GRAD_MIN_INLIERS", 5)
GRAD_MIN_INLIER_RATIO = _cfg("GRAD_MIN_INLIER_RATIO", 0.60)
GRAD_RANSAC_THRESH = _cfg("GRAD_RANSAC_THRESH", 3.0)
GRAD_RANSAC_ITERS = _cfg_int("GRAD_RANSAC_ITERS", 100)
GRAD_RANSAC_CONF = _cfg("GRAD_RANSAC_CONF", 0.99)
GRAD_RANSAC_REFINE = _cfg_int("GRAD_RANSAC_REFINE", 5)
GRAD_TRANS_CONSENSUS_PX = _cfg("GRAD_TRANS_CONSENSUS_PX", 3.0)
GRAD_TRANS_MIN_SUPPORT = _cfg_int("GRAD_TRANS_MIN_SUPPORT", 4)
GRAD_TRANS_MIN_RATIO = _cfg("GRAD_TRANS_MIN_RATIO", 0.60)
GRAD_SCALE_BASELINE_FRAC = _cfg("GRAD_SCALE_BASELINE_FRAC", 0.35)
GRAD_SCALE_PAIR_MIN_BASELINE = _cfg("GRAD_SCALE_PAIR_MIN_BASELINE", 28.0)
GRAD_SCALE_MAD_MAX = _cfg("GRAD_SCALE_MAD_MAX", 0.08)
GRAD_SCALE_RANSAC_AGREE = _cfg("GRAD_SCALE_RANSAC_AGREE", 0.06)
GRAD_SCALE_MIN = _cfg("GRAD_SCALE_MIN", 0.70)
GRAD_SCALE_MAX = _cfg("GRAD_SCALE_MAX", 1.40)
GRAD_ROT_MAX_DEG = _cfg("GRAD_ROT_MAX_DEG", 25.0)
GRAD_MULTI_SCALE = _cfg_bool("GRAD_MULTI_SCALE", True)
GRAD_SCALE_CANDIDATES = (0.94, 1.00, 1.06)
GRAD_BUDGET_MS = _cfg("GRAD_BUDGET_MS", 10.0)
GRAD_NMS_FRAC = _cfg("GRAD_NMS_FRAC", 0.55)  # fraction of patch size for NMS


@dataclass
class GradPatch:
    x0: int
    y0: int
    size: int
    cx: float
    cy: float
    energy: float
    eigen_ratio: float
    score: float
    role: str = "selected"  # selected|weak|gray


@dataclass
class PatchMatch:
    patch: GradPatch
    x_cur: float
    y_cur: float
    dx: float
    dy: float
    score: float
    peak_margin: float
    confidence: float
    role: str = "reliable"  # reliable|ambiguous|weak|outlier|oob|gray
    template_scale: float = 1.0


@dataclass
class GradResult:
    ok: bool
    method: str = "gradient_failed"
    x: float = 0.0
    y: float = 0.0
    s: float = 1.0
    theta: float = 0.0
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
    processing_ms: float = 0.0
    rejection_reason: str = ""
    scale_rejection_reason: str = ""
    model_type: str = ""
    diag: Dict[str, Any] = field(default_factory=dict)
    matches: List[PatchMatch] = field(default_factory=list)


_LAST_GRAD_DIAG: Dict[str, Any] = {}


def last_grad_diag() -> Dict[str, Any]:
    return dict(_LAST_GRAD_DIAG)


def empty_grad_diag() -> Dict[str, Any]:
    return {
        "gradient_candidate_patches": 0,
        "gradient_selected_patches": 0,
        "gradient_reliable_matches": 0,
        "gradient_consensus_inliers": 0,
        "gradient_consensus_ratio": "",
        "gradient_median_similarity": "",
        "gradient_median_peak_margin": "",
        "gradient_dx": "",
        "gradient_dy": "",
        "gradient_scale": "",
        "gradient_rotation_deg": "",
        "gradient_translation_valid": 0,
        "gradient_scale_valid": 0,
        "gradient_rotation_valid": 0,
        "gradient_scale_pairwise_median": "",
        "gradient_scale_pairwise_mad": "",
        "gradient_spatial_baseline": "",
        "gradient_median_reprojection_error": "",
        "gradient_processing_ms": "",
        "gradient_model_type": "",
        "gradient_rejection_reason": "",
        "gradient_scale_rejection_reason": "",
        "gradient_patch_viz": "",
    }


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def preprocess_gradients(gray: np.ndarray, *, eps: float = GRAD_EPS) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (Nx, Ny, two-channel float32 template) after soft-normalized Sobel."""
    g = _to_gray(gray)
    if g.dtype != np.uint8:
        g = np.clip(g, 0, 255).astype(np.uint8)
    blur = cv2.GaussianBlur(g, (3, 3), 0.8)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    denom = np.sqrt(gx * gx + gy * gy + float(eps) * float(eps))
    nx = (gx / denom).astype(np.float32)
    ny = (gy / denom).astype(np.float32)
    stacked = np.dstack([nx, ny]).astype(np.float32)
    return nx, ny, stacked


def _structure_scores(nx: np.ndarray, ny: np.ndarray, patch: int, stride: int) -> List[GradPatch]:
    """Score overlapping patches via gradient energy + structure-tensor eigenvalues."""
    h, w = nx.shape
    # Structure tensor components (vectorized box filter ≈ average over patch).
    ixx = nx * nx
    iyy = ny * ny
    ixy = nx * ny
    k = (patch, patch)
    sxx = cv2.boxFilter(ixx, -1, k, normalize=True, borderType=cv2.BORDER_CONSTANT)
    syy = cv2.boxFilter(iyy, -1, k, normalize=True, borderType=cv2.BORDER_CONSTANT)
    sxy = cv2.boxFilter(ixy, -1, k, normalize=True, borderType=cv2.BORDER_CONSTANT)
    energy = sxx + syy
    # Eigenvalues of [[sxx,sxy],[sxy,syy]]
    tmp = np.sqrt(np.maximum(0.0, (sxx - syy) ** 2 + 4.0 * sxy * sxy))
    l1 = 0.5 * (sxx + syy + tmp)
    l2 = 0.5 * (sxx + syy - tmp)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(l1 > 1e-8, l2 / l1, 0.0)
    half = patch // 2
    cands: List[GradPatch] = []
    for y0 in range(0, max(1, h - patch + 1), stride):
        for x0 in range(0, max(1, w - patch + 1), stride):
            cy = y0 + half
            cx = x0 + half
            e = float(energy[cy, cx])
            r = float(ratio[cy, cx])
            if e < GRAD_MIN_ENERGY:
                cands.append(
                    GradPatch(x0, y0, patch, float(cx), float(cy), e, r, 0.0, role="gray")
                )
                continue
            # Prefer multi-directional structure (higher min/max eigen ratio) + energy.
            score = e * (0.35 + 0.65 * min(1.0, max(0.0, r) / max(1e-6, GRAD_MIN_EIGEN_RATIO)))
            # Mild radial diversity bonus: prefer some off-center patches for scale.
            rad = math.hypot(cx - (w - 1) * 0.5, cy - (h - 1) * 0.5)
            diag = math.hypot(w, h)
            score *= 0.85 + 0.30 * min(1.0, rad / (0.35 * diag))
            role = "selected" if r >= GRAD_MIN_EIGEN_RATIO else "weak"
            cands.append(GradPatch(x0, y0, patch, float(cx), float(cy), e, r, score, role=role))
    return cands


def select_patches(
    nx: np.ndarray,
    ny: np.ndarray,
    *,
    patch: int = GRAD_PATCH,
    stride: int = GRAD_STRIDE,
    max_patches: int = GRAD_MAX_PATCHES,
) -> Tuple[List[GradPatch], List[GradPatch]]:
    """Return (selected, all_candidates)."""
    all_cands = _structure_scores(nx, ny, patch, stride)
    ranked = sorted(
        [c for c in all_cands if c.role != "gray" and c.score > 0],
        key=lambda c: c.score,
        reverse=True,
    )
    selected: List[GradPatch] = []
    min_dist = float(patch) * float(GRAD_NMS_FRAC)
    for c in ranked:
        if len(selected) >= max_patches:
            break
        if any(math.hypot(c.cx - s.cx, c.cy - s.cy) < min_dist for s in selected):
            continue
        c.role = "selected"
        selected.append(c)
    return selected, all_cands


def _subpixel_peak(resp: np.ndarray, x: int, y: int) -> Tuple[float, float]:
    h, w = resp.shape
    if x <= 0 or y <= 0 or x >= w - 1 or y >= h - 1:
        return float(x), float(y)
    dx = 0.5 * (float(resp[y, x + 1]) - float(resp[y, x - 1]))
    dy = 0.5 * (float(resp[y + 1, x]) - float(resp[y - 1, x]))
    dxx = float(resp[y, x + 1]) + float(resp[y, x - 1]) - 2.0 * float(resp[y, x])
    dyy = float(resp[y + 1, x]) + float(resp[y - 1, x]) - 2.0 * float(resp[y, x])
    if abs(dxx) < 1e-6 or abs(dyy) < 1e-6:
        return float(x), float(y)
    ox = -dx / dxx
    oy = -dy / dyy
    if abs(ox) > 1.0 or abs(oy) > 1.0:
        return float(x), float(y)
    return float(x) + ox, float(y) + oy


def _match_one_patch(
    cur_stack: np.ndarray,
    tmpl: np.ndarray,
    pred_cx: float,
    pred_cy: float,
    patch: GradPatch,
    *,
    search_radius: int,
    deadline: float,
) -> Optional[PatchMatch]:
    if time.monotonic() > deadline:
        return None
    h, w = cur_stack.shape[:2]
    ps = patch.size
    half = ps // 2
    # Search window for template top-left.
    tl_pred_x = pred_cx - half
    tl_pred_y = pred_cy - half
    x0 = int(math.floor(tl_pred_x - search_radius))
    y0 = int(math.floor(tl_pred_y - search_radius))
    x1 = int(math.ceil(tl_pred_x + search_radius)) + 1
    y1 = int(math.ceil(tl_pred_y + search_radius)) + 1
    x0c = max(0, x0)
    y0c = max(0, y0)
    x1c = min(w - ps, x1)
    y1c = min(h - ps, y1)
    if x1c < x0c or y1c < y0c:
        return PatchMatch(patch, patch.cx, patch.cy, 0, 0, 0, 0, 0, role="oob")
    # Ensure identity (zero displacement) remains searchable when valid.
    id_tl_x = int(round(patch.cx - half))
    id_tl_y = int(round(patch.cy - half))
    if 0 <= id_tl_x <= w - ps and 0 <= id_tl_y <= h - ps:
        x0c = min(x0c, id_tl_x)
        y0c = min(y0c, id_tl_y)
        x1c = max(x1c, id_tl_x)
        y1c = max(y1c, id_tl_y)
    roi = cur_stack[y0c : y1c + ps, x0c : x1c + ps]
    if roi.shape[0] < ps or roi.shape[1] < ps:
        return PatchMatch(patch, patch.cx, patch.cy, 0, 0, 0, 0, 0, role="oob")
    try:
        # OpenCV matchTemplate on multi-channel works for TM_CCORR_NORMED.
        resp = cv2.matchTemplate(roi, tmpl, cv2.TM_CCORR_NORMED)
    except cv2.error:
        return PatchMatch(patch, patch.cx, patch.cy, 0, 0, 0, 0, 0, role="weak")
    if resp.size == 0:
        return PatchMatch(patch, patch.cx, patch.cy, 0, 0, 0, 0, 0, role="weak")
    min_v, max_v, min_l, max_l = cv2.minMaxLoc(resp)
    bx, by = int(max_l[0]), int(max_l[1])
    # Boundary reject relative to *requested* search (before clip), mapped into resp.
    # If peak is on edge of response map and the unclipped window was larger, treat as boundary.
    rh, rw = resp.shape
    on_edge = bx <= 0 or by <= 0 or bx >= rw - 1 or by >= rh - 1
    unclipped_larger = x0 < x0c or y0 < y0c or x1 > x1c or y1 > y1c
    # Only reject artificial boundary when search was clipped AND peak is on that clip edge.
    if on_edge and unclipped_larger:
        # Allow if this edge is a true image border (identity may legitimately sit there).
        at_image_border = (x0c == 0 and bx == 0) or (y0c == 0 and by == 0) or (
            x1c == w - ps and bx == rw - 1
        ) or (y1c == h - ps and by == rh - 1)
        if not at_image_border:
            return PatchMatch(patch, patch.cx, patch.cy, 0, 0, float(max_v), 0, 0, role="weak")

    # Second-best peak outside exclusion radius.
    excl = int(GRAD_SECOND_PEAK_EXCLUSION)
    mask = np.ones_like(resp, dtype=np.uint8)
    y_a = max(0, by - excl)
    y_b = min(rh, by + excl + 1)
    x_a = max(0, bx - excl)
    x_b = min(rw, bx + excl + 1)
    mask[y_a:y_b, x_a:x_b] = 0
    masked = resp.copy()
    masked[mask == 0] = -1.0
    _mn2, max2, _ml2, max_l2 = cv2.minMaxLoc(masked)
    second = float(max2) if max_l2 is not None else -1.0
    margin = float(max_v) - second
    if float(max_v) < GRAD_MIN_SCORE:
        return PatchMatch(
            patch, patch.cx, patch.cy, 0, 0, float(max_v), margin, 0, role="weak"
        )
    if margin < GRAD_MIN_PEAK_MARGIN:
        return PatchMatch(
            patch, patch.cx, patch.cy, 0, 0, float(max_v), margin, 0, role="ambiguous"
        )

    sx, sy = _subpixel_peak(resp, bx, by)
    tl_x = x0c + sx
    tl_y = y0c + sy
    cur_cx = tl_x + half
    cur_cy = tl_y + half
    dx = cur_cx - patch.cx
    dy = cur_cy - patch.cy
    conf = float(
        np.clip(0.55 * float(max_v) + 0.45 * min(1.0, margin / 0.15), 0.0, 1.0)
    )
    return PatchMatch(
        patch,
        float(cur_cx),
        float(cur_cy),
        float(dx),
        float(dy),
        float(max_v),
        float(margin),
        conf,
        role="reliable",
    )


def _resize_template(tmpl: np.ndarray, scale: float) -> Optional[np.ndarray]:
    if abs(scale - 1.0) < 1e-3:
        return tmpl
    h, w = tmpl.shape[:2]
    nw = max(8, int(round(w * scale)))
    nh = max(8, int(round(h * scale)))
    # Keep odd/even consistent with original when possible.
    out = cv2.resize(tmpl, (nw, nh), interpolation=cv2.INTER_LINEAR)
    # Crop/pad back to original patch size centered.
    if nw >= w and nh >= h:
        x0 = (nw - w) // 2
        y0 = (nh - h) // 2
        return out[y0 : y0 + h, x0 : x0 + w].copy()
    # Upsample pad
    canvas = np.zeros((h, w, tmpl.shape[2]), dtype=tmpl.dtype)
    x0 = (w - nw) // 2
    y0 = (h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = out
    return canvas


def match_patches(
    ref_stack: np.ndarray,
    cur_stack: np.ndarray,
    patches: Sequence[GradPatch],
    *,
    pred_dx: float = 0.0,
    pred_dy: float = 0.0,
    pred_scale: float = 1.0,
    deadline: float,
    scales: Sequence[float] = (1.0,),
    only_unreliable: Optional[List[PatchMatch]] = None,
) -> List[PatchMatch]:
    """Match each patch once across the given template scales; keep best per patch."""
    out: List[PatchMatch] = []
    retry_ids = None
    if only_unreliable is not None:
        retry_ids = {(int(m.patch.x0), int(m.patch.y0)) for m in only_unreliable}
        # Seed with previous results; replace when a better scale match appears.
        out = list(only_unreliable)
    for p in patches:
        if time.monotonic() > deadline:
            break
        if retry_ids is not None and (int(p.x0), int(p.y0)) not in retry_ids:
            continue
        best: Optional[PatchMatch] = None
        tmpl0 = ref_stack[p.y0 : p.y0 + p.size, p.x0 : p.x0 + p.size]
        if tmpl0.shape[0] != p.size or tmpl0.shape[1] != p.size:
            continue
        for sc in scales:
            if time.monotonic() > deadline:
                break
            tmpl = _resize_template(tmpl0, float(sc))
            if tmpl is None:
                continue
            pred_cx = p.cx + pred_dx
            pred_cy = p.cy + pred_dy
            m = _match_one_patch(
                cur_stack,
                tmpl,
                pred_cx,
                pred_cy,
                p,
                search_radius=GRAD_SEARCH_RADIUS,
                deadline=deadline,
            )
            if m is None:
                continue
            m.template_scale = float(sc)
            if best is None or (
                m.role == "reliable"
                and (best.role != "reliable" or m.confidence > best.confidence)
            ):
                best = m
            elif best.role != "reliable" and m.confidence > best.confidence:
                best = m
        if best is None:
            continue
        if retry_ids is None:
            out.append(best)
        else:
            for i, prev in enumerate(out):
                if int(prev.patch.x0) == int(p.x0) and int(prev.patch.y0) == int(p.y0):
                    if best.role == "reliable" and (
                        prev.role != "reliable" or best.confidence > prev.confidence
                    ):
                        out[i] = best
                    break
    return out


def _image_center(shape: Tuple[int, ...]) -> np.ndarray:
    h, w = int(shape[0]), int(shape[1])
    return np.array([(w - 1) * 0.5, (h - 1) * 0.5], dtype=float)


def _fit_similarity(
    matches: Sequence[PatchMatch],
    shape: Tuple[int, ...],
) -> Tuple[Optional[Dict[str, Any]], str]:
    reliable = [m for m in matches if m.role == "reliable"]
    if len(reliable) < GRAD_MIN_INLIERS:
        return None, f"too_few_reliable={len(reliable)}<{GRAD_MIN_INLIERS}"
    src = np.float32([[m.patch.cx, m.patch.cy] for m in reliable])
    dst = np.float32([[m.x_cur, m.y_cur] for m in reliable])
    M, inliers = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=float(GRAD_RANSAC_THRESH),
        maxIters=int(GRAD_RANSAC_ITERS),
        confidence=float(GRAD_RANSAC_CONF),
        refineIters=int(GRAD_RANSAC_REFINE),
    )
    if M is None or inliers is None:
        return None, "similarity_ransac_failed"
    inl = inliers.ravel().astype(bool)
    n_inl = int(inl.sum())
    ratio = float(n_inl) / float(len(reliable))
    if n_inl < GRAD_MIN_INLIERS or ratio < GRAD_MIN_INLIER_RATIO:
        return None, f"similarity_inliers={n_inl}/{len(reliable)}"
    a, b = float(M[0, 0]), float(M[1, 0])
    tx, ty = float(M[0, 2]), float(M[1, 2])
    scale = math.sqrt(a * a + b * b)
    theta = math.atan2(b, a)
    c = _image_center(shape)
    A = np.array([[a, -b], [b, a]], dtype=float)
    t = np.array([tx, ty], dtype=float)
    center_disp = A @ c + t - c
    # Reprojection errors on inliers.
    errs = []
    inl_pts = []
    for i, m in enumerate(reliable):
        if not inl[i]:
            m.role = "outlier"
            continue
        pred = A @ np.array([m.patch.cx, m.patch.cy]) + t
        err = float(np.linalg.norm(pred - np.array([m.x_cur, m.y_cur])))
        errs.append(err)
        inl_pts.append((m.patch.cx, m.patch.cy))
        m.role = "sim_inlier"
    if not errs:
        return None, "no_inlier_errors"
    med_err = float(np.median(errs))
    max_err = float(np.max(errs))
    # Spatial baseline of inliers.
    baseline = 0.0
    for i in range(len(inl_pts)):
        for j in range(i + 1, len(inl_pts)):
            d = math.hypot(inl_pts[i][0] - inl_pts[j][0], inl_pts[i][1] - inl_pts[j][1])
            baseline = max(baseline, d)
    diag_len = math.hypot(shape[1], shape[0])
    return {
        "M": M,
        "dx": float(center_disp[0]),
        "dy": float(center_disp[1]),
        "scale": float(scale),
        "theta": float(theta),
        "n_inliers": n_inl,
        "inlier_ratio": ratio,
        "median_reproj": med_err,
        "max_reproj": max_err,
        "baseline": baseline,
        "diag_len": diag_len,
        "reliable": reliable,
    }, ""


def _pairwise_scale(
    matches: Sequence[PatchMatch],
) -> Tuple[Optional[float], Optional[float], str]:
    inl = [m for m in matches if m.role == "sim_inlier"]
    ratios = []
    for i in range(len(inl)):
        for j in range(i + 1, len(inl)):
            dref = math.hypot(
                inl[i].patch.cx - inl[j].patch.cx, inl[i].patch.cy - inl[j].patch.cy
            )
            if dref < GRAD_SCALE_PAIR_MIN_BASELINE:
                continue
            dcur = math.hypot(inl[i].x_cur - inl[j].x_cur, inl[i].y_cur - inl[j].y_cur)
            ratios.append(dcur / dref)
    if len(ratios) < 3:
        return None, None, f"pairwise_too_few={len(ratios)}"
    med = float(np.median(ratios))
    mad = float(np.median(np.abs(np.asarray(ratios) - med)))
    return med, mad, ""


def _validate_scale(fit: Dict[str, Any], matches: Sequence[PatchMatch]) -> Tuple[bool, str, Dict[str, Any]]:
    info: Dict[str, Any] = {
        "pairwise_median": "",
        "pairwise_mad": "",
        "baseline": float(fit["baseline"]),
    }
    if int(fit["n_inliers"]) < GRAD_MIN_INLIERS:
        return False, f"scale_inliers={fit['n_inliers']}", info
    need = GRAD_SCALE_BASELINE_FRAC * float(fit["diag_len"])
    if float(fit["baseline"]) < need:
        return False, f"scale_baseline={fit['baseline']:.1f}<{need:.1f}", info
    if float(fit["median_reproj"]) > GRAD_RANSAC_THRESH:
        return False, f"scale_reproj={fit['median_reproj']:.2f}", info
    sc = float(fit["scale"])
    if not (GRAD_SCALE_MIN <= sc <= GRAD_SCALE_MAX):
        return False, f"scale_implausible={sc:.4f}", info
    pmed, pmad, why = _pairwise_scale(matches)
    if pmed is None:
        return False, why or "pairwise_failed", info
    info["pairwise_median"] = f"{pmed:.4f}"
    info["pairwise_mad"] = f"{pmad:.4f}"
    if pmad > GRAD_SCALE_MAD_MAX:
        return False, f"scale_mad={pmad:.4f}>{GRAD_SCALE_MAD_MAX}", info
    if abs(pmed - sc) > GRAD_SCALE_RANSAC_AGREE:
        return False, f"scale_disagree_ransac={abs(pmed - sc):.4f}", info
    return True, "", info


def _translation_consensus(
    matches: Sequence[PatchMatch],
) -> Tuple[Optional[Dict[str, Any]], str]:
    cand = [
        m
        for m in matches
        if m.role in ("reliable", "sim_inlier", "outlier") and m.confidence > 0
    ]
    if not cand:
        cand = [m for m in matches if m.role == "reliable"]
    if len(cand) < GRAD_TRANS_MIN_SUPPORT:
        return None, f"trans_too_few={len(cand)}"
    # Greedy largest cluster.
    best_set: List[PatchMatch] = []
    for seed in cand:
        cluster = [
            m
            for m in cand
            if math.hypot(m.dx - seed.dx, m.dy - seed.dy) <= GRAD_TRANS_CONSENSUS_PX
        ]
        if len(cluster) > len(best_set):
            best_set = cluster
    if len(best_set) < GRAD_TRANS_MIN_SUPPORT:
        return None, f"trans_cluster={len(best_set)}<{GRAD_TRANS_MIN_SUPPORT}"
    ratio = float(len(best_set)) / float(max(1, len(cand)))
    if ratio < GRAD_TRANS_MIN_RATIO:
        return None, f"trans_ratio={ratio:.2f}<{GRAD_TRANS_MIN_RATIO}"
    # Competing cluster check.
    remaining = [m for m in cand if m not in best_set]
    if remaining:
        second: List[PatchMatch] = []
        for seed in remaining:
            cluster = [
                m
                for m in remaining
                if math.hypot(m.dx - seed.dx, m.dy - seed.dy) <= GRAD_TRANS_CONSENSUS_PX
            ]
            if len(cluster) > len(second):
                second = cluster
        if len(second) >= GRAD_TRANS_MIN_SUPPORT and abs(len(second) - len(best_set)) <= 1:
            return None, "trans_ambiguous_clusters"
    # Spatial distinctness + axis constraint.
    xs = [m.patch.cx for m in best_set]
    ys = [m.patch.cy for m in best_set]
    if (max(xs) - min(xs) < 8 and max(ys) - min(ys) < 8):
        return None, "trans_spatial_collapse"
    # Weighted median displacement.
    w = np.array([max(1e-3, m.confidence) for m in best_set], dtype=float)
    dxs = np.array([m.dx for m in best_set], dtype=float)
    dys = np.array([m.dy for m in best_set], dtype=float)

    def _wmedian(vals: np.ndarray, weights: np.ndarray) -> float:
        order = np.argsort(vals)
        vals, weights = vals[order], weights[order]
        cw = np.cumsum(weights)
        cutoff = 0.5 * float(weights.sum())
        idx = int(np.searchsorted(cw, cutoff))
        idx = min(idx, len(vals) - 1)
        return float(vals[idx])

    dx = _wmedian(dxs, w)
    dy = _wmedian(dys, w)
    for m in best_set:
        if m.role != "sim_inlier":
            m.role = "trans_inlier"
    return {
        "dx": dx,
        "dy": dy,
        "n_inliers": len(best_set),
        "inlier_ratio": ratio,
        "median_reproj": float(
            np.median([math.hypot(m.dx - dx, m.dy - dy) for m in best_set])
        ),
    }, ""


def _coverage_from_points(pts: Sequence[Tuple[float, float]], shape: Tuple[int, ...]) -> float:
    if len(pts) < 3:
        return 0.0
    arr = np.float32(pts).reshape(-1, 1, 2)
    try:
        hull = cv2.contourArea(cv2.convexHull(arr))
        return float(hull / max(1.0, float(shape[0] * shape[1])))
    except Exception:
        return 0.0


def _viz_string(matches: Sequence[PatchMatch], selected: Sequence[GradPatch]) -> str:
    """Compact viz: x_ref,y_ref,x_cur,y_cur,role;..."""
    parts = []
    seen = set()
    for m in matches:
        key = (int(m.patch.cx), int(m.patch.cy))
        seen.add(key)
        parts.append(
            f"{m.patch.cx:.1f},{m.patch.cy:.1f},{m.x_cur:.1f},{m.y_cur:.1f},{m.role}"
        )
    for p in selected:
        key = (int(p.cx), int(p.cy))
        if key in seen:
            continue
        parts.append(f"{p.cx:.1f},{p.cy:.1f},{p.cx:.1f},{p.cy:.1f},{p.role}")
    return ";".join(parts[:24])


class GradientMatcherCache:
    """Cache reference-side gradients and selected patches per reference id."""

    def __init__(self) -> None:
        self.ref_id: Optional[int] = None
        self.nx: Optional[np.ndarray] = None
        self.ny: Optional[np.ndarray] = None
        self.stack: Optional[np.ndarray] = None
        self.selected: List[GradPatch] = []
        self.candidates: List[GradPatch] = []
        self.gray_shape: Tuple[int, int] = (0, 0)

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
        self.nx, self.ny, self.stack = preprocess_gradients(g)
        self.selected, self.candidates = select_patches(self.nx, self.ny)
        self.ref_id = ref_id
        self.gray_shape = shape


_CACHE = GradientMatcherCache()


def match_gradients(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    *,
    ref_id: Optional[int] = None,
    pred_dx: float = 0.0,
    pred_dy: float = 0.0,
    pred_scale: float = 1.0,
    budget_ms: float = GRAD_BUDGET_MS,
    n_detected: int = 0,
) -> GradResult:
    global _LAST_GRAD_DIAG
    t0 = time.monotonic()
    deadline = t0 + max(0.001, float(budget_ms) / 1000.0)
    diag = empty_grad_diag()
    _CACHE.ensure(ref_gray, ref_id)
    assert _CACHE.stack is not None
    cur_nx, cur_ny, cur_stack = preprocess_gradients(cur_gray)
    del cur_nx, cur_ny
    selected = list(_CACHE.selected)
    diag["gradient_candidate_patches"] = len(_CACHE.candidates)
    diag["gradient_selected_patches"] = len(selected)
    if not selected:
        diag["gradient_rejection_reason"] = "no_informative_patches"
        diag["gradient_processing_ms"] = f"{1000.0 * (time.monotonic() - t0):.2f}"
        _LAST_GRAD_DIAG = diag
        return GradResult(False, rejection_reason="no_informative_patches", diag=diag, processing_ms=1000.0 * (time.monotonic() - t0))

    # Single-scale first; optional multi-scale retry only if still thin.
    matches = match_patches(
        _CACHE.stack,
        cur_stack,
        selected,
        pred_dx=pred_dx,
        pred_dy=pred_dy,
        pred_scale=pred_scale,
        deadline=deadline,
        scales=(1.0,),
    )
    reliable = [m for m in matches if m.role == "reliable"]
    if (
        GRAD_MULTI_SCALE
        and len(reliable) < GRAD_MIN_INLIERS
        and time.monotonic() < deadline
    ):
        base = float(pred_scale) if np.isfinite(pred_scale) and pred_scale > 0.2 else 1.0
        extra = tuple(
            sorted(
                {
                    round(base * s, 4)
                    for s in GRAD_SCALE_CANDIDATES
                    if abs(s - 1.0) > 1e-6
                }
            )
        )
        weak = [m for m in matches if m.role != "reliable"]
        if extra and weak:
            matches = match_patches(
                _CACHE.stack,
                cur_stack,
                selected,
                pred_dx=pred_dx,
                pred_dy=pred_dy,
                pred_scale=pred_scale,
                deadline=deadline,
                scales=extra,
                only_unreliable=matches,
            )
            reliable = [m for m in matches if m.role == "reliable"]
    diag["gradient_reliable_matches"] = len(reliable)
    if reliable:
        diag["gradient_median_similarity"] = f"{float(np.median([m.score for m in reliable])):.4f}"
        diag["gradient_median_peak_margin"] = f"{float(np.median([m.peak_margin for m in reliable])):.4f}"

    fit, fit_why = _fit_similarity(matches, cur_stack.shape)
    result = GradResult(False, diag=diag, matches=matches)
    translation_valid = False
    scale_valid = False
    rotation_valid = False
    scale_rej = ""

    if fit is not None:
        scale_ok, scale_rej, scale_info = _validate_scale(fit, matches)
        diag["gradient_scale_pairwise_median"] = scale_info.get("pairwise_median", "")
        diag["gradient_scale_pairwise_mad"] = scale_info.get("pairwise_mad", "")
        diag["gradient_spatial_baseline"] = f"{float(fit['baseline']):.2f}"
        diag["gradient_median_reprojection_error"] = f"{float(fit['median_reproj']):.3f}"
        diag["gradient_consensus_inliers"] = int(fit["n_inliers"])
        diag["gradient_consensus_ratio"] = f"{float(fit['inlier_ratio']):.3f}"
        # Translation from similarity is trusted only if reproj is decent.
        if float(fit["median_reproj"]) <= GRAD_RANSAC_THRESH * 1.25 and int(fit["n_inliers"]) >= GRAD_MIN_INLIERS:
            translation_valid = True
            result.x = float(fit["dx"])
            result.y = float(fit["dy"])
            result.n = int(fit["n_inliers"])
            result.reproj = float(fit["median_reproj"])
            result.model_type = "similarity"
        else:
            # Independently validate translation (do not trust rejected sim translation blindly).
            trans, tw = _translation_consensus(matches)
            if trans is None:
                # still try using sim translation if scale failed but sim inliers ok
                if int(fit["n_inliers"]) >= GRAD_MIN_INLIERS:
                    translation_valid = True
                    result.x = float(fit["dx"])
                    result.y = float(fit["dy"])
                    result.n = int(fit["n_inliers"])
                    result.reproj = float(fit["median_reproj"])
                    result.model_type = "similarity_translation"
                else:
                    result.rejection_reason = tw or fit_why or "translation_invalid"
            else:
                translation_valid = True
                result.x = float(trans["dx"])
                result.y = float(trans["dy"])
                result.n = int(trans["n_inliers"])
                result.reproj = float(trans["median_reproj"])
                result.model_type = "similarity_then_translation"
                diag["gradient_consensus_inliers"] = int(trans["n_inliers"])
                diag["gradient_consensus_ratio"] = f"{float(trans['inlier_ratio']):.3f}"

        if scale_ok and translation_valid:
            scale_valid = True
            result.s = float(fit["scale"])
            result.scale_available = True
        else:
            scale_rej = scale_rej or "scale_invalid"
            result.s = 1.0
            result.scale_available = False

        # Rotation validity: need same spatial baseline as scale, bounded angle.
        rot_deg = float(np.degrees(fit["theta"]))
        if (
            translation_valid
            and int(fit["n_inliers"]) >= GRAD_MIN_INLIERS
            and float(fit["baseline"]) >= GRAD_SCALE_BASELINE_FRAC * float(fit["diag_len"]) * 0.75
            and abs(rot_deg) <= GRAD_ROT_MAX_DEG
        ):
            rotation_valid = True
            result.theta = float(fit["theta"])
        else:
            result.theta = float(fit["theta"]) if translation_valid else 0.0
            if not rotation_valid and scale_ok:
                # rotation may still be weak even if scale ok
                pass

        if translation_valid and scale_valid:
            result.method = "gradient_similarity"
            result.ok = True
        elif translation_valid:
            result.method = "gradient_translation"
            result.ok = True
        else:
            result.method = "gradient_failed"
            result.rejection_reason = result.rejection_reason or scale_rej or fit_why
    else:
        trans, tw = _translation_consensus(matches)
        if trans is None:
            result.method = "gradient_failed"
            result.rejection_reason = fit_why or tw or "no_model"
        else:
            translation_valid = True
            result.ok = True
            result.method = "gradient_translation"
            result.model_type = "translation"
            result.x = float(trans["dx"])
            result.y = float(trans["dy"])
            result.n = int(trans["n_inliers"])
            result.reproj = float(trans["median_reproj"])
            result.s = 1.0
            result.scale_available = False
            diag["gradient_consensus_inliers"] = int(trans["n_inliers"])
            diag["gradient_consensus_ratio"] = f"{float(trans['inlier_ratio']):.3f}"
            diag["gradient_median_reprojection_error"] = f"{float(trans['median_reproj']):.3f}"

    # Coverage from inlier/supporting centers.
    use_pts = [
        (m.patch.cx, m.patch.cy)
        for m in matches
        if m.role in ("sim_inlier", "trans_inlier")
    ]
    result.coverage = _coverage_from_points(use_pts, cur_stack.shape)
    result.translation_valid = translation_valid
    result.scale_valid = scale_valid
    result.rotation_valid = rotation_valid
    result.scale_rejection_reason = scale_rej
    if result.ok:
        result.conf_track = float(
            np.clip(
                0.4 * min(1.0, result.n / 8.0)
                + 0.3 * min(1.0, result.coverage / 0.15)
                + 0.3 * (1.0 if result.reproj < 2.5 else max(0.0, 1.0 - (result.reproj - 2.5) / 8.0)),
                0.0,
                1.0,
            )
        )
        result.conf_x = result.conf_y = result.conf_track * (0.9 if translation_valid else 0.0)
        result.conf_s = result.conf_track * 0.7 if scale_valid else 0.0
    else:
        result.conf_track = 0.0
        result.conf_s = 0.0

    ms = 1000.0 * (time.monotonic() - t0)
    result.processing_ms = ms
    diag["gradient_dx"] = f"{result.x:.3f}" if translation_valid else ""
    diag["gradient_dy"] = f"{result.y:.3f}" if translation_valid else ""
    diag["gradient_scale"] = f"{result.s:.4f}" if scale_valid else ""
    diag["gradient_rotation_deg"] = f"{float(np.degrees(result.theta)):.3f}" if rotation_valid else ""
    diag["gradient_translation_valid"] = int(translation_valid)
    diag["gradient_scale_valid"] = int(scale_valid)
    diag["gradient_rotation_valid"] = int(rotation_valid)
    diag["gradient_processing_ms"] = f"{ms:.2f}"
    diag["gradient_model_type"] = result.model_type or result.method
    diag["gradient_rejection_reason"] = result.rejection_reason
    diag["gradient_scale_rejection_reason"] = scale_rej
    diag["gradient_patch_viz"] = _viz_string(matches, selected)
    diag["n_detected"] = int(n_detected)
    result.diag = diag
    _LAST_GRAD_DIAG = diag
    return result


def grad_result_to_hit(result: GradResult, pose_cls: Any) -> Optional[Dict[str, Any]]:
    """Convert GradResult to wall_hover_vision match_pair hit dict."""
    if not result.ok or not result.translation_valid:
        return None
    pose = pose_cls(
        float(result.x),
        float(result.y),
        float(result.s if result.scale_valid else 1.0),
        float(result.theta if result.rotation_valid else 0.0),
    )
    return dict(
        x=float(result.x),
        y=float(result.y),
        s=float(result.s if result.scale_valid else 1.0),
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
        rotation_valid=bool(result.rotation_valid),
        gradient_diag=dict(result.diag),
    )
