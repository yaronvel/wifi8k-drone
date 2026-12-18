#!/usr/bin/env python3
"""1-D column-profile horizontal motion estimator (consecutive frames).

Independent consistency check / recovery aid for wall-hover LK+Sim2.
Does not hardcode scene landmarks.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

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
    return int(round(_cfg(name, float(default))))


PROJ_TEMPLATE_HALF = _cfg_int("PROJ_TEMPLATE_HALF", 48)
PROJ_SEARCH_RADIUS = _cfg_int("PROJ_SEARCH_RADIUS", 35)
PROJ_MIN_SCORE = _cfg("PROJ_MIN_SCORE", 0.55)
PROJ_MIN_MARGIN = _cfg("PROJ_MIN_MARGIN", 0.08)
PROJ_FB_MAX = _cfg("PROJ_FB_MAX", 2.5)
PROJ_BAND_AGREE = _cfg("PROJ_BAND_AGREE", 4.0)
PROJ_MIN_CONTRAST = _cfg("PROJ_MIN_CONTRAST", 4.0)


@dataclass
class ProjectionFlowResult:
    ok: bool = False
    dx: float = 0.0
    dx_valid: bool = False
    conf: float = 0.0
    score: float = float("nan")
    margin: float = float("nan")
    fb_err: float = float("nan")
    band_std: float = float("nan")
    rot_hint_deg: float = float("nan")
    rejection_reason: str = ""
    processing_ms: float = 0.0
    peaks: List[Tuple[float, float]] = field(default_factory=list)  # (x, score)
    diag: Dict[str, Any] = field(default_factory=dict)


def column_profile(gray: np.ndarray, y0: int, y1: int) -> np.ndarray:
    y0 = max(0, int(y0))
    y1 = min(int(gray.shape[0]), int(y1))
    if y1 <= y0 + 2:
        return np.zeros((gray.shape[1],), dtype=np.float32)
    return gray[y0:y1, :].astype(np.float32).mean(axis=0)


def _ncc_match_1d(
    prev_prof: np.ndarray,
    cur_prof: np.ndarray,
    center_x: float,
    *,
    half: int,
    search: int,
) -> Tuple[float, float, float, bool]:
    """Return (dx, best_score, margin, hit_boundary)."""
    n = int(prev_prof.shape[0])
    cx = int(round(center_x))
    x0 = max(0, cx - half)
    x1 = min(n, cx + half)
    tmpl = prev_prof[x0:x1]
    if tmpl.size < max(8, half):
        return 0.0, 0.0, 0.0, True
    # Search window in current
    s0 = max(0, x0 - search)
    s1 = min(n, x1 + search)
    window = cur_prof[s0:s1]
    if window.size < tmpl.size + 2:
        return 0.0, 0.0, 0.0, True
    t = tmpl.reshape(1, -1).astype(np.float32)
    w = window.reshape(1, -1).astype(np.float32)
    res = cv2.matchTemplate(w, t, cv2.TM_CCOEFF_NORMED).ravel()
    if res.size < 2:
        return 0.0, 0.0, 0.0, True
    best_i = int(np.argmax(res))
    best = float(res[best_i])
    # second peak away from best
    mask = np.ones_like(res, dtype=bool)
    lo = max(0, best_i - 3)
    hi = min(res.size, best_i + 4)
    mask[lo:hi] = False
    second = float(np.max(res[mask])) if np.any(mask) else -1.0
    margin = best - second
    # dx: matched template left edge relative to original x0
    matched_x0 = s0 + best_i
    dx = float(matched_x0 - x0)
    hit_boundary = best_i <= 1 or best_i >= res.size - 2
    return dx, best, margin, hit_boundary


def estimate_projection_flow(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    *,
    template_half: Optional[int] = None,
    search_radius: Optional[int] = None,
) -> ProjectionFlowResult:
    import time

    t0 = time.perf_counter()
    res = ProjectionFlowResult()
    if prev_gray is None or cur_gray is None:
        res.rejection_reason = "missing_image"
        return res
    if prev_gray.ndim == 3:
        prev_gray = cv2.cvtColor(prev_gray, cv2.COLOR_BGR2GRAY)
    if cur_gray.ndim == 3:
        cur_gray = cv2.cvtColor(cur_gray, cv2.COLOR_BGR2GRAY)
    half = int(template_half if template_half is not None else PROJ_TEMPLATE_HALF)
    search = int(search_radius if search_radius is not None else PROJ_SEARCH_RADIUS)
    h, w = prev_gray.shape[:2]

    # Three horizontal bands for rotation / consistency.
    bands = [
        (int(0.15 * h), int(0.40 * h)),
        (int(0.30 * h), int(0.70 * h)),
        (int(0.55 * h), int(0.85 * h)),
    ]
    # Auto pick textured x locations from mid-band gradient energy.
    mid = column_profile(prev_gray, bands[1][0], bands[1][1])
    grad = np.abs(np.diff(mid, prepend=mid[0]))
    contrast = float(np.std(mid))
    if contrast < float(PROJ_MIN_CONTRAST):
        res.rejection_reason = f"flat_profile_std={contrast:.2f}"
        res.processing_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    # Candidate centers: local maxima of gradient energy, spaced apart.
    centers: List[int] = []
    order = np.argsort(grad)[::-1]
    for idx in order:
        ix = int(idx)
        if ix < half + search or ix >= w - half - search:
            continue
        if any(abs(ix - c) < half for c in centers):
            continue
        centers.append(ix)
        if len(centers) >= 4:
            break
    if not centers:
        res.rejection_reason = "no_textured_centers"
        res.processing_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    band_dxs: List[List[float]] = []
    all_dxs: List[float] = []
    scores: List[float] = []
    margins: List[float] = []
    fb_errs: List[float] = []
    boundary_hits = 0

    for bi, (y0, y1) in enumerate(bands):
        pp = column_profile(prev_gray, y0, y1)
        cp = column_profile(cur_gray, y0, y1)
        bdx: List[float] = []
        for cx in centers:
            dx, sc, mg, bound = _ncc_match_1d(pp, cp, cx, half=half, search=search)
            if bound:
                boundary_hits += 1
            if sc < float(PROJ_MIN_SCORE) or mg < float(PROJ_MIN_MARGIN):
                continue
            # Forward-backward
            dx_b, sc_b, _mg_b, _b2 = _ncc_match_1d(
                cp, pp, cx + dx, half=half, search=search
            )
            fb = abs(dx + dx_b)
            if fb > float(PROJ_FB_MAX):
                continue
            bdx.append(dx)
            all_dxs.append(dx)
            scores.append(sc)
            margins.append(mg)
            fb_errs.append(fb)
            res.peaks.append((float(cx + dx), float(sc)))
        band_dxs.append(bdx)

    if len(all_dxs) < 2:
        res.rejection_reason = f"too_few_matches={len(all_dxs)}"
        res.processing_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    dx_med = float(np.median(all_dxs))
    band_meds = [float(np.median(b)) for b in band_dxs if b]
    band_std = float(np.std(band_meds)) if len(band_meds) >= 2 else 0.0
    # Rotation hint: systematic dx vs band vertical position.
    rot_hint = float("nan")
    if len(band_meds) >= 2:
        ys = np.array([0.275, 0.50, 0.70][: len(band_meds)], dtype=np.float64) * h
        xs = np.array(band_meds, dtype=np.float64)
        if np.std(ys) > 1.0:
            slope = float(np.polyfit(ys - ys.mean(), xs - xs.mean(), 1)[0])
            # dx ≈ -theta * (y - cy) for small theta (rad) → theta ≈ -slope
            rot_hint = float(math.degrees(-slope))

    if band_std > float(PROJ_BAND_AGREE) and not math.isfinite(rot_hint):
        res.rejection_reason = f"band_disagree_std={band_std:.1f}"
        res.processing_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    conf = float(
        np.clip(
            0.35 * min(1.0, float(np.median(scores)))
            + 0.25 * min(1.0, float(np.median(margins)) / 0.2)
            + 0.20 * (1.0 if band_std <= PROJ_BAND_AGREE else 0.3)
            + 0.20 * min(1.0, len(all_dxs) / 6.0),
            0.0,
            1.0,
        )
    )
    res.ok = True
    res.dx = dx_med
    res.dx_valid = conf >= 0.35 and abs(dx_med) <= search
    res.conf = conf if res.dx_valid else 0.0
    res.score = float(np.median(scores))
    res.margin = float(np.median(margins))
    res.fb_err = float(np.median(fb_errs))
    res.band_std = band_std
    res.rot_hint_deg = rot_hint
    if not res.dx_valid:
        res.rejection_reason = "low_conf_or_out_of_range"
    if boundary_hits > len(all_dxs):
        res.rejection_reason = (res.rejection_reason + "+boundary").strip("+")
    res.processing_ms = 1000.0 * (time.perf_counter() - t0)
    res.diag = {
        "n_matches": len(all_dxs),
        "centers": centers,
        "band_meds": band_meds,
        "boundary_hits": boundary_hits,
        "contrast": contrast,
    }
    return res


@dataclass
class ProjectionFlowTracker:
    """Consecutive-frame 1-D projection tracker."""

    prev_gray: Optional[np.ndarray] = None
    prev_frame_id: int = -1
    acc_dx: float = 0.0
    last: Optional[ProjectionFlowResult] = None

    def reset(self, gray: np.ndarray, frame_id: int) -> None:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        self.prev_gray = gray.copy()
        self.prev_frame_id = int(frame_id)
        self.acc_dx = 0.0
        self.last = None

    def process(self, gray: np.ndarray, frame_id: int) -> ProjectionFlowResult:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None:
            self.reset(gray, frame_id)
            r = ProjectionFlowResult(ok=True, dx_valid=False, rejection_reason="new")
            self.last = r
            return r
        if int(frame_id) == int(self.prev_frame_id):
            return self.last or ProjectionFlowResult()
        r = estimate_projection_flow(self.prev_gray, gray)
        if r.ok and r.dx_valid:
            self.acc_dx += float(r.dx)
        self.prev_gray = gray.copy()
        self.prev_frame_id = int(frame_id)
        self.last = r
        return r
