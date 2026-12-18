"""Photometric normalization in front of optical flow.

The original grayscale arrays are never modified. Every method returns a new
current image (and, for local normalization, a new reference). "none" is not
attached to the matcher, so the baseline match path stays unchanged.

Global methods correct the current frame toward the reference. Estimates that
are unstable on a flat image fall back to the original current frame.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

METHODS = (
    "none",
    "mean_shift",
    "mean_std",
    "robust_percentile",
    "robust_affine",
    "local_mean",
    "local_contrast",
)
APPLIES = ("flow", "wide", "both")

# Do not let a dark, flat frame be stretched into noise.
_A_MIN, _A_MAX = 0.55, 1.80
_B_MIN, _B_MAX = -60.0, 60.0
_MIN_SPAN = 8.0


class PhotoNorm:
    def __init__(
        self,
        method: str = "none",
        apply: str = "both",
        *,
        plo: float = 5.0,
        phi: float = 95.0,
        sigma: float = 16.0,
    ):
        method = str(method or "none").strip().lower()
        if method not in METHODS:
            raise ValueError(f"unknown photometric method {method!r}")
        apply = str(apply or "both").strip().lower()
        if apply not in APPLIES:
            raise ValueError(f"unknown photometric apply {apply!r}")
        self.method = method
        self.apply = apply
        self.plo = float(plo)
        self.phi = float(phi)
        self.sigma = float(sigma)
        self.last: dict = {}
        self._ref_cache: dict = {}
        self._ref_order: list = []

    @property
    def key(self) -> str:
        if self.method == "none":
            return "none"
        if self.method == "robust_percentile":
            return f"pct_{self.plo:g}_{self.phi:g}_{self.apply}"
        if self.method in ("local_mean", "local_contrast"):
            return f"{self.method}_s{self.sigma:g}_{self.apply}"
        return f"{self.method}_{self.apply}"

    def applies(self, kind: str) -> bool:
        if self.method == "none":
            return False
        return self.apply == "both" or self.apply == kind

    def correct(
        self,
        ref: np.ndarray,
        cur: np.ndarray,
        motion: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (reference, current) for matching. Inputs are not written."""
        if self.method == "none":
            self.last = {"ok": True, "clipped": 0.0, "a": 1.0, "b": 0.0, "fallback": False}
            return ref, cur
        if self.method == "local_mean":
            return self._local(ref, cur, contrast=False)
        if self.method == "local_contrast":
            return self._local(ref, cur, contrast=True)
        a, b, ok, why = self._fit(ref, cur, motion)
        self.last = {"ok": ok, "a": a, "b": b, "fallback": not ok, "why": why, "clipped": 0.0}
        if not ok:
            return ref, cur
        out, clipped = _apply_gain(cur, a, b)
        self.last["clipped"] = clipped
        return ref, out

    def _fit(self, ref, cur, motion):
        if self.method == "mean_shift":
            b = float(ref.mean() - cur.mean())
            b = float(np.clip(b, _B_MIN, _B_MAX))
            return 1.0, b, True, "mean_shift"
        if self.method == "mean_std":
            std_c = float(cur.std())
            std_r = float(ref.std())
            if std_c < _MIN_SPAN or std_r < 1.0:
                b = float(np.clip(ref.mean() - cur.mean(), _B_MIN, _B_MAX))
                return 1.0, b, True, "mean_only_low_contrast"
            a = std_r / std_c
            a = float(np.clip(a, _A_MIN, _A_MAX))
            b = float(ref.mean() - a * cur.mean())
            b = float(np.clip(b, _B_MIN, _B_MAX))
            return a, b, True, "mean_std"
        if self.method == "robust_percentile":
            r0, r1 = np.percentile(ref, [self.plo, self.phi])
            c0, c1 = np.percentile(cur, [self.plo, self.phi])
            span = float(c1 - c0)
            if span < _MIN_SPAN or float(r1 - r0) < 1.0:
                return 1.0, 0.0, False, "percentile_span"
            a = float(np.clip((r1 - r0) / span, _A_MIN, _A_MAX))
            b = float(np.clip(float(r0) - a * float(c0), _B_MIN, _B_MAX))
            return a, b, True, "percentile"
        if self.method == "robust_affine":
            return _robust_line(ref, cur, motion)
        return 1.0, 0.0, False, "unknown"

    def _local(self, ref, cur, contrast: bool):
        ref_o = self._cached_local(ref, contrast)
        cur_o, clipped = _local_one(cur, self.sigma, contrast)
        self.last = {
            "ok": True,
            "a": 1.0,
            "b": 0.0,
            "fallback": False,
            "why": "local_contrast" if contrast else "local_mean",
            "clipped": clipped,
        }
        return ref_o, cur_o

    def _cached_local(self, ref, contrast: bool):
        key = (id(ref), contrast, self.sigma)
        hit = self._ref_cache.get(key)
        if hit is not None:
            return hit
        out, _ = _local_one(ref, self.sigma, contrast)
        self._ref_cache[key] = out
        self._ref_order.append(key)
        if len(self._ref_order) > 48:
            self._ref_cache.pop(self._ref_order.pop(0), None)
        return out


def _apply_gain(cur: np.ndarray, a: float, b: float):
    raw = cur.astype(np.float32) * np.float32(a) + np.float32(b)
    clipped = float(((raw < 0.0) | (raw > 255.0)).mean())
    out = np.clip(raw, 0, 255).astype(np.uint8)
    if out.shape != cur.shape:
        raise RuntimeError("photometric changed shape")
    return out, clipped


def _local_one(gray: np.ndarray, sigma: float, contrast: bool):
    blur = cv2.GaussianBlur(gray, (0, 0), float(sigma))
    diff = gray.astype(np.float32) - blur.astype(np.float32)
    if contrast:
        var = cv2.GaussianBlur(diff * diff, (0, 0), float(sigma))
        scale = np.maximum(np.sqrt(var), np.float32(_MIN_SPAN))
        raw = diff / scale * np.float32(24.0) + np.float32(128.0)
    else:
        raw = diff + np.float32(128.0)
    clipped = float(((raw < 0.0) | (raw > 255.0)).mean())
    return np.clip(raw, 0, 255).astype(np.uint8), clipped


def _robust_line(ref, cur, motion):
    aligned = cur
    if motion is not None:
        tx, ty = float(motion[0]), float(motion[1])
        if abs(tx) + abs(ty) >= 0.5:
            M = np.float32([[1, 0, -tx], [0, 1, -ty]])
            aligned = cv2.warpAffine(
                cur, M, (cur.shape[1], cur.shape[0]),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
    h, w = ref.shape
    xs, ys = [], []
    gh, gw = 4, 6
    for i in range(gh):
        for j in range(gw):
            y0, y1 = i * h // gh, (i + 1) * h // gh
            x0, x1 = j * w // gw, (j + 1) * w // gw
            r = ref[y0:y1, x0:x1]
            c = aligned[y0:y1, x0:x1]
            if float(r.std()) < _MIN_SPAN or float(c.std()) < _MIN_SPAN:
                continue
            if float((r < 8).mean()) > 0.3 or float((r > 247).mean()) > 0.3:
                continue
            if float((c < 8).mean()) > 0.3 or float((c > 247).mean()) > 0.3:
                continue
            xs.append(float(np.median(c)))
            ys.append(float(np.median(r)))
    if len(xs) < 6:
        return 1.0, 0.0, False, "affine_few_regions"
    x = np.asarray(xs, np.float64)
    y = np.asarray(ys, np.float64)
    rng = np.random.RandomState(0)
    best = None
    for _ in range(40):
        i0, i1 = rng.choice(len(x), 2, replace=False)
        if abs(x[i1] - x[i0]) < 5.0:
            continue
        a = (y[i1] - y[i0]) / (x[i1] - x[i0])
        b = y[i0] - a * x[i0]
        if not (_A_MIN <= a <= _A_MAX) or not (_B_MIN <= b <= _B_MAX):
            continue
        inl = np.abs(a * x + b - y) < 8.0
        n = int(inl.sum())
        if best is None or n > best[0]:
            best = (n, inl)
    if best is None or best[0] < 6:
        return 1.0, 0.0, False, "affine_unstable"
    inl = best[1]
    a, b = np.polyfit(x[inl], y[inl], 1)
    a = float(np.clip(a, _A_MIN, _A_MAX))
    b = float(np.clip(b, _B_MIN, _B_MAX))
    return a, b, True, "affine"


def resolve_photo(explicit: Optional[PhotoNorm] = None) -> Optional[PhotoNorm]:
    """None means the baseline: no normalization object on the matcher."""
    if explicit is not None:
        return None if explicit.method == "none" else explicit
    try:
        import drone_config as dcfg
    except Exception:
        return None
    method = str(getattr(dcfg, "PHOTO_NORM", "none") or "none")
    if method == "none":
        return None
    params = dict(getattr(dcfg, "PHOTO_NORM_PARAMS", None) or {})
    keep = {k: params[k] for k in params if k in ("plo", "phi", "sigma")}
    return PhotoNorm(method, getattr(dcfg, "PHOTO_NORM_APPLY", "both"), **keep)
