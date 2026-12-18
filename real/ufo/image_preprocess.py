"""Optional preprocessing in front of optical-flow matching.

Baseline is method "none": the grayscale image is passed through unchanged and
feature detection uses that same image. Other methods never resize the frame.

mode "full": detection and Lucas-Kanade both see the enhanced image.
mode "detection_only": features are detected on the enhanced reference, and
Lucas-Kanade runs on the original grayscale pair. The reference enhancement is
cached for as long as the same array object is reused.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

METHODS = (
    "none",
    "unsharp",
    "clahe",
    "bilateral",
    "bilateral_unsharp",
    "clahe_unsharp",
    "gaussian",
)


class Preprocess:
    def __init__(
        self,
        method: str = "none",
        mode: str = "full",
        *,
        alpha: float = 1.0,
        sigma: float = 1.0,
        clip: float = 2.0,
        tile: int = 8,
        d: int = 5,
        sigma_color: float = 30.0,
        sigma_space: float = 5.0,
        blur_sigma: float = 0.8,
    ):
        method = str(method or "none").strip().lower()
        if method not in METHODS:
            raise ValueError(f"unknown preprocess method {method!r}")
        mode = str(mode or "full").strip().lower()
        if mode not in ("full", "detection_only"):
            raise ValueError(f"unknown preprocess mode {mode!r}")
        self.method = method
        self.mode = mode
        self.alpha = float(alpha)
        self.sigma = float(sigma)
        self.clip = float(clip)
        self.tile = int(tile)
        self.d = int(d)
        self.sigma_color = float(sigma_color)
        self.sigma_space = float(sigma_space)
        self.blur_sigma = float(blur_sigma)
        self.times_ms: List[float] = []
        self._cache: Dict[int, np.ndarray] = {}
        self._cache_order: List[int] = []
        self._clahe = None
        self._clahe_key = None

    @classmethod
    def from_drone_config(cls) -> "Preprocess":
        """Live setting. WIFI8K_PREPROCESS=none is the previous baseline."""
        import os

        env = os.environ.get("WIFI8K_PREPROCESS", "").strip().lower()
        if env in ("none", "baseline", "off"):
            return cls("none")
        try:
            import drone_config as dcfg
        except Exception:
            dcfg = None
        if env == "clahe":
            method, mode = "clahe", "detection_only"
            params = {"clip": 1.2, "tile": 8}
        else:
            method = getattr(dcfg, "PREPROCESS", "none") if dcfg else "none"
            mode = getattr(dcfg, "PREPROCESS_MODE", "full") if dcfg else "full"
            params = dict(getattr(dcfg, "PREPROCESS_PARAMS", None) or {}) if dcfg else {}
        keep = {k: params[k] for k in params if k in cls.__init__.__code__.co_varnames}
        return cls(method, mode, **keep)

    @property
    def key(self) -> str:
        if self.method == "none":
            return "none"
        mode = "det" if self.mode == "detection_only" else "full"
        if self.method == "unsharp":
            return f"unsharp_a{self.alpha:g}_s{self.sigma:g}_{mode}"
        if self.method == "clahe":
            return f"clahe_c{self.clip:g}_t{self.tile}_{mode}"
        if self.method == "bilateral":
            return (
                f"bilateral_d{self.d}_c{self.sigma_color:g}_s{self.sigma_space:g}_{mode}"
            )
        if self.method == "bilateral_unsharp":
            return (
                f"bilateral_d{self.d}_c{self.sigma_color:g}_unsharp_a{self.alpha:g}"
                f"_s{self.sigma:g}_{mode}"
            )
        if self.method == "clahe_unsharp":
            return (
                f"clahe_c{self.clip:g}_t{self.tile}_unsharp_a{self.alpha:g}"
                f"_s{self.sigma:g}_{mode}"
            )
        return f"gaussian_s{self.blur_sigma:g}_{mode}"

    def reset_timing(self) -> None:
        self.times_ms.clear()

    def views(
        self, ref_gray: np.ndarray, cur_gray: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Return (flow_ref, flow_cur, detect_ref). detect_ref is None when detection uses flow_ref."""
        if self.method == "none":
            self.times_ms.append(0.0)
            return ref_gray, cur_gray, None
        t0 = time.perf_counter()
        ref_e = self._cached(ref_gray)
        if self.mode == "detection_only":
            # Features come from the enhanced reference. Both LK images stay original.
            self.times_ms.append((time.perf_counter() - t0) * 1000.0)
            return ref_gray, cur_gray, ref_e
        cur_e = self._enhance(cur_gray)
        self.times_ms.append((time.perf_counter() - t0) * 1000.0)
        return ref_e, cur_e, None

    def enhance(self, gray: np.ndarray) -> np.ndarray:
        if self.method == "none":
            return gray
        return self._enhance(gray)

    def _cached(self, gray: np.ndarray) -> np.ndarray:
        key = id(gray)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        out = self._enhance(gray)
        self._cache[key] = out
        self._cache_order.append(key)
        if len(self._cache_order) > 48:
            old = self._cache_order.pop(0)
            self._cache.pop(old, None)
        return out

    def _clahe_op(self):
        key = (self.clip, self.tile)
        if self._clahe is None or self._clahe_key != key:
            self._clahe = cv2.createCLAHE(
                clipLimit=float(self.clip), tileGridSize=(int(self.tile), int(self.tile))
            )
            self._clahe_key = key
        return self._clahe

    def _unsharp(self, gray: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(gray, (5, 5), float(self.sigma))
        sharp = cv2.addWeighted(gray, 1.0 + float(self.alpha), blurred, -float(self.alpha), 0)
        return sharp

    def _bilateral(self, gray: np.ndarray) -> np.ndarray:
        return cv2.bilateralFilter(
            gray, int(self.d), float(self.sigma_color), float(self.sigma_space)
        )

    def _enhance(self, gray: np.ndarray) -> np.ndarray:
        if gray.ndim != 2:
            raise ValueError("preprocess expects a grayscale image")
        method = self.method
        if method == "unsharp":
            out = self._unsharp(gray)
        elif method == "clahe":
            out = self._clahe_op().apply(gray)
        elif method == "bilateral":
            out = self._bilateral(gray)
        elif method == "bilateral_unsharp":
            out = self._unsharp(self._bilateral(gray))
        elif method == "clahe_unsharp":
            out = self._unsharp(self._clahe_op().apply(gray))
        elif method == "gaussian":
            out = cv2.GaussianBlur(gray, (0, 0), float(self.blur_sigma))
        else:
            return gray
        if out.dtype != np.uint8:
            out = np.clip(out, 0, 255).astype(np.uint8)
        if out.shape != gray.shape:
            raise RuntimeError(f"preprocess changed shape {gray.shape} -> {out.shape}")
        return out


def resolve_preprocess(explicit: Optional[Preprocess]) -> Preprocess:
    if explicit is not None:
        return explicit
    return Preprocess.from_drone_config()


def experiment_configs() -> List[Preprocess]:
    """The measured grid. Baseline once; every other method in both modes."""
    out = [Preprocess("none")]
    for alpha in (0.25, 0.5, 1.0, 1.5):
        for sigma in (0.7, 1.0, 1.5):
            for mode in ("full", "detection_only"):
                out.append(Preprocess("unsharp", mode, alpha=alpha, sigma=sigma))
    for clip in (1.2, 2.0, 3.0):
        for tile in (4, 8):
            for mode in ("full", "detection_only"):
                out.append(Preprocess("clahe", mode, clip=clip, tile=tile))
    bilateral = (
        dict(d=5, sigma_color=20.0, sigma_space=4.0),
        dict(d=5, sigma_color=40.0, sigma_space=5.0),
        dict(d=7, sigma_color=50.0, sigma_space=7.0),
    )
    for kw in bilateral:
        for mode in ("full", "detection_only"):
            out.append(Preprocess("bilateral", mode, **kw))
    for alpha in (0.5, 1.0):
        for mode in ("full", "detection_only"):
            out.append(
                Preprocess(
                    "bilateral_unsharp",
                    mode,
                    d=5,
                    sigma_color=25.0,
                    sigma_space=4.0,
                    alpha=alpha,
                    sigma=1.0,
                )
            )
    for clip, alpha in ((2.0, 0.5), (2.0, 1.0), (1.2, 0.5)):
        for mode in ("full", "detection_only"):
            out.append(
                Preprocess(
                    "clahe_unsharp",
                    mode,
                    clip=clip,
                    tile=8,
                    alpha=alpha,
                    sigma=1.0,
                )
            )
    for blur_sigma in (0.6, 1.0):
        for mode in ("full", "detection_only"):
            out.append(Preprocess("gaussian", mode, blur_sigma=blur_sigma))
    return out
