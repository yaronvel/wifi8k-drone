"""Non-blocking edge-normal worker for consecutive-frame scale.

LK publishes dx/dy on the primary path. Scale (s) is maintained by multiplying
consecutive ds values:
- The worker compares the last accepted frame to the latest submitted frame
  (dropped frames in between are fine; ds then covers the gap).
- While a result is outstanding, LK+Sim2 hops (clamped to ±2%) fill ds.
- When an edge ds returns, LK hops on that covered interval are ignored and s
  is rebuilt as s_prev × edge_ds × LK hops after the edge frame.

Maximum one pending request (latest wins). Completed consecutive results are
queued until applied so an intermediate ds is not lost. Results are tagged with
frame / reference IDs, generation, and the previous-frame id of the pair.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from collections import deque
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class EdgeNormalRequest:
    frame_id: int
    reference_id: int
    reference_generation: int
    capture_t: float
    ref_gray: np.ndarray
    cur_gray: np.ndarray
    lk_scale: float = 1.0
    init_tx: float = 0.0
    init_ty: float = 0.0
    init_theta_deg: float = 0.0
    submitted_mono: float = field(default_factory=time.monotonic)


@dataclass
class EdgeNormalAsyncResult:
    frame_id: int
    reference_id: int
    reference_generation: int
    capture_t: float
    lk_scale: float = 1.0
    scale: float = 1.0
    scale_valid: bool = False
    conf_s: float = 0.0
    processing_ms: float = 0.0
    rejection_reason: str = ""
    diag: Dict[str, Any] = field(default_factory=dict)
    completed_mono: float = 0.0
    prev_frame_id: int = -1
    ds_available: bool = False


class EdgeNormalAsyncWorker:
    """Dedicated background worker; never blocks the LK primary path."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending: Optional[EdgeNormalRequest] = None
        self._latest: Optional[EdgeNormalAsyncResult] = None
        self._ready: deque = deque()
        self._stop = False
        self._busy = False
        self._discarded = 0
        self._completed = 0
        self._applied_frame_id: int = -1
        self._chain_gray: Optional[np.ndarray] = None
        self._chain_frame_id: int = -1
        self._chain_generation: int = -1
        self._thread = threading.Thread(
            target=self._loop, name="edge_normal_async", daemon=True
        )
        self._thread.start()

    def seed_consecutive_chain(
        self,
        gray: np.ndarray,
        frame_id: int,
        reference_generation: int,
    ) -> None:
        """Start a new consecutive-ds chain at this frame (usually a new reference)."""
        g = np.ascontiguousarray(np.asarray(gray).copy())
        with self._lock:
            self._chain_gray = g
            self._chain_frame_id = int(frame_id)
            self._chain_generation = int(reference_generation)
            self._pending = None
            self._latest = None
            self._ready.clear()
            self._applied_frame_id = -1

    def ensure_consecutive_chain(
        self,
        gray: np.ndarray,
        frame_id: int,
        reference_generation: int,
    ) -> None:
        """Seed the chain if this generation has no previous frame yet."""
        with self._lock:
            same = (
                self._chain_gray is not None
                and int(self._chain_generation) == int(reference_generation)
            )
        if not same and gray is not None:
            self.seed_consecutive_chain(gray, frame_id, reference_generation)

    def submit(
        self,
        *,
        frame_id: int,
        reference_id: int,
        reference_generation: int,
        capture_t: float,
        ref_gray: np.ndarray,
        cur_gray: np.ndarray,
        lk_scale: float = 1.0,
        init_tx: float = 0.0,
        init_ty: float = 0.0,
        init_theta_deg: float = 0.0,
    ) -> None:
        """Queue at most one request; prefer the latest. Never blocks callers long."""
        req = EdgeNormalRequest(
            frame_id=int(frame_id),
            reference_id=int(reference_id),
            reference_generation=int(reference_generation),
            capture_t=float(capture_t),
            ref_gray=np.ascontiguousarray(ref_gray.copy()),
            cur_gray=np.ascontiguousarray(cur_gray.copy()),
            lk_scale=float(lk_scale) if np.isfinite(lk_scale) and lk_scale > 1e-6 else 1.0,
            init_tx=float(init_tx),
            init_ty=float(init_ty),
            init_theta_deg=float(init_theta_deg),
        )
        with self._cv:
            if self._pending is not None:
                self._discarded += 1
            self._pending = req
            self._cv.notify()

    def poll(
        self,
        *,
        current_frame_id: int,
        reference_id: int,
        reference_generation: int,
        current_capture_t: float,
        max_age_ms: float = 250.0,
        max_age_frames: int = 12,
    ) -> Optional[EdgeNormalAsyncResult]:
        """Return the oldest compatible unapplied result, or None (never blocks)."""
        del max_age_ms, max_age_frames  # consecutive ds is applied whenever it returns
        with self._lock:
            while self._ready:
                res = self._ready[0]
                if int(res.frame_id) <= int(self._applied_frame_id):
                    self._ready.popleft()
                    continue
                if int(res.reference_id) != int(reference_id):
                    self._ready.popleft()
                    continue
                if int(res.reference_generation) != int(reference_generation):
                    self._ready.popleft()
                    continue
                age_frames = int(current_frame_id) - int(res.frame_id)
                if age_frames < 0:
                    return None
                return res
            return None

    def mark_applied(self, frame_id: int) -> None:
        with self._lock:
            self._applied_frame_id = int(frame_id)
            while self._ready and int(self._ready[0].frame_id) <= int(frame_id):
                self._ready.popleft()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "busy": int(self._busy),
                "pending": int(self._pending is not None),
                "completed": int(self._completed),
                "discarded": int(self._discarded),
                "applied_frame_id": int(self._applied_frame_id),
                "latest_frame_id": int(self._latest.frame_id) if self._latest else -1,
                "latest_valid": int(bool(self._latest and self._latest.scale_valid)),
            }

    def shutdown(self, timeout: float = 1.0) -> None:
        with self._cv:
            self._stop = True
            self._pending = None
            self._cv.notify()
        self._thread.join(timeout=timeout)

    def _loop(self) -> None:
        # Reduce OpenCV thread contention with the LK primary path.
        try:
            import cv2

            cv2.setNumThreads(1)
        except Exception:
            pass
        while True:
            with self._cv:
                while self._pending is None and not self._stop:
                    self._cv.wait(timeout=0.2)
                if self._stop and self._pending is None:
                    return
                req = self._pending
                self._pending = None
                self._busy = True
            if req is None:
                continue
            prev_gray, prev_id = self._take_chain_prev(req)
            result = self._run(req, prev_gray=prev_gray, prev_frame_id=prev_id)
            with self._lock:
                self._latest = result
                self._ready.append(result)
                self._completed += 1
                self._busy = False

    def _take_chain_prev(
        self, req: EdgeNormalRequest
    ) -> Tuple[Optional[np.ndarray], int]:
        """Return the previous chain frame, then advance the chain to ``req``."""
        with self._lock:
            if int(req.reference_generation) != int(self._chain_generation):
                prev_gray = None
                prev_id = -1
            else:
                prev_gray = None if self._chain_gray is None else self._chain_gray
                prev_id = int(self._chain_frame_id)
            # Advance even when the estimate later fails so the next pair starts here.
            self._chain_gray = np.ascontiguousarray(req.cur_gray.copy())
            self._chain_frame_id = int(req.frame_id)
            self._chain_generation = int(req.reference_generation)
            return prev_gray, prev_id

    def _run(
        self,
        req: EdgeNormalRequest,
        *,
        prev_gray: Optional[np.ndarray] = None,
        prev_frame_id: int = -1,
    ) -> EdgeNormalAsyncResult:
        t0 = time.perf_counter()
        out = EdgeNormalAsyncResult(
            frame_id=req.frame_id,
            reference_id=req.reference_id,
            reference_generation=req.reference_generation,
            capture_t=req.capture_t,
            lk_scale=float(req.lk_scale),
            prev_frame_id=int(prev_frame_id),
        )
        if prev_gray is None or int(prev_frame_id) < 0:
            out.rejection_reason = "consecutive_chain_start"
            out.processing_ms = 1000.0 * (time.perf_counter() - t0)
            out.completed_mono = time.monotonic()
            return out
        if int(prev_frame_id) == int(req.frame_id):
            out.rejection_reason = "consecutive_same_frame"
            out.processing_ms = 1000.0 * (time.perf_counter() - t0)
            out.completed_mono = time.monotonic()
            return out
        try:
            from edge_normal_scale import (
                edge_normal_conf_s,
                edge_normal_diag_dict,
                estimate_edge_normal_scale,
            )

            est = estimate_edge_normal_scale(
                prev_gray,
                req.cur_gray,
                init_tx=float(req.init_tx),
                init_ty=float(req.init_ty),
                init_theta_deg=float(req.init_theta_deg),
                init_scale=1.0,
            )
            diag = edge_normal_diag_dict(est)
            out.diag = diag
            out.processing_ms = float(getattr(est, "processing_ms", 0.0) or 0.0)
            scale = float(getattr(est, "scale", 1.0) or 1.0) if est is not None else 1.0
            fitted = est is not None and (
                int(getattr(est, "n_measured", 0) or 0) > 0
                or int(getattr(est, "n_inliers", 0) or 0) > 0
                or bool(getattr(est, "scale_valid", False))
            )
            if fitted and np.isfinite(scale) and scale > 1e-6:
                # Keep ds even when confidence gates fail (conf_s may be 0).
                out.scale = float(scale)
                out.ds_available = True
                out.scale_valid = bool(getattr(est, "scale_valid", False))
                out.conf_s = float(edge_normal_conf_s(est)) if est is not None else 0.0
                if not out.scale_valid:
                    out.rejection_reason = str(
                        getattr(est, "scale_rejection_reason", "") or "edge_normal_invalid"
                    )
            else:
                out.rejection_reason = str(
                    getattr(est, "scale_rejection_reason", "") or "edge_normal_invalid"
                )
        except Exception as exc:
            out.rejection_reason = f"exception:{exc}"
            out.processing_ms = 1000.0 * (time.perf_counter() - t0)
        out.completed_mono = time.monotonic()
        return out


# Consecutive LK hop scales (frame N-1 → N) retained for catching up a late edge result.
LK_SCALE_DELTA_MAX = 32
SCALE_REL_HIST_MAX = 48

# Max |Δs|/s per LK frame for published control scale and hop propagation.
# Edge-normal updates are not subject to this cap (they use EDGE_ASYNC_MAX_REL_STEP).
LK_SCALE_MAX_REL_STEP = 0.02


def _clamp_hop_scale(delta: float) -> float:
    d = float(delta)
    if not np.isfinite(d) or d <= 1e-6:
        return 1.0
    # Bound single-hop ratios so a bad LK frame cannot explode control s (±2%).
    lim = 1.0 + float(LK_SCALE_MAX_REL_STEP)
    return float(min(lim, max(1.0 / lim, d)))


def clamp_lk_scale_step(prev, s, *, max_rel: float = LK_SCALE_MAX_REL_STEP) -> float:
    """Clamp published scale to prev×(1±max_rel). Identity if prev unknown."""
    try:
        s_f = float(s)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(s_f) or s_f <= 1e-6:
        return 1.0
    if prev is None:
        return float(s_f)
    try:
        p = float(prev)
    except (TypeError, ValueError):
        return float(s_f)
    if not np.isfinite(p) or p <= 1e-6:
        return float(s_f)
    lo = p * (1.0 - float(max_rel))
    hi = p * (1.0 + float(max_rel))
    if s_f < lo:
        return float(lo)
    if s_f > hi:
        return float(hi)
    return float(s_f)


def record_lk_scale_delta(store: Any, *, frame_id: int, delta: float) -> None:
    """Append LK frame-to-frame scale hop for ``frame_id`` (maxlen LK_SCALE_DELTA_MAX)."""
    fid = int(frame_id)
    if fid < 0:
        return
    hop = _clamp_hop_scale(delta)
    ring = getattr(store, "_lk_scale_deltas", None)
    if ring is None or not hasattr(ring, "append"):
        ring = deque(maxlen=int(LK_SCALE_DELTA_MAX))
        try:
            store._lk_scale_deltas = ring
        except Exception:
            return
    # Replace duplicate frame_id (reprocess) rather than double-counting.
    if ring and int(ring[-1][0]) == fid:
        ring[-1] = (fid, hop)
        return
    if any(int(f) == fid for f, _ in ring):
        keep = deque(
            ((f, d) for f, d in ring if int(f) != fid),
            maxlen=int(LK_SCALE_DELTA_MAX),
        )
        keep.append((fid, hop))
        try:
            store._lk_scale_deltas = keep
        except Exception:
            pass
        return
    ring.append((fid, hop))


def clear_lk_scale_deltas(store: Any) -> None:
    ring = getattr(store, "_lk_scale_deltas", None)
    if ring is not None:
        try:
            ring.clear()
        except Exception:
            try:
                store._lk_scale_deltas = None
            except Exception:
                pass
    clear_lk_xy_deltas(store)
    clear_scale_rel_hist(store)


def record_scale_at_frame(store: Any, *, frame_id: int, s: float) -> None:
    """Remember integrated relative scale after updating ``frame_id``."""
    fid = int(frame_id)
    try:
        s_f = float(s)
    except (TypeError, ValueError):
        return
    if fid < 0 or not np.isfinite(s_f) or s_f <= 1e-6:
        return
    ring = getattr(store, "_scale_rel_hist", None)
    if ring is None or not hasattr(ring, "append"):
        ring = deque(maxlen=int(SCALE_REL_HIST_MAX))
        try:
            store._scale_rel_hist = ring
        except Exception:
            return
    if ring and int(ring[-1][0]) == fid:
        ring[-1] = (fid, float(s_f))
        return
    ring.append((fid, float(s_f)))
    try:
        store._last_control_scale_fid = fid
    except Exception:
        pass


def scale_at_frame(store: Any, frame_id: int) -> Optional[float]:
    """Integrated relative scale stored for ``frame_id``, if still in the ring."""
    fid = int(frame_id)
    ring = getattr(store, "_scale_rel_hist", None) or ()
    for f, s in reversed(list(ring)):
        if int(f) == fid:
            try:
                s_f = float(s)
            except (TypeError, ValueError):
                return None
            if np.isfinite(s_f) and s_f > 1e-6:
                return float(s_f)
            return None
    return None


def clear_scale_rel_hist(store: Any) -> None:
    ring = getattr(store, "_scale_rel_hist", None)
    if ring is not None:
        try:
            ring.clear()
        except Exception:
            try:
                store._scale_rel_hist = None
            except Exception:
                pass
    try:
        store._last_control_scale_fid = -1
    except Exception:
        pass


# Consecutive LK hop translations (frame N-1 → N), same window as scale hops.
# Used to coast ctrl XY when LK-vs-ref fails until a new reference is acquired.
LK_XY_DELTA_MAX = int(LK_SCALE_DELTA_MAX)
LK_XY_HOP_CLAMP_PX = 80.0


def _clamp_hop_xy(dx: float, dy: float) -> Tuple[float, float]:
    lim = float(LK_XY_HOP_CLAMP_PX)
    try:
        x = float(dx)
    except (TypeError, ValueError):
        x = 0.0
    try:
        y = float(dy)
    except (TypeError, ValueError):
        y = 0.0
    if not np.isfinite(x):
        x = 0.0
    if not np.isfinite(y):
        y = 0.0
    if lim > 0.0:
        x = float(max(-lim, min(lim, x)))
        y = float(max(-lim, min(lim, y)))
    return x, y


def record_lk_xy_delta(
    store: Any, *, frame_id: int, dx: float, dy: float
) -> None:
    """Append LK frame-to-frame translation hop for ``frame_id`` (maxlen 10)."""
    fid = int(frame_id)
    if fid < 0:
        return
    hop_dx, hop_dy = _clamp_hop_xy(dx, dy)
    ring = getattr(store, "_lk_xy_deltas", None)
    if ring is None or not hasattr(ring, "append"):
        ring = deque(maxlen=int(LK_XY_DELTA_MAX))
        try:
            store._lk_xy_deltas = ring
        except Exception:
            return
    entry = (fid, hop_dx, hop_dy)
    if ring and int(ring[-1][0]) == fid:
        ring[-1] = entry
        return
    if any(int(f) == fid for f, _dx, _dy in ring):
        keep = deque(
            ((f, x, y) for f, x, y in ring if int(f) != fid),
            maxlen=int(LK_XY_DELTA_MAX),
        )
        keep.append(entry)
        try:
            store._lk_xy_deltas = keep
        except Exception:
            pass
        return
    ring.append(entry)


def clear_lk_xy_deltas(store: Any) -> None:
    ring = getattr(store, "_lk_xy_deltas", None)
    if ring is not None:
        try:
            ring.clear()
        except Exception:
            try:
                store._lk_xy_deltas = None
            except Exception:
                pass


def last_lk_xy_delta(store: Any) -> Optional[Tuple[float, float]]:
    """Most recent recorded consecutive-frame (Δx, Δy), or None if empty."""
    ring = getattr(store, "_lk_xy_deltas", None) or ()
    if not ring:
        return None
    try:
        _fid, dx, dy = ring[-1]
        return _clamp_hop_xy(dx, dy)
    except Exception:
        return None


def sum_lk_xy_deltas_after(
    store: Any,
    *,
    after_frame_id: int,
    current_frame_id: int,
) -> Tuple[float, float, int]:
    """Sum of LK XY hops for frames (after_frame_id, current_frame_id]."""
    after_f = int(after_frame_id)
    cur_f = int(current_frame_id)
    if cur_f <= after_f:
        return 0.0, 0.0, 0
    ring = getattr(store, "_lk_xy_deltas", None) or ()
    by_id = {int(f): (float(dx), float(dy)) for f, dx, dy in ring}
    sx = sy = 0.0
    n = 0
    for fid in range(after_f + 1, cur_f + 1):
        pair = by_id.get(fid)
        if pair is None:
            continue
        dx, dy = _clamp_hop_xy(pair[0], pair[1])
        sx += dx
        sy += dy
        n += 1
    return float(sx), float(sy), int(n)


def lk_delta_product_after(
    store: Any,
    *,
    edge_frame_id: int,
    current_frame_id: int,
) -> Tuple[float, int]:
    """Product of LK hops for frames (edge_frame_id, current_frame_id].

    Missing hops are skipped (treated as 1.0). Returns (product, n_hops_applied).
    """
    edge_f = int(edge_frame_id)
    cur_f = int(current_frame_id)
    if cur_f <= edge_f:
        return 1.0, 0
    ring = getattr(store, "_lk_scale_deltas", None) or ()
    by_id = {int(f): float(d) for f, d in ring}
    prod = 1.0
    n = 0
    for fid in range(edge_f + 1, cur_f + 1):
        d = by_id.get(fid)
        if d is None:
            continue
        prod *= _clamp_hop_scale(d)
        n += 1
    if not np.isfinite(prod) or prod <= 1e-6:
        return 1.0, n
    return float(prod), int(n)


def propagate_edge_scale(
    *,
    edge_scale: float,
    lk_scale_at_edge: float,
    lk_scale_now: float,
) -> float:
    """Legacy absolute-LK ratio catch-up (fallback when the hop ring is empty).

    s_now ≈ s_edge * (lk_now / lk_edge).
    """
    s_e = float(edge_scale)
    lk_e = float(lk_scale_at_edge)
    lk_n = float(lk_scale_now)
    if not np.isfinite(s_e) or s_e <= 1e-6:
        return 1.0
    if (
        np.isfinite(lk_e)
        and np.isfinite(lk_n)
        and lk_e > 1e-6
        and lk_n > 1e-6
        and abs(lk_n / lk_e - 1.0) < 0.5  # reject absurd hops
    ):
        return float(s_e * (lk_n / lk_e))
    return float(s_e)


def propagate_edge_scale_with_lk_deltas(
    store: Any,
    *,
    edge_scale: float,
    edge_frame_id: int,
    current_frame_id: int,
    lk_scale_at_edge: float = 1.0,
    lk_scale_now: float = 1.0,
) -> Tuple[float, str, int]:
    """Catch up edge@X to now: s = edge_X × Π LK Δs(X+1..now).

    Falls back to absolute LK ratio when no hops are recorded yet.
    """
    s_e = float(edge_scale)
    if not np.isfinite(s_e) or s_e <= 1e-6:
        return 1.0, "invalid_edge", 0
    age = int(current_frame_id) - int(edge_frame_id)
    if age <= 0:
        return float(s_e), "exact_frame", 0
    prod, n = lk_delta_product_after(
        store, edge_frame_id=edge_frame_id, current_frame_id=current_frame_id
    )
    if n > 0:
        return float(s_e * prod), "lk_frame_deltas", int(n)
    # Cold start / empty ring: keep previous absolute-ratio behaviour.
    return (
        float(
            propagate_edge_scale(
                edge_scale=s_e,
                lk_scale_at_edge=lk_scale_at_edge,
                lk_scale_now=lk_scale_now,
            )
        ),
        "lk_scale_ratio",
        0,
    )


def apply_consecutive_edge_ds(
    store: Any,
    *,
    ds: float,
    prev_frame_id: int,
    edge_frame_id: int,
    current_frame_id: int,
    held: Optional[float] = None,
) -> Tuple[float, str, int]:
    """Rebuild s after a consecutive edge ds: ignore LK on (prev, edge], then catch up.

    s_now = s[prev] × ds × Π LK hops(edge+1 .. now)
    """
    ds_f = float(ds)
    if not np.isfinite(ds_f) or ds_f <= 1e-6:
        base = 1.0 if held is None else float(held)
        return float(base), "invalid_edge_ds", 0

    prev_id = int(prev_frame_id)
    edge_id = int(edge_frame_id)
    cur_id = int(current_frame_id)
    s_prev = scale_at_frame(store, prev_id) if prev_id >= 0 else None
    how = "history"
    if s_prev is None:
        try:
            base = 1.0 if held is None else float(held)
        except (TypeError, ValueError):
            base = 1.0
        if not np.isfinite(base) or base <= 1e-6:
            base = 1.0
        last_fid = getattr(store, "_last_control_scale_fid", None)
        try:
            last_i = int(last_fid) if last_fid is not None else -1
        except (TypeError, ValueError):
            last_i = -1
        if prev_id >= 0 and last_i > prev_id:
            prod, n = lk_delta_product_after(
                store, edge_frame_id=prev_id, current_frame_id=last_i
            )
            if n > 0 and np.isfinite(prod) and prod > 1e-6:
                s_prev = float(base) / float(prod)
                how = "undo_lk"
            else:
                s_prev = float(base)
                how = "held"
        else:
            s_prev = float(base)
            how = "held"

    s_edge = float(s_prev) * ds_f
    if edge_id >= 0 and np.isfinite(s_edge) and s_edge > 1e-6:
        # Keep s at the edge frame so a later consecutive pair can start here.
        record_scale_at_frame(store, frame_id=edge_id, s=float(s_edge))
    s = float(s_edge)
    prod_after, n_after = lk_delta_product_after(
        store, edge_frame_id=edge_id, current_frame_id=cur_id
    )
    if n_after > 0:
        s *= float(prod_after)
        how = how + "+lk_after"
    if not np.isfinite(s) or s <= 1e-6:
        base = 1.0 if held is None else float(held)
        return float(base), "invalid_rebuilt_s", int(n_after)
    return float(s), how, int(n_after)


_WORKER: Optional[EdgeNormalAsyncWorker] = None
_WORKER_LOCK = threading.Lock()


def get_edge_normal_worker() -> EdgeNormalAsyncWorker:
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None:
            _WORKER = EdgeNormalAsyncWorker()
        return _WORKER


def shutdown_edge_normal_worker() -> None:
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is not None:
            _WORKER.shutdown()
            _WORKER = None
