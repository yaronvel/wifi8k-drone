#!/usr/bin/env python3
"""Log-polar (Fourier–Mellin) phase correlation for dx, dy, scale.

Independent research comparison vs edge-normal / joint. Does not modify control.

Algorithm:
  1. FFT magnitude (translation-invariant) + soft radial high-pass
  2. Log-polar remap about FFT center; phaseCorrelate → spectrum scale
  3. Image scale = 1 / spectrum_scale; rotation locked to 0 (wall-hover)
  4. Undo scale about image center; Cartesian phaseCorrelate → dx, dy

Convention (matches joint / edge-normal / warp_known):
  positive dx/dy = feature displacement of current vs reference (content moved right/down).

Reproduce (latest flight, UI decision/frame window takeoff→212 by default):
  cd real/ufo && .venv/bin/python log_polar_phase_corr.py --max-frame-id 212 --from-takeoff
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from edge_normal_scale_eval import (
    latest_wallhover_flight,
    load_frame_index,
)
from edge_normal_uncertainty_audit import FLIGHTS, OUT_ROOT, load_eval_csv
from edge_normal_analysis_to_frame import first_takeoff_frame


@dataclass
class LogPolarResult:
    ok: bool
    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    rotation_deg: float = 0.0
    response_logpolar: float = 0.0
    response_trans: float = 0.0
    processing_ms: float = 0.0
    rejection_reason: str = ""


def _to_gray_f32(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        g = img
    return g.astype(np.float32)


def _hann2d(h: int, w: int) -> np.ndarray:
    return np.outer(np.hanning(h).astype(np.float32), np.hanning(w).astype(np.float32))


def _prep(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    g = g - float(g.mean())
    return (g * _hann2d(*g.shape)).astype(np.float32)


def _fft_logmag_highpass(gray: np.ndarray) -> np.ndarray:
    """Translation-invariant log-magnitude spectrum with soft radial high-pass."""
    h, w = gray.shape
    f = np.fft.fftshift(np.fft.fft2(_prep(gray)))
    mag = np.abs(f)
    yy, xx = np.ogrid[:h, :w]
    cyi, cxi = h // 2, w // 2
    rr = np.sqrt(((yy - cyi) / max(h / 2.0, 1.0)) ** 2 + ((xx - cxi) / max(w / 2.0, 1.0)) ** 2)
    # Soft high-pass: suppress DC/low-freq that dominate log-polar correlation
    hp = 1.0 / (1.0 + np.exp(-(rr - 0.05) / 0.02))
    return np.log1p(mag * hp).astype(np.float32)


def _to_log_polar(mag: np.ndarray, out_h: int, out_w: int, max_r: float) -> np.ndarray:
    h, w = mag.shape
    # FFT shift places DC at pixel (w//2, h//2)
    polar = cv2.warpPolar(
        mag,
        (out_w, out_h),
        (float(w // 2), float(h // 2)),
        max_r,
        flags=cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR + cv2.WARP_FILL_OUTLIERS,
    )
    return polar.astype(np.float32)


def estimate_log_polar_similarity(
    ref_bgr: np.ndarray,
    cur_bgr: np.ndarray,
    *,
    polar_h: int = 256,
    polar_w: int = 256,
    lock_rotation: bool = True,
) -> LogPolarResult:
    """Estimate similarity (dx, dy, scale) via Fourier–Mellin log-polar phase corr."""
    t0 = time.perf_counter()
    ref = _to_gray_f32(ref_bgr)
    cur = _to_gray_f32(cur_bgr)
    if ref.shape != cur.shape:
        cur = cv2.resize(cur, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)

    h, w = ref.shape
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    max_r = min(cx, cy) * 0.9
    if polar_w <= 1 or max_r <= 1:
        return LogPolarResult(
            False,
            rejection_reason="bad_geometry",
            processing_ms=1000.0 * (time.perf_counter() - t0),
        )

    try:
        mag_r = _fft_logmag_highpass(ref)
        mag_c = _fft_logmag_highpass(cur)
        lp_r = _to_log_polar(mag_r, polar_h, polar_w, max_r)
        lp_c = _to_log_polar(mag_c, polar_h, polar_w, max_r)
        win = _hann2d(polar_h, polar_w)
        shift, resp_lp = cv2.phaseCorrelate(
            np.ascontiguousarray(lp_r * win),
            np.ascontiguousarray(lp_c * win),
        )
        d_log_r = float(shift[0])
        d_angle = float(shift[1])

        # WARP_POLAR_LOG: column x ↔ log(rho), rho = max_r^(x/(W-1))
        # Image scale s contracts FFT by 1/s → spectrum_scale = exp(Δlog), image_scale = 1/s_spec
        dlog = (d_log_r / float(polar_w - 1)) * math.log(max_r)
        spectrum_scale = math.exp(dlog)
        if not (0.2 < spectrum_scale < 5.0):
            return LogPolarResult(
                False,
                rejection_reason=f"spectrum_scale={spectrum_scale:.3f}",
                response_logpolar=float(resp_lp),
                processing_ms=1000.0 * (time.perf_counter() - t0),
            )
        image_scale = 1.0 / spectrum_scale

        if lock_rotation:
            rotation_deg = 0.0
        else:
            rotation_deg = (d_angle / float(polar_h)) * 360.0
            rotation_deg = (rotation_deg + 180.0) % 360.0 - 180.0
            # FFT magnitude is 180°-periodic
            if rotation_deg > 90.0:
                rotation_deg -= 180.0
            elif rotation_deg < -90.0:
                rotation_deg += 180.0

        # Undo scale (+ optional rot) about image center, then Cartesian phase corr
        M = cv2.getRotationMatrix2D((cx, cy), -rotation_deg, 1.0 / image_scale)
        cur_u = cv2.warpAffine(
            cur, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        shift_t, resp_t = cv2.phaseCorrelate(_prep(ref), _prep(cur_u))
        # phaseCorrelate(ref, cur) returns content displacement of cur vs ref
        dx = float(shift_t[0])
        dy = float(shift_t[1])

        ok = bool(resp_lp > 0.05 and resp_t > 0.05 and 0.5 <= image_scale <= 1.5)
        reason = ""
        if resp_lp <= 0.05:
            reason = f"weak_logpolar_resp={resp_lp:.3f}"
        elif resp_t <= 0.05:
            reason = f"weak_trans_resp={resp_t:.3f}"
        elif not (0.5 <= image_scale <= 1.5):
            reason = f"scale_range={image_scale:.3f}"

        return LogPolarResult(
            ok=ok,
            dx=dx,
            dy=dy,
            scale=float(image_scale),
            rotation_deg=float(rotation_deg),
            response_logpolar=float(resp_lp),
            response_trans=float(resp_t),
            processing_ms=1000.0 * (time.perf_counter() - t0),
            rejection_reason=reason,
        )
    except Exception as exc:
        return LogPolarResult(
            False,
            rejection_reason=f"exception:{exc}",
            processing_ms=1000.0 * (time.perf_counter() - t0),
        )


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-frame-id", type=int, default=212)
    ap.add_argument("--min-frame-id", type=int, default=None)
    ap.add_argument("--from-takeoff", action="store_true", default=True)
    ap.add_argument("--no-from-takeoff", action="store_true")
    ap.add_argument("--all-pairs", action="store_true", help="Ignore frame window; all OK pairs")
    args = ap.parse_args()

    flight_id = latest_wallhover_flight()
    from_takeoff = args.from_takeoff and not args.no_from_takeoff
    takeoff_fid = first_takeoff_frame(flight_id) if from_takeoff else None
    min_fid = args.min_frame_id
    if not args.all_pairs:
        if min_fid is None and takeoff_fid is not None:
            min_fid = takeoff_fid
        if min_fid is None:
            min_fid = 0
        max_fid = int(args.max_frame_id)
    else:
        min_fid, max_fid = -10**9, 10**9

    print(f"Selected recording: {flight_id}")
    print(f"Window frame_id {min_fid}..{max_fid}" + (" [takeoff]" if takeoff_fid else ""))

    out_dir = os.path.join(
        OUT_ROOT,
        flight_id,
        "log_polar_compare" if args.all_pairs else f"log_polar_f{min_fid}_to_f{max_fid}",
    )
    os.makedirs(out_dir, exist_ok=True)

    rows_all = load_eval_csv(os.path.join(OUT_ROOT, flight_id, "per_frame.csv"))
    rows = []
    for r in rows_all:
        if r.get("pair_status") != "ok":
            continue
        fid = _i(r.get("frame_id"))
        if fid < min_fid or fid > max_fid:
            continue
        rows.append(r)
    print(f"Pairs: {len(rows)}")

    by_id = load_frame_index(os.path.join(FLIGHTS, flight_id, "frames"))
    out_rows = []
    for i, r in enumerate(rows):
        fid, rid = _i(r.get("frame_id")), _i(r.get("reference_id"))
        if fid not in by_id or rid not in by_id:
            continue
        ref = cv2.imread(by_id[rid], cv2.IMREAD_COLOR)
        cur = cv2.imread(by_id[fid], cv2.IMREAD_COLOR)
        if ref is None or cur is None:
            continue
        lp = estimate_log_polar_similarity(ref, cur)
        # per_frame.csv from edge_normal_scale_eval stores joint as existing_*
        en_s = _f(r.get("new_scale"), 1.0)
        en_dx = _f(r.get("new_dx"), 0.0)
        en_dy = _f(r.get("new_dy"), 0.0)
        j_s = _f(r.get("existing_raw_scale"), None)
        if j_s is None:
            j_s = _f(r.get("joint_raw_scale"), None)
        j_dx = _f(r.get("existing_dx"), None)
        if j_dx is None:
            j_dx = _f(r.get("joint_dx"), None)
        j_dy = _f(r.get("existing_dy"), None)
        if j_dy is None:
            j_dy = _f(r.get("joint_dy"), None)
        j_valid = r.get("existing_scale_valid") or r.get("joint_scale_valid")
        row_out = {
            "decision_id": r.get("decision_id"),
            "frame_id": fid,
            "reference_id": rid,
            "t": r.get("t"),
            "lp_ok": int(lp.ok),
            "lp_dx": f"{lp.dx:.4f}",
            "lp_dy": f"{lp.dy:.4f}",
            "lp_scale": f"{lp.scale:.6f}",
            "lp_rotation_deg": f"{lp.rotation_deg:.4f}",
            "lp_resp_logpolar": f"{lp.response_logpolar:.4f}",
            "lp_resp_trans": f"{lp.response_trans:.4f}",
            "lp_ms": f"{lp.processing_ms:.2f}",
            "lp_reject": lp.rejection_reason,
            "edge_dx": "" if en_dx is None else f"{en_dx:.4f}",
            "edge_dy": "" if en_dy is None else f"{en_dy:.4f}",
            "edge_scale": f"{en_s:.6f}",
            "edge_scale_valid": r.get("new_scale_valid"),
            "joint_dx": "" if j_dx is None else f"{j_dx:.4f}",
            "joint_dy": "" if j_dy is None else f"{j_dy:.4f}",
            "joint_scale": "" if j_s is None else f"{j_s:.6f}",
            "joint_scale_valid": j_valid,
            "d_scale_lp_minus_edge": f"{lp.scale - en_s:.6f}",
            "d_dx_lp_minus_edge": f"{lp.dx - (en_dx or 0):.4f}",
            "d_dy_lp_minus_edge": f"{lp.dy - (en_dy or 0):.4f}",
            "d_dx_lp_minus_joint": "" if j_dx is None else f"{lp.dx - j_dx:.4f}",
            "d_dy_lp_minus_joint": "" if j_dy is None else f"{lp.dy - j_dy:.4f}",
        }
        out_rows.append(row_out)
        if i % 10 == 0:
            print(
                f"  [{i}/{len(rows)}] f{fid}/r{rid} lp_s={lp.scale:.4f} "
                f"edge_s={en_s:.4f} lp_dx={lp.dx:.1f} edge_dx={en_dx} ok={lp.ok}"
            )

    csv_path = os.path.join(out_dir, "log_polar_vs_edge.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        if out_rows:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)

    def collect(key_lp, key_other, *, ok_only=True, non_identity=False):
        xs, ys = [], []
        for r in out_rows:
            if ok_only and not int(r["lp_ok"]):
                continue
            if non_identity and _i(r["frame_id"]) == _i(r["reference_id"]):
                continue
            a, b = _f(r.get(key_lp)), _f(r.get(key_other))
            if a is None or b is None:
                continue
            xs.append(a)
            ys.append(b)
        if not xs:
            return {}
        xa, ya = np.array(xs), np.array(ys)
        err = xa - ya
        corr = None
        if len(xs) > 2 and float(np.std(xa)) > 1e-12 and float(np.std(ya)) > 1e-12:
            corr = float(np.corrcoef(xa, ya)[0, 1])
        return {
            "n": len(xs),
            "mae": float(np.mean(np.abs(err))),
            "median_ae": float(np.median(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err * err))),
            "corr": corr,
            "lp_median": float(np.median(xa)),
            "other_median": float(np.median(ya)),
        }

    n_identity = sum(1 for r in out_rows if _i(r["frame_id"]) == _i(r["reference_id"]))
    summary = {
        "flight_id": flight_id,
        "min_frame_id": min_fid,
        "max_frame_id": max_fid if not args.all_pairs else None,
        "n_pairs": len(out_rows),
        "n_identity_pairs": n_identity,
        "n_lp_ok": sum(1 for r in out_rows if int(r["lp_ok"])),
        "n_lp_ok_non_identity": sum(
            1
            for r in out_rows
            if int(r["lp_ok"]) and _i(r["frame_id"]) != _i(r["reference_id"])
        ),
        "scale_lp_vs_edge_ok": collect("lp_scale", "edge_scale"),
        "scale_lp_vs_edge_ok_non_id": collect(
            "lp_scale", "edge_scale", non_identity=True
        ),
        "scale_lp_vs_joint_ok": collect("lp_scale", "joint_scale"),
        "dx_lp_vs_edge_ok": collect("lp_dx", "edge_dx"),
        "dx_lp_vs_edge_ok_non_id": collect("lp_dx", "edge_dx", non_identity=True),
        "dy_lp_vs_edge_ok": collect("lp_dy", "edge_dy"),
        "dy_lp_vs_edge_ok_non_id": collect("lp_dy", "edge_dy", non_identity=True),
        "dx_lp_vs_joint_ok": collect("lp_dx", "joint_dx"),
        "dy_lp_vs_joint_ok": collect("lp_dy", "joint_dy"),
        "dx_lp_vs_joint_ok_non_id": collect("lp_dx", "joint_dx", non_identity=True),
        "dy_lp_vs_joint_ok_non_id": collect("lp_dy", "joint_dy", non_identity=True),
        "lp_processing_ms_median": float(
            np.median([_f(r["lp_ms"], 0) for r in out_rows])
        )
        if out_rows
        else None,
    }

    def dir_of(s, thr=0.01):
        d = s - 1.0
        if d > thr:
            return "expanding"
        if d < -thr:
            return "contracting"
        return "uncertain"

    both = 0
    agree = 0
    for r in out_rows:
        if not int(r["lp_ok"]):
            continue
        a = dir_of(_f(r["lp_scale"], 1.0))
        b = dir_of(_f(r["edge_scale"], 1.0))
        if a == "uncertain" or b == "uncertain":
            continue
        both += 1
        if a == b:
            agree += 1
    summary["scale_direction_agreement_n"] = both
    summary["scale_direction_agreement_pct"] = 100.0 * agree / max(both, 1)

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = np.array([_f(r["t"], 0) for r in out_rows], dtype=np.float64)
        lp_s = np.array([_f(r["lp_scale"], np.nan) for r in out_rows])
        ed_s = np.array([_f(r["edge_scale"], np.nan) for r in out_rows])
        j_s = np.array([_f(r["joint_scale"], np.nan) for r in out_rows])
        fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        axes[0].plot(t, ed_s, "o-", ms=3, label="edge-normal")
        axes[0].plot(t, lp_s, "s-", ms=3, label="log-polar")
        axes[0].plot(t, j_s, "^-", ms=3, alpha=0.7, label="joint (logged)")
        axes[0].axhline(1.0, color="k", lw=0.5)
        axes[0].set_ylabel("scale")
        axes[0].legend(fontsize=8)
        axes[0].set_title("Log-polar vs edge-normal vs joint scale")
        axes[0].grid(True, alpha=0.3)

        lp_dx = np.array([_f(r["lp_dx"], np.nan) for r in out_rows])
        ed_dx = np.array([_f(r["edge_dx"], np.nan) for r in out_rows])
        j_dx = np.array([_f(r["joint_dx"], np.nan) for r in out_rows])
        axes[1].plot(t, ed_dx, "o-", ms=3, label="edge dx")
        axes[1].plot(t, lp_dx, "s-", ms=3, label="lp dx")
        axes[1].plot(t, j_dx, "^-", ms=3, alpha=0.7, label="joint dx")
        axes[1].legend(fontsize=8)
        axes[1].set_ylabel("dx (px)")
        axes[1].grid(True, alpha=0.3)

        lp_dy = np.array([_f(r["lp_dy"], np.nan) for r in out_rows])
        ed_dy = np.array([_f(r["edge_dy"], np.nan) for r in out_rows])
        j_dy = np.array([_f(r["joint_dy"], np.nan) for r in out_rows])
        axes[2].plot(t, ed_dy, "o-", ms=3, label="edge dy")
        axes[2].plot(t, lp_dy, "s-", ms=3, label="lp dy")
        axes[2].plot(t, j_dy, "^-", ms=3, alpha=0.7, label="joint dy")
        axes[2].legend(fontsize=8)
        axes[2].set_ylabel("dy (px)")
        axes[2].set_xlabel("t (s)")
        axes[2].grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "log_polar_compare.png"), dpi=140)
        plt.close(fig)
    except Exception as exc:
        print("plot skipped:", exc)

    print(json.dumps(summary, indent=2))
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
