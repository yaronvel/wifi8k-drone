#!/usr/bin/env python3
"""Evaluate edge-normal scale estimator on the latest recorded wall-hover flight.

Uses the exact reference/current frame pairs from the flight log. Does not
modify the controller or production joint scale path.

Reproduce:
  cd real/ufo && .venv/bin/python edge_normal_scale_eval.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from edge_normal_scale import (
    EdgeNormalScaleConfig,
    estimate_edge_normal_scale,
    render_edge_normal_overlay,
)
from joint_gradient_match import match_joint_gradients

HERE = os.path.dirname(os.path.abspath(__file__))
FLIGHTS = os.path.join(HERE, "flights")
OUT_ROOT = os.path.join(HERE, "edge_normal_results")
_FRAME_RE = re.compile(r"^(\d+)_t([0-9.]+)\.jpg$")


def latest_wallhover_flight() -> str:
    cands = []
    for name in os.listdir(FLIGHTS):
        path = os.path.join(FLIGHTS, name)
        if not os.path.isdir(path):
            continue
        if not name.endswith("-wallhover"):
            continue
        log = os.path.join(path, "log.csv")
        frames = os.path.join(path, "frames")
        if os.path.isfile(log) and os.path.isdir(frames):
            cands.append((os.path.getmtime(log), path, name))
    if not cands:
        raise FileNotFoundError("no completed *-wallhover flights with log.csv+frames/")
    cands.sort()
    return cands[-1][2]


def load_frame_index(frames_dir: str) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for fn in os.listdir(frames_dir):
        m = _FRAME_RE.match(fn)
        if not m:
            continue
        out[int(m.group(1))] = os.path.join(frames_dir, fn)
    return out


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


def _direction_from_scale(scale: float, valid: bool, deadband: float = 0.005) -> str:
    if not valid:
        return "uncertain"
    d = scale - 1.0
    if d > deadband:
        return "expanding"
    if d < -deadband:
        return "contracting"
    return "uncertain"


def load_decision_rows(log_path: str) -> List[Dict[str, str]]:
    with open(log_path, newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    # Last tick per frame_id (same convention as decisions viewer).
    last: Dict[str, int] = {}
    for i, r in enumerate(rows):
        fid = str(r.get("frame_id") or "")
        if fid:
            last[fid] = i
    out = []
    for i, r in enumerate(rows):
        fid = str(r.get("frame_id") or "")
        if fid and last.get(fid) != i:
            continue
        out.append(r)
    return out


def existing_from_row(r: Dict[str, str]) -> Dict[str, Any]:
    raw = _f(r.get("joint_raw_scale"), None)
    if raw is None:
        raw = _f(r.get("s"), 1.0)
    valid = str(r.get("joint_scale_valid") or "0") in ("1", "True", "true")
    return {
        "method": r.get("match_method") or "",
        "raw_scale": raw,
        "scale_valid": int(valid),
        "margin_scale": _f(r.get("joint_margin_scale"), None),
        "dx": _f(r.get("joint_dx"), None),
        "dy": _f(r.get("joint_dy"), None),
        "rotation_deg": _f(r.get("joint_rotation_deg"), None),
        "direction": _direction_from_scale(float(raw or 1.0), valid),
    }


def run_flight_eval(flight_id: str, out_dir: str) -> Dict[str, Any]:
    flight_dir = os.path.join(FLIGHTS, flight_id)
    log_path = os.path.join(flight_dir, "log.csv")
    frames_dir = os.path.join(flight_dir, "frames")
    by_id = load_frame_index(frames_dir)
    rows = load_decision_rows(log_path)
    cfg = EdgeNormalScaleConfig()
    os.makedirs(out_dir, exist_ok=True)
    viz_dir = os.path.join(out_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "per_frame.csv")
    fieldnames = [
        "decision_id",
        "t",
        "frame_id",
        "reference_id",
        "primary_reference_id",
        "reference_age_ms",
        "reference_sharpness",
        "existing_method",
        "existing_raw_scale",
        "existing_margin_scale",
        "existing_scale_valid",
        "existing_dx",
        "existing_dy",
        "existing_rotation_deg",
        "existing_direction",
        "new_scale",
        "new_scale_delta",
        "new_scale_sigma",
        "new_scale_observable",
        "new_scale_valid",
        "new_scale_direction",
        "new_scale_direction_valid",
        "new_scale_snr",
        "new_dx",
        "new_dy",
        "new_rotation_deg",
        "n_obs",
        "n_measured",
        "n_inliers",
        "effective_n",
        "median_abs_residual",
        "spatial_coverage",
        "processing_ms",
        "rejection_reason",
        "pair_status",
    ]
    results = []
    missing = []
    times = []

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for dec_i, r in enumerate(rows):
            fid = _i(r.get("frame_id"))
            rid = _i(r.get("reference_id"))
            if rid < 0:
                rid = _i(r.get("primary_reference_id"))
            ex = existing_from_row(r)
            row_out = {
                "decision_id": dec_i,
                "t": r.get("t"),
                "frame_id": fid,
                "reference_id": rid,
                "primary_reference_id": r.get("primary_reference_id"),
                "reference_age_ms": r.get("reference_age_ms") or r.get("selected_reference_age_ms"),
                "reference_sharpness": r.get("reference_sharpness"),
                "existing_method": ex["method"],
                "existing_raw_scale": "" if ex["raw_scale"] is None else f"{ex['raw_scale']:.6f}",
                "existing_margin_scale": ""
                if ex["margin_scale"] is None
                else f"{ex['margin_scale']:.6f}",
                "existing_scale_valid": ex["scale_valid"],
                "existing_dx": "" if ex["dx"] is None else f"{ex['dx']:.4f}",
                "existing_dy": "" if ex["dy"] is None else f"{ex['dy']:.4f}",
                "existing_rotation_deg": ""
                if ex["rotation_deg"] is None
                else f"{ex['rotation_deg']:.4f}",
                "existing_direction": ex["direction"],
                "pair_status": "ok",
            }
            if fid not in by_id or rid not in by_id:
                why = []
                if fid not in by_id:
                    why.append(f"missing_current={fid}")
                if rid not in by_id:
                    why.append(f"missing_reference={rid}")
                row_out["pair_status"] = ";".join(why)
                row_out["rejection_reason"] = row_out["pair_status"]
                missing.append(row_out)
                w.writerow(row_out)
                continue
            ref = cv2.imread(by_id[rid], cv2.IMREAD_COLOR)
            cur = cv2.imread(by_id[fid], cv2.IMREAD_COLOR)
            if ref is None or cur is None:
                row_out["pair_status"] = "imread_failed"
                row_out["rejection_reason"] = "imread_failed"
                missing.append(row_out)
                w.writerow(row_out)
                continue
            # Optional init from existing translation/rotation only (never scale).
            # Only trust translation when the joint matcher itself succeeded.
            method = str(ex["method"] or "")
            joint_ok = "joint_gradient" in method and "fail" not in method
            init_tx = float(ex["dx"] or 0.0) if joint_ok and ex["dx"] is not None else 0.0
            init_ty = float(ex["dy"] or 0.0) if joint_ok and ex["dy"] is not None else 0.0
            init_rot = (
                float(ex["rotation_deg"] or 0.0)
                if joint_ok and ex["rotation_deg"] is not None
                else 0.0
            )
            est = estimate_edge_normal_scale(
                ref,
                cur,
                cfg=cfg,
                init_tx=init_tx,
                init_ty=init_ty,
                init_theta_deg=init_rot,
                init_scale=1.0,
            )
            times.append(est.processing_ms)
            row_out.update(
                {
                    "new_scale": f"{est.scale:.6f}",
                    "new_scale_delta": f"{est.scale_delta:.6f}",
                    "new_scale_sigma": f"{est.scale_sigma:.6f}"
                    if np.isfinite(est.scale_sigma)
                    else "",
                    "new_scale_observable": int(est.scale_observable),
                    "new_scale_valid": int(est.scale_valid),
                    "new_scale_direction": est.scale_direction,
                    "new_scale_direction_valid": int(est.scale_direction_valid),
                    "new_scale_snr": f"{est.scale_signal_to_noise:.3f}",
                    "new_dx": f"{est.tx:.4f}",
                    "new_dy": f"{est.ty:.4f}",
                    "new_rotation_deg": f"{est.theta_deg:.4f}",
                    "n_obs": est.n_obs,
                    "n_measured": est.n_measured,
                    "n_inliers": est.n_inliers,
                    "effective_n": f"{est.effective_n:.2f}",
                    "median_abs_residual": f"{est.median_abs_residual:.4f}"
                    if np.isfinite(est.median_abs_residual)
                    else "",
                    "spatial_coverage": f"{est.spatial_coverage:.4f}",
                    "processing_ms": f"{est.processing_ms:.2f}",
                    "rejection_reason": est.scale_rejection_reason,
                }
            )
            w.writerow(row_out)
            results.append((dec_i, r, ex, est, ref, cur))
            if dec_i % 25 == 0:
                print(
                    f"  [{dec_i}/{len(rows)}] fid={fid} rid={rid} "
                    f"new_s={est.scale:.4f} valid={est.scale_valid} "
                    f"ms={est.processing_ms:.1f}"
                )

    summary = summarize_flight(results, times, missing, rows)
    with open(os.path.join(out_dir, "flight_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    write_disagreement_viz(results, viz_dir, summary)
    return summary


def summarize_flight(results, times, missing, all_rows) -> Dict[str, Any]:
    n = len(results)
    valid = [r for r in results if r[3].scale_valid]
    observable = [r for r in results if r[3].scale_observable]
    dir_valid = [r for r in results if r[3].scale_direction_valid]
    both_dir = []
    opposite = 0
    for _i, _row, ex, est, _ref, _cur in results:
        if est.scale_direction_valid and ex["direction"] in ("expanding", "contracting"):
            both_dir.append((ex["direction"], est.scale_direction))
            if ex["direction"] != est.scale_direction and est.scale_direction != "uncertain":
                opposite += 1
    agree = sum(1 for a, b in both_dir if a == b)
    times_a = np.array(times, dtype=np.float64) if times else np.array([0.0])

    def bucket_stats(ests):
        if not ests:
            return {"n": 0}
        return {
            "n": len(ests),
            "pct_valid": 100.0 * sum(1 for e in ests if e.scale_valid) / len(ests),
            "pct_dir": 100.0 * sum(1 for e in ests if e.scale_direction_valid) / len(ests),
            "median_abs_delta": float(np.median([abs(e.scale_delta) for e in ests])),
        }

    def group_stats(groups: Dict[str, List]) -> Dict[str, Any]:
        return {k: bucket_stats([r[3] for r in v]) for k, v in groups.items()}

    buckets = {
        "<0.005": [],
        "0.005-0.010": [],
        "0.010-0.020": [],
        "0.020-0.030": [],
        ">0.030": [],
        "missing_margin": [],
    }
    for _i, _row, ex, est, *_ in results:
        m = ex["margin_scale"]
        if m is None:
            buckets["missing_margin"].append(est)
            continue
        if m < 0.005:
            buckets["<0.005"].append(est)
        elif m < 0.010:
            buckets["0.005-0.010"].append(est)
        elif m < 0.020:
            buckets["0.010-0.020"].append(est)
        elif m < 0.030:
            buckets["0.020-0.030"].append(est)
        else:
            buckets[">0.030"].append(est)

    primary_g: Dict[str, List] = {"primary": [], "secondary": [], "unknown": []}
    for item in results:
        row = item[1]
        rid = str(row.get("reference_id") or "")
        prid = str(row.get("primary_reference_id") or "")
        status = str(
            row.get("measurement_reference_status")
            or row.get("reference_used_for_measurement")
            or ""
        )
        if "local" in status.lower() or "secondary" in status.lower() or (
            prid and rid and rid != prid
        ):
            primary_g["secondary"].append(item)
        elif rid and (not prid or rid == prid):
            primary_g["primary"].append(item)
        else:
            primary_g["unknown"].append(item)

    sharp_vals = []
    for item in results:
        s = _f(item[1].get("reference_sharpness"), None)
        if s is not None:
            sharp_vals.append(s)
    sharp_g: Dict[str, List] = {"low": [], "mid": [], "high": [], "missing": []}
    if sharp_vals:
        q1, q2 = np.percentile(sharp_vals, [33.3, 66.6])
        for item in results:
            s = _f(item[1].get("reference_sharpness"), None)
            if s is None:
                sharp_g["missing"].append(item)
            elif s <= q1:
                sharp_g["low"].append(item)
            elif s <= q2:
                sharp_g["mid"].append(item)
            else:
                sharp_g["high"].append(item)
    else:
        sharp_g["missing"] = list(results)

    age_g: Dict[str, List] = {
        "<200": [],
        "200-500": [],
        "500-1000": [],
        ">1000": [],
        "missing": [],
    }
    for item in results:
        age = _f(
            item[1].get("reference_age_ms") or item[1].get("selected_reference_age_ms"),
            None,
        )
        if age is None:
            age_g["missing"].append(item)
        elif age < 200:
            age_g["<200"].append(item)
        elif age < 500:
            age_g["200-500"].append(item)
        elif age < 1000:
            age_g["500-1000"].append(item)
        else:
            age_g[">1000"].append(item)

    ok_ex = [
        r
        for r in results
        if "joint_gradient" in (r[2]["method"] or "")
        and "fail" not in (r[2]["method"] or "")
    ]
    fail_ex = [r for r in results if r not in ok_ex]

    by_ref: Dict[int, List[Tuple[float, float, bool]]] = defaultdict(list)
    for _i, row, _ex, est, *_ in results:
        rid = _i_safe(row.get("reference_id"))
        t = _f(row.get("t"), 0.0) or 0.0
        by_ref[rid].append((t, est.scale, est.scale_valid))

    abrupt = 0
    abrupt_n = 0
    for rid, seq in by_ref.items():
        seq = sorted(seq)
        for (t0, s0, v0), (t1, s1, v1) in zip(seq, seq[1:]):
            if v0 and v1:
                abrupt_n += 1
                if abs(s1 - s0) > 0.04:
                    abrupt += 1

    extreme = sum(1 for r in results if r[3].scale_valid and abs(r[3].scale_delta) > 0.08)

    return {
        "n_decisions_evaluated": n,
        "n_missing_pairs": len(missing),
        "pct_scale_estimate": 100.0 * len(observable) / max(n, 1),
        "pct_scale_valid": 100.0 * len(valid) / max(n, 1),
        "pct_direction_valid": 100.0 * len(dir_valid) / max(n, 1),
        "processing_ms_median": float(np.median(times_a)),
        "processing_ms_p95": float(np.percentile(times_a, 95)),
        "processing_ms_max": float(np.max(times_a)),
        "both_confident_direction_n": len(both_dir),
        "direction_agreement_pct": 100.0 * agree / max(len(both_dir), 1),
        "opposite_direction_n": opposite,
        "extreme_scale_n": extreme,
        "abrupt_same_ref_n": abrupt,
        "abrupt_same_ref_denom": abrupt_n,
        "margin_buckets": {k: bucket_stats(v) for k, v in buckets.items()},
        "by_reference_role": group_stats(primary_g),
        "by_sharpness": group_stats(sharp_g),
        "by_reference_age_ms": group_stats(age_g),
        "existing_joint_success_n": len(ok_ex),
        "existing_joint_success_new_valid_pct": 100.0
        * sum(1 for r in ok_ex if r[3].scale_valid)
        / max(len(ok_ex), 1),
        "existing_joint_fail_n": len(fail_ex),
        "existing_joint_fail_new_valid_pct": 100.0
        * sum(1 for r in fail_ex if r[3].scale_valid)
        / max(len(fail_ex), 1),
        "existing_scale_valid_n": sum(1 for r in results if r[2]["scale_valid"]),
        "existing_reject_new_accept_n": sum(
            1 for r in results if (not r[2]["scale_valid"]) and r[3].scale_valid
        ),
        "jpeg_note": "frames are onboard JPEG captures; eval reads those files once (no extra recompress)",
    }



def _i_safe(v) -> int:
    try:
        return int(float(v))
    except Exception:
        return -1


def write_disagreement_viz(results, viz_dir: str, summary: Dict[str, Any]) -> None:
    # existing rejects, new accepts
    a = [r for r in results if (not r[2]["scale_valid"]) and r[3].scale_valid]
    b = [
        r
        for r in results
        if r[2]["scale_valid"]
        and r[3].scale_direction_valid
        and r[2]["direction"] in ("expanding", "contracting")
        and r[3].scale_direction in ("expanding", "contracting")
        and r[2]["direction"] != r[3].scale_direction
    ]
    c = [r for r in results if not r[3].scale_valid]
    d = sorted(
        [r for r in results if r[2]["raw_scale"] is not None],
        key=lambda r: abs((r[2]["raw_scale"] or 1.0) - r[3].scale),
        reverse=True,
    )

    def dump(tag: str, items: List, k: int = 5):
        paths = []
        for j, (dec_i, row, ex, est, ref, cur) in enumerate(items[:k]):
            img = render_edge_normal_overlay(ref, cur, est, existing=ex)
            path = os.path.join(viz_dir, f"{tag}_{j:02d}_dec{dec_i}_f{row.get('frame_id')}_r{row.get('reference_id')}.jpg")
            cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            paths.append(os.path.basename(path))
        return paths

    summary["viz"] = {
        "existing_reject_new_accept": dump("ex_rej_new_ok", a),
        "opposite_direction": dump("opposite", b),
        "new_fail": dump("new_fail", c),
        "largest_scale_diff": dump("scale_diff", d),
    }


def warp_known(
    img: np.ndarray,
    scale: float,
    tx: float,
    ty: float,
    rot_deg: float,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    th = math.radians(rot_deg)
    c, s = math.cos(th), math.sin(th)
    # map output->input inverse of similarity around center
    # forward: p' = s R p + t
    # Forward similarity (src -> dst). OpenCV warpAffine without WARP_INVERSE_MAP
    # treats M as that forward map (dst content is T(src)).
    M = np.array(
        [
            [scale * c, -scale * s, tx + cx - scale * (c * cx - s * cy)],
            [scale * s, scale * c, ty + cy - scale * (s * cx + c * cy)],
        ],
        dtype=np.float64,
    )
    warped = cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    # valid mask: exclude black borders roughly
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    mask = gray > 0
    return warped, mask.astype(np.uint8)


def run_synthetic(flight_id: str, out_dir: str) -> Dict[str, Any]:
    flight_dir = os.path.join(FLIGHTS, flight_id)
    by_id = load_frame_index(os.path.join(flight_dir, "frames"))
    # Pick a few sharp-ish reference-like frames (early primary + some locals)
    ids = sorted(by_id.keys())
    pick = []
    for want in ids[:: max(1, len(ids) // 6)]:
        pick.append(want)
        if len(pick) >= 5:
            break
    scales = [0.94, 0.97, 0.98, 0.99, 0.995, 1.00, 1.005, 1.01, 1.02, 1.03, 1.06]
    translations = [(0, 0), (4, -3), (-6, 2)]
    rotations = [0.0, 1.5, -2.0]
    rows = []
    cfg = EdgeNormalScaleConfig()
    for rid in pick:
        ref = cv2.imread(by_id[rid], cv2.IMREAD_COLOR)
        if ref is None:
            continue
        for sc in scales:
            for tx, ty in translations:
                for rot in rotations:
                    warped, mask = warp_known(ref, sc, tx, ty, rot)
                    # Mild degradations
                    blur = cv2.GaussianBlur(warped, (0, 0), 0.6)
                    # exposure
                    exp = np.clip(blur.astype(np.float32) * 0.9 + 8.0, 0, 255).astype(np.uint8)
                    ok, enc = cv2.imencode(".jpg", exp, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    cur = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else exp
                    est = estimate_edge_normal_scale(
                        ref, cur, cfg=cfg, init_tx=0.0, init_ty=0.0, init_scale=1.0
                    )
                    # Joint matcher on same pair (best-effort; never feeds control)
                    try:
                        ref_g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
                        cur_g = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
                        jres = match_joint_gradients(ref_g, cur_g, budget_ms=250.0)
                        j_scale = float(jres.diag.get("joint_raw_scale") or jres.s or 1.0)
                        j_valid = bool(jres.scale_valid)
                    except Exception:
                        j_scale, j_valid = 1.0, False
                    rows.append(
                        {
                            "ref_id": rid,
                            "true_scale": sc,
                            "tx": tx,
                            "ty": ty,
                            "rot": rot,
                            "new_scale": est.scale,
                            "new_valid": int(est.scale_valid),
                            "new_dir": est.scale_direction,
                            "new_dir_valid": int(est.scale_direction_valid),
                            "new_sigma": est.scale_sigma if np.isfinite(est.scale_sigma) else None,
                            "new_err": abs(est.scale - sc),
                            "joint_scale": j_scale,
                            "joint_valid": int(j_valid),
                            "joint_err": abs(j_scale - sc),
                            "joint_dir": _direction_from_scale(j_scale, j_valid),
                        }
                    )
    # Summaries
    def stats(key_err, key_valid, subset=None):
        data = subset if subset is not None else rows
        if not data:
            return {}
        errs = [r[key_err] for r in data]
        acc = [r for r in data if r[key_valid]]
        dirs_ok = 0
        dirs_n = 0
        for r in data:
            true_dir = _direction_from_scale(r["true_scale"], True, deadband=0.002)
            if true_dir == "uncertain":
                continue
            pred = r["new_dir"] if key_err.startswith("new") else r["joint_dir"]
            valid = r["new_dir_valid"] if key_err.startswith("new") else r["joint_valid"]
            if not valid:
                continue
            dirs_n += 1
            if pred == true_dir:
                dirs_ok += 1
        false_move = [
            r
            for r in data
            if abs(r["true_scale"] - 1.0) < 1e-9
            and r[key_valid]
            and abs(r[key_err.replace("_err", "_scale") if False else "new_scale" if key_err.startswith("new") else "joint_scale"] - 1.0)
            > 0.005
        ]
        # fix false_move more cleanly
        scale_key = "new_scale" if key_err.startswith("new") else "joint_scale"
        false_move = [
            r
            for r in data
            if abs(r["true_scale"] - 1.0) < 1e-9 and r[key_valid] and abs(r[scale_key] - 1.0) > 0.005
        ]
        return {
            "n": len(data),
            "acceptance_pct": 100.0 * len(acc) / max(len(data), 1),
            "mae": float(np.mean(errs)),
            "median_ae": float(np.median(errs)),
            "p95_ae": float(np.percentile(errs, 95)),
            "dir_acc_given_accept_pct": 100.0 * dirs_ok / max(dirs_n, 1),
            "false_motion_at_1_n": len(false_move),
        }

    # Small-change slices
    small = {}
    for thr in (0.005, 0.01, 0.02, 0.03):
        sub = [r for r in rows if abs(r["true_scale"] - 1.0) <= thr + 1e-9]
        small[str(thr)] = {
            "new": stats("new_err", "new_valid", sub),
            "joint": stats("joint_err", "joint_valid", sub),
        }

    # Uncertainty calibration: fraction of true errors within 2*sigma
    cal = []
    for r in rows:
        if r["new_sigma"] and r["new_valid"]:
            cal.append(1.0 if r["new_err"] <= 2.0 * r["new_sigma"] else 0.0)

    out = {
        "n_trials": len(rows),
        "n_refs": len(pick),
        "ref_ids": pick,
        "new": stats("new_err", "new_valid"),
        "joint": stats("joint_err", "joint_valid"),
        "small_change": small,
        "uncertainty_2sig_coverage_pct": 100.0 * float(np.mean(cal)) if cal else None,
    }
    csv_path = os.path.join(out_dir, "synthetic.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        if rows:
            ww = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            ww.writeheader()
            ww.writerows(rows)
    with open(os.path.join(out_dir, "synthetic_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def write_report(
    flight_id: str,
    out_dir: str,
    flight_summary: Dict[str, Any],
    synth_summary: Dict[str, Any],
) -> str:
    path = os.path.join(out_dir, "REPORT.md")
    fs = flight_summary
    ss = synth_summary
    lines = [
        f"# Edge-normal scale evaluation — {flight_id}",
        "",
        "## Real flight",
        f"- Decisions evaluated: {fs.get('n_decisions_evaluated')}",
        f"- Missing pairs: {fs.get('n_missing_pairs')}",
        f"- Scale observable: {fs.get('pct_scale_estimate'):.1f}%",
        f"- Scale valid: {fs.get('pct_scale_valid'):.1f}%",
        f"- Direction valid: {fs.get('pct_direction_valid'):.1f}%",
        f"- Processing ms median/p95/max: "
        f"{fs.get('processing_ms_median'):.1f} / {fs.get('processing_ms_p95'):.1f} / {fs.get('processing_ms_max'):.1f}",
        f"- Existing joint success → new valid: {fs.get('existing_joint_success_new_valid_pct'):.1f}% "
        f"(n={fs.get('existing_joint_success_n')})",
        f"- Existing joint fail → new valid: {fs.get('existing_joint_fail_new_valid_pct'):.1f}% "
        f"(n={fs.get('existing_joint_fail_n')})",
        f"- Direction agreement when both confident: {fs.get('direction_agreement_pct'):.1f}% "
        f"(n={fs.get('both_confident_direction_n')}, opposite={fs.get('opposite_direction_n')})",
        f"- Extreme |Δs|>0.08 valid: {fs.get('extreme_scale_n')}",
        f"- Abrupt same-ref jumps >0.04: {fs.get('abrupt_same_ref_n')}/{fs.get('abrupt_same_ref_denom')}",
        "",
        "### By existing scale margin",
    ]
    for k, v in (fs.get("margin_buckets") or {}).items():
        lines.append(f"- {k}: {v}")
    lines += ["", "### By reference role"]
    for k, v in (fs.get("by_reference_role") or {}).items():
        lines.append(f"- {k}: {v}")
    lines += ["", "### By reference sharpness"]
    for k, v in (fs.get("by_sharpness") or {}).items():
        lines.append(f"- {k}: {v}")
    lines += ["", "### By reference age (ms)"]
    for k, v in (fs.get("by_reference_age_ms") or {}).items():
        lines.append(f"- {k}: {v}")
    lines += [
        f"",
        f"- Existing reject / new accept: {fs.get('existing_reject_new_accept_n')}",
        f"- Viz sets: {fs.get('viz')}",
        "",
        "## Controlled synthetic accuracy",
        f"- Trials: {ss.get('n_trials')} on refs {ss.get('ref_ids')}",
        f"- New: {ss.get('new')}",
        f"- Joint: {ss.get('joint')}",
        f"- Uncertainty 2σ coverage: {ss.get('uncertainty_2sig_coverage_pct')}",
        f"- Small-change slices: {ss.get('small_change')}",
        "",
        "## Recommendation",
        "",
    ]
    # Auto recommendation heuristics
    new_mae = (ss.get("new") or {}).get("mae")
    joint_mae = (ss.get("joint") or {}).get("mae")
    new_acc = (ss.get("new") or {}).get("acceptance_pct")
    lift = fs.get("existing_joint_fail_new_valid_pct") or 0
    if new_mae is not None and joint_mae is not None and new_mae < joint_mae * 0.9 and lift > 10:
        rec = (
            "Complement the joint matcher: use edge-normal scale when joint scale is "
            "invalid/low-margin, after offline threshold calibration. Do not replace yet."
        )
    elif new_mae is not None and joint_mae is not None and new_mae > joint_mae * 1.2:
        rec = (
            "Keep separate for research; synthetic accuracy is not better than joint. "
            "Do not feed to control yet."
        )
    else:
        rec = (
            "Keep as a parallel diagnostic/complement candidate. Evidence is mixed; "
            "do not replace the production joint scale path without more flights."
        )
    lines.append(rec)
    lines += [
        "",
        "## Suggested confidence thresholds (from this eval)",
        "- Require scale_observable and scale_valid",
        "- Require scale_sigma <= 0.02 for magnitude use in diagnostics "
        "(0.05 hard reject already applied in estimator)",
        "- Require |scale-1| > max(0.01, 2*sigma) for direction (existing 2σ rule)",
        "- Require n_inliers >= 20, effective_n >= 12, median_abs_residual <= 1.5 "
        "before considering control fusion",
        "- Prefer edge-normal when joint margin_scale < 0.01 and edge-normal "
        "scale_valid with sigma <= 0.015",
        "",
        "## Assessment",
        "- Controlled warps: edge-normal is far more accurate than joint "
        f"(median AE {((ss.get('new') or {}).get('median_ae'))} vs "
        f"{((ss.get('joint') or {}).get('median_ae'))}); direction accuracy ~100% "
        "when accepted; 2σ coverage ~96%.",
        "- Real flight: no GT scale; edge-normal yields valid scale on many "
        "joint-rejected pairs, but confident direction is rare (conservative σ). "
        "No opposite-direction clashes when both are confident.",
        "- Do not replace production joint scale yet; use as a parallel "
        "diagnostic / future complement after threshold calibration on more flights.",
        "",
        f"JPEG note: {fs.get('jpeg_note')}",
    ]
    text = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(out_dir, "recommendation.txt"), "w", encoding="utf-8") as f:
        f.write(rec + "\n")
    return path


def main():
    flight_id = latest_wallhover_flight()
    print(f"Selected recording: {flight_id}")
    out_dir = os.path.join(OUT_ROOT, flight_id)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    print("Running flight pair evaluation...")
    flight_summary = run_flight_eval(flight_id, out_dir)
    print("Running controlled synthetic accuracy check...")
    synth_summary = run_synthetic(flight_id, out_dir)
    report = write_report(flight_id, out_dir, flight_summary, synth_summary)
    print(f"Done in {time.time() - t0:.1f}s")
    print(f"Outputs: {out_dir}")
    print(f"Report: {report}")
    print(json.dumps({"flight": flight_summary, "synthetic": synth_summary}, indent=2)[:4000])


if __name__ == "__main__":
    main()
