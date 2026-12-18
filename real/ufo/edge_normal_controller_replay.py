#!/usr/bin/env python3
"""Replay edge-normal controller fusion on a recorded wallhover flight.

Uses the same `_run_joint_match` path as live control (joint + optional edge
complement). Compares fused scale availability vs joint-only.

  cd real/ufo && .venv/bin/python edge_normal_controller_replay.py
  cd real/ufo && .venv/bin/python edge_normal_controller_replay.py --always
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import Counter
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from edge_normal_scale_eval import latest_wallhover_flight, load_frame_index
from edge_normal_uncertainty_audit import FLIGHTS, OUT_ROOT, load_eval_csv
import wall_hover_vision as whv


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


def _load_decision_pairs(flight_id: str, *, prefer_eval: bool = False) -> List[Dict[str, str]]:
    """Load (frame, ref) pairs from per_frame eval CSV and/or flight log.csv."""
    eval_csv = os.path.join(OUT_ROOT, flight_id, "per_frame.csv")
    if prefer_eval and os.path.isfile(eval_csv):
        return [r for r in load_eval_csv(eval_csv) if r.get("pair_status") == "ok"]

    log_path = os.path.join(FLIGHTS, flight_id, "log.csv")
    if os.path.isfile(log_path):
        rows = []
        with open(log_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fid = _i(r.get("frame_id"))
                rid = _i(r.get("reference_id"))
                if fid < 0 or rid < 0:
                    continue
                # Prefer rows that actually ran joint matching.
                if r.get("joint_dx") in (None, "") and r.get("joint_raw_dx") in (None, ""):
                    if str(r.get("m_ok") or "") in ("0", "False", "false"):
                        continue
                rows.append(r)
        if rows:
            return rows
    if os.path.isfile(eval_csv):
        return [r for r in load_eval_csv(eval_csv) if r.get("pair_status") == "ok"]
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flight", default=None)
    ap.add_argument("--always", action="store_true", help="Always run edge-normal (diag)")
    ap.add_argument(
        "--sim-logged-joint",
        action="store_true",
        help="Trigger complement using logged joint_scale_valid (flight conditions)",
    )
    ap.add_argument("--max-pairs", type=int, default=0, help="0 = all")
    ap.add_argument("--min-frame-id", type=int, default=None)
    ap.add_argument("--max-frame-id", type=int, default=None)
    args = ap.parse_args()

    flight_id = args.flight or latest_wallhover_flight()
    print(f"Flight: {flight_id}")

    by_id = load_frame_index(os.path.join(FLIGHTS, flight_id, "frames"))
    rows = _load_decision_pairs(flight_id, prefer_eval=bool(args.sim_logged_joint))
    # Deduplicate by (frame_id, reference_id) keeping first
    seen = set()
    pairs = []
    for r in rows:
        fid, rid = _i(r.get("frame_id")), _i(r.get("reference_id"))
        if fid not in by_id or rid not in by_id:
            continue
        if args.min_frame_id is not None and fid < args.min_frame_id:
            continue
        if args.max_frame_id is not None and fid > args.max_frame_id:
            continue
        key = (fid, rid)
        if key in seen:
            continue
        seen.add(key)
        pairs.append(r)
    if args.max_pairs > 0:
        pairs = pairs[: args.max_pairs]
    print(f"Pairs: {len(pairs)}")

    whv.EDGE_NORMAL_SCALE_ENABLE = True
    whv.EDGE_NORMAL_COMPLEMENT = True
    whv.EDGE_NORMAL_ALWAYS = bool(args.always)

    from edge_normal_scale import (
        complement_joint_hit_with_edge_normal,
        controller_edge_config,
        edge_normal_diag_dict,
        estimate_edge_normal_scale,
    )
    from wall_hover_vision import SimilarityPose

    matcher = type("M", (), {})()
    matcher._last_reliable_shift = None
    matcher._last_joint_diag = {}
    matcher._last_edge_normal_diag = {}
    matcher._last_match_fail_reason = ""
    matcher._match_budget_ms = 80.0

    out_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for i, r in enumerate(pairs):
        fid, rid = _i(r.get("frame_id")), _i(r.get("reference_id"))
        ref = cv2.imread(by_id[rid], cv2.IMREAD_GRAYSCALE)
        cur = cv2.imread(by_id[fid], cv2.IMREAD_GRAYSCALE)
        if ref is None or cur is None:
            continue

        # Logged joint validity (from original flight or prior edge eval CSV).
        logged_jv = r.get("joint_scale_valid")
        if logged_jv is None or logged_jv == "":
            logged_jv = r.get("existing_scale_valid")
        logged_joint_valid = str(logged_jv or "0") in ("1", "True", "true")
        logged_dx = _f(r.get("joint_dx"), _f(r.get("existing_dx"), 0.0)) or 0.0
        logged_dy = _f(r.get("joint_dy"), _f(r.get("existing_dy"), 0.0)) or 0.0
        logged_raw_s = _f(r.get("joint_raw_scale"), _f(r.get("existing_raw_scale"), 1.0)) or 1.0

        if args.sim_logged_joint:
            # Simulate controller fusion under recorded joint scale_valid.
            hit = {
                "x": float(logged_dx),
                "y": float(logged_dy),
                "s": float(logged_raw_s if logged_joint_valid else 1.0),
                "raw_s": float(logged_raw_s),
                "scale_valid": bool(logged_joint_valid),
                "scale_available": bool(logged_joint_valid),
                "conf_s": 0.6 if logged_joint_valid else 0.0,
                "method": (
                    "joint_gradient_scale"
                    if logged_joint_valid
                    else "joint_gradient_translation"
                ),
                "pose": SimilarityPose(
                    float(logged_dx),
                    float(logged_dy),
                    float(logged_raw_s if logged_joint_valid else 1.0),
                    0.0,
                ),
            }
            joint_valid = int(logged_joint_valid)
            run_edge = bool(
                args.always or (whv.EDGE_NORMAL_COMPLEMENT and not logged_joint_valid)
            )
            if run_edge and whv.EDGE_NORMAL_SCALE_ENABLE:
                est = estimate_edge_normal_scale(
                    ref,
                    cur,
                    cfg=controller_edge_config(),
                    init_tx=float(logged_dx),
                    init_ty=float(logged_dy),
                )
                hit = complement_joint_hit_with_edge_normal(
                    hit, est, enable_complement=True
                )
                ediag = dict(hit.get("edge_normal_diag") or edge_normal_diag_dict(est))
            else:
                ediag = edge_normal_diag_dict(None)
                ediag["scale_source"] = "joint" if logged_joint_valid else "none"
                if not run_edge:
                    ediag["edge_normal_rejection_reason"] = "skipped_joint_scale_valid"
                hit["edge_normal_diag"] = ediag
            jdiag = {
                "joint_scale_valid": joint_valid,
                "joint_raw_scale": f"{logged_raw_s:.4f}",
                "joint_scale": f"{logged_raw_s:.4f}" if logged_joint_valid else "",
            }
        else:
            hit = whv._run_joint_match(
                matcher,
                ref,
                cur,
                ref_id=rid,
                init_dx=0.0,
                init_dy=0.0,
                init_s=1.0,
                rem=80.0,
                n_det=100,
            )
            jdiag = getattr(matcher, "_last_joint_diag", {}) or {}
            ediag = getattr(matcher, "_last_edge_normal_diag", {}) or {}
            joint_valid = int(jdiag.get("joint_scale_valid") or 0)

        row = {
            "frame_id": fid,
            "reference_id": rid,
            "t": r.get("t") or r.get("t_s") or "",
            "hit_ok": int(hit is not None),
            "logged_joint_scale_valid": int(logged_joint_valid),
            "joint_scale_valid": joint_valid if hit is not None else 0,
            "joint_raw_scale": jdiag.get("joint_raw_scale") or "",
            "joint_scale": jdiag.get("joint_scale") or "",
            "fused_scale": "" if hit is None else f"{float(hit['s']):.6f}",
            "fused_scale_valid": 0 if hit is None else int(bool(hit.get("scale_valid"))),
            "fused_conf_s": "" if hit is None else f"{float(hit.get('conf_s') or 0):.3f}",
            "method": "" if hit is None else str(hit.get("method") or ""),
            "dx": "" if hit is None else f"{float(hit['x']):.3f}",
            "dy": "" if hit is None else f"{float(hit['y']):.3f}",
            "edge_normal_invoked": ediag.get("edge_normal_invoked", 0),
            "edge_normal_scale": ediag.get("edge_normal_scale") or "",
            "edge_normal_scale_valid": ediag.get("edge_normal_scale_valid", 0),
            "edge_normal_direction": ediag.get("edge_normal_direction") or "",
            "edge_normal_direction_valid": ediag.get("edge_normal_direction_valid", 0),
            "edge_normal_scale_sigma": ediag.get("edge_normal_scale_sigma") or "",
            "edge_normal_median_residual": ediag.get("edge_normal_median_residual") or "",
            "edge_normal_ms": ediag.get("edge_normal_ms") or "",
            "edge_normal_rejection_reason": ediag.get("edge_normal_rejection_reason") or "",
            "edge_normal_used": ediag.get("edge_normal_used", 0),
            "scale_source": ediag.get("scale_source") or "",
        }
        out_rows.append(row)
        if i % 25 == 0:
            print(
                f"  [{i}/{len(pairs)}] f{fid}/r{rid} "
                f"joint_v={row['joint_scale_valid']} used={ediag.get('edge_normal_used')} "
                f"fused_s={row['fused_scale']} src={ediag.get('scale_source')}"
            )

    elapsed = time.perf_counter() - t0
    out_dir = os.path.join(OUT_ROOT, flight_id, "controller_replay")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "controller_fusion.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        if out_rows:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)

    n = len(out_rows)
    hit_ok = sum(1 for r in out_rows if int(r["hit_ok"]))
    joint_v = sum(
        1 for r in out_rows if int(r["hit_ok"]) and int(r["joint_scale_valid"])
    )
    logged_jv = sum(1 for r in out_rows if int(r.get("logged_joint_scale_valid") or 0))
    fused_v = sum(1 for r in out_rows if int(r["hit_ok"]) and int(r["fused_scale_valid"]))
    used = sum(1 for r in out_rows if int(r.get("edge_normal_used") or 0))
    invoked = sum(1 for r in out_rows if int(r.get("edge_normal_invoked") or 0))
    dir_v = sum(1 for r in out_rows if int(r.get("edge_normal_direction_valid") or 0))
    sources = Counter(str(r.get("scale_source") or "") for r in out_rows if int(r["hit_ok"]))

    # Scale MAE vs prior edge-normal eval when available
    eval_csv = os.path.join(OUT_ROOT, flight_id, "per_frame.csv")
    mae_vs_eval = None
    if os.path.isfile(eval_csv):
        eval_by = {}
        for r in load_eval_csv(eval_csv):
            if r.get("pair_status") != "ok":
                continue
            eval_by[(_i(r["frame_id"]), _i(r["reference_id"]))] = _f(r.get("new_scale"))
        errs = []
        for r in out_rows:
            if not int(r.get("edge_normal_invoked") or 0):
                continue
            s = _f(r.get("edge_normal_scale"))
            ref_s = eval_by.get((_i(r["frame_id"]), _i(r["reference_id"])))
            if s is None or ref_s is None:
                continue
            errs.append(abs(s - ref_s))
        if errs:
            mae_vs_eval = float(np.mean(errs))

    summary = {
        "flight_id": flight_id,
        "n_pairs": n,
        "n_hit_ok": hit_ok,
        "pct_hit_ok": 100.0 * hit_ok / max(n, 1),
        "pct_joint_scale_valid": 100.0 * joint_v / max(hit_ok, 1),
        "pct_logged_joint_scale_valid": 100.0 * logged_jv / max(n, 1),
        "pct_fused_scale_valid": 100.0 * fused_v / max(hit_ok, 1),
        "n_edge_invoked": invoked,
        "n_edge_used_complement": used,
        "n_edge_direction_valid": dir_v,
        "scale_source_counts": dict(sources),
        "delta_scale_valid_pp": 100.0 * (fused_v - joint_v) / max(hit_ok, 1),
        "elapsed_s": elapsed,
        "ms_per_pair": 1000.0 * elapsed / max(n, 1),
        "edge_scale_mae_vs_prior_eval": mae_vs_eval,
        "edge_normal_always": bool(args.always),
        "sim_logged_joint": bool(args.sim_logged_joint),
        "csv": csv_path,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
