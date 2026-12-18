#!/usr/bin/env python3
"""Evaluate direction-only acceptance policies for edge-normal scale.

Does not change temporal baseline, reference selection, uncertainty math, or
the flight controller. Preserves strict scale_valid; sweeps direction-only gates.

Reproduce:
  cd real/ufo && .venv/bin/python edge_normal_direction_policy_eval.py
"""
from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from edge_normal_scale import (
    EdgeNormalScaleConfig,
    EdgeNormalScaleResult,
    _params_to_scale_theta,
    _transform_points_normals,
    apply_direction_policy,
    estimate_edge_normal_scale,
    measure_normal_displacements,
    preprocess_edge_field,
    select_edge_observations,
)
from edge_normal_scale_eval import (
    existing_from_row,
    latest_wallhover_flight,
    load_frame_index,
)
from edge_normal_uncertainty_audit import (
    CURATED_DOOR_EDGES,
    CURATED_LOW_CONFIDENCE,
    curated_landmark_scale,
    landmark_scale,
)

HERE = os.path.dirname(os.path.abspath(__file__))
FLIGHTS = os.path.join(HERE, "flights")
OUT_ROOT = os.path.join(HERE, "edge_normal_results")

RESIDUAL_GRID = [2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
SIGMA_GRID = [0.75, 1.0, 1.5, 2.0]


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


@dataclass
class SpatialStability:
    n_regions: int
    n_subset_observable: int
    n_expand: int
    n_contract: int
    n_uncertain: int
    agree_frac: float
    scale_min: float
    scale_max: float
    scale_range: float
    depends_on_single_region: bool
    dominant_direction: str
    note: str


def load_per_frame(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def spatial_direction_stability(
    ref_bgr: np.ndarray,
    cur_bgr: np.ndarray,
    *,
    init_tx: float = 0.0,
    init_ty: float = 0.0,
    init_theta_deg: float = 0.0,
    cfg: Optional[EdgeNormalScaleConfig] = None,
    min_significance: float = 1.5,
) -> Tuple[EdgeNormalScaleResult, SpatialStability]:
    """Full fit + leave-one-region-out direction agreement (observable subsets only)."""
    cfg = cfg or EdgeNormalScaleConfig()
    result = estimate_edge_normal_scale(
        ref_bgr,
        cur_bgr,
        cfg=cfg,
        init_tx=init_tx,
        init_ty=init_ty,
        init_theta_deg=init_theta_deg,
        init_scale=1.0,
    )
    ref_g, gx, gy, mag = preprocess_edge_field(ref_bgr, cfg)
    cur_g, _, _, _ = preprocess_edge_field(cur_bgr, cfg)
    h, w = ref_g.shape
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    obs = result.observations or select_edge_observations(gx, gy, mag, cfg)
    if not obs:
        return result, SpatialStability(
            0, 0, 0, 0, 0, 0.0, float("nan"), float("nan"), float("nan"), False, "uncertain", "no_obs"
        )

    pred_xy, pred_n = _transform_points_normals(
        obs, cx, cy, result.tx, result.ty, result.a, result.b
    )
    # Ensure measurements present
    if all(o.confidence <= 0 and o.rejected for o in obs):
        measure_normal_displacements(
            ref_g, cur_g, obs, pred_xy=pred_xy, pred_n=pred_n, cfg=cfg
        )

    region_ids = sorted({o.region_id for o in obs if not o.rejected and o.confidence > 0})
    subset_dirs: List[str] = []
    subset_scales: List[float] = []
    for leave in region_ids:
        keep = [
            o
            for o in obs
            if (not o.rejected)
            and o.confidence > 0
            and o.region_id != leave
            and o.weight > 0
        ]
        if len(keep) < 6:
            continue
        rows, dvec, wvec = [], [], []
        for idx, o in enumerate(obs):
            if o.rejected or o.confidence <= 0 or o.weight <= 0:
                continue
            if o.region_id == leave:
                continue
            xi, yi = o.x - cx, o.y - cy
            px, py = pred_xy[idx]
            d_abs = o.nx * (px - o.x) + o.ny * (py - o.y) + o.di
            rows.append([o.nx, o.ny, o.nx * xi + o.ny * yi, o.ny * xi - o.nx * yi])
            dvec.append(d_abs)
            wvec.append(max(o.weight, 1e-6))
        if len(rows) < 6:
            continue
        A = np.asarray(rows, np.float64)
        d = np.asarray(dvec, np.float64)
        ww = np.asarray(wvec, np.float64)
        # Observability of scale after eliminating translation (Schur on a,b)
        At, Ap = A[:, :2], A[:, 2:4]
        Gtt = At.T @ (At * ww[:, None])
        Gtp = At.T @ (Ap * ww[:, None])
        Gpp = Ap.T @ (Ap * ww[:, None])
        try:
            S = Gpp - Gtp.T @ np.linalg.pinv(Gtt, rcond=1e-8) @ Gtp
            v = np.array([1.0 + result.a, result.b], dtype=np.float64)
            vn = float(np.linalg.norm(v)) or 1.0
            v = v / vn
            info = float(v @ S @ v)
        except np.linalg.LinAlgError:
            continue
        if info < cfg.min_scale_info:
            continue  # unobservable subset — skip, do not require agreement
        try:
            sw = np.sqrt(ww)
            p, _, _, _ = np.linalg.lstsq(A * sw[:, None], d * sw, rcond=None)
            s_lo, _ = _params_to_scale_theta(float(p[2]), float(p[3]))
        except np.linalg.LinAlgError:
            continue
        subset_scales.append(s_lo)
        dlt = s_lo - 1.0
        # Use full-fit sigma as significance reference for subset direction label
        sig = result.scale_sigma if np.isfinite(result.scale_sigma) else 0.02
        if dlt > min_significance * sig:
            subset_dirs.append("expanding")
        elif dlt < -min_significance * sig:
            subset_dirs.append("contracting")
        else:
            subset_dirs.append("uncertain")

    n_obs_sub = len(subset_dirs)
    n_exp = sum(1 for d in subset_dirs if d == "expanding")
    n_con = sum(1 for d in subset_dirs if d == "contracting")
    n_unc = sum(1 for d in subset_dirs if d == "uncertain")
    directed = [d for d in subset_dirs if d != "uncertain"]
    if directed:
        dom = Counter(directed).most_common(1)[0][0]
        agree = sum(1 for d in directed if d == dom) / len(directed)
    else:
        dom = "uncertain"
        agree = 0.0
    smin = float(min(subset_scales)) if subset_scales else float("nan")
    smax = float(max(subset_scales)) if subset_scales else float("nan")
    # Single-region dependence: removing one region flips the dominant directed label
    depends = False
    if n_obs_sub >= 3 and directed:
        # If agreement < 1 among directed subsets, direction depends on which region left out
        depends = agree < 0.999 and (n_exp > 0 and n_con > 0)
    note = ""
    if n_obs_sub == 0:
        note = "no_observable_subsets"
    elif n_exp > 0 and n_con > 0:
        note = "conflicting_subset_directions"
    elif agree >= 0.999 and directed:
        note = "stable"
    else:
        note = "weak_or_uncertain_subsets"

    stab = SpatialStability(
        n_regions=len(region_ids),
        n_subset_observable=n_obs_sub,
        n_expand=n_exp,
        n_contract=n_con,
        n_uncertain=n_unc,
        agree_frac=float(agree),
        scale_min=smin,
        scale_max=smax,
        scale_range=float(smax - smin) if subset_scales else float("nan"),
        depends_on_single_region=bool(depends),
        dominant_direction=dom,
        note=note,
    )
    return result, stab


def classify_residual_cause(
    result: EdgeNormalScaleResult, stab: SpatialStability
) -> str:
    """Heuristic residual cause for large-|Δ| rejects."""
    med = result.median_abs_residual
    rms = result.rms_residual
    if not np.isfinite(med):
        return "unknown"
    # Poor matches: few measured / many rejected observations
    n_rej = sum(1 for o in result.observations if o.rejected)
    n_all = max(len(result.observations), 1)
    rej_frac = n_rej / n_all
    if rej_frac > 0.55 or result.n_measured < 20:
        return "poor_matches"
    if stab.note == "conflicting_subset_directions" or (
        stab.n_expand > 0 and stab.n_contract > 0
    ):
        return "systematic_geometric_disagreement"
    if np.isfinite(rms) and rms > 1.5 * max(med, 1e-6) and med > 3.0:
        return "mixed_heavy_tails"
    if med > 4.0 and stab.agree_frac >= 0.999 and stab.dominant_direction != "uncertain":
        return "random_or_bias_with_stable_direction"
    if med > 3.0:
        return "elevated_residual_unclear"
    return "near_threshold"


def landmark_direction(scale: float, deadband: float = 0.005) -> str:
    d = scale - 1.0
    if d > deadband:
        return "expanding"
    if d < -deadband:
        return "contracting"
    return "uncertain"


def eval_policy_on_rows(
    enriched: List[Dict[str, Any]],
    *,
    max_residual: float,
    min_sig: float,
    landmarks_hi: Dict[Tuple[int, int], Any],
    landmarks_lo: Dict[Tuple[int, int], Any],
) -> Dict[str, Any]:
    n = len(enriched)
    accepted = []
    for e in enriched:
        r = e["result"]
        apply_direction_policy(
            r,
            require_scale_valid=False,
            max_median_residual=max_residual,
            min_significance=min_sig,
        )
        # Also require spatial stability when we have it: do not accept if subsets conflict
        stab: Optional[SpatialStability] = e.get("stability")
        spatial_ok = True
        if stab is not None and stab.n_subset_observable >= 2:
            if stab.n_expand > 0 and stab.n_contract > 0:
                spatial_ok = False
            # If full-fit direction disagrees with stable subset majority, reject
            if (
                stab.dominant_direction in ("expanding", "contracting")
                and r.scale_direction in ("expanding", "contracting")
                and stab.dominant_direction != r.scale_direction
                and stab.agree_frac >= 0.8
            ):
                spatial_ok = False
        dir_ok = bool(r.scale_direction_valid and spatial_ok)
        if dir_ok:
            accepted.append(e)

    n_acc = len(accepted)
    n_exp = sum(1 for e in accepted if e["result"].scale_direction == "expanding")
    n_con = sum(1 for e in accepted if e["result"].scale_direction == "contracting")

    # Original policy recovery: direction valid under original (require scale_valid)
    orig_dir = 0
    for e in enriched:
        r = e["result"]
        apply_direction_policy(
            r, require_scale_valid=True, max_median_residual=2.5, min_significance=2.0
        )
        if r.scale_direction_valid:
            orig_dir += 1
    # Re-apply candidate policy for accepted set accounting
    for e in enriched:
        apply_direction_policy(
            e["result"],
            require_scale_valid=False,
            max_median_residual=max_residual,
            min_significance=min_sig,
        )

    newly = 0
    for e in enriched:
        r = e["result"]
        # original
        apply_direction_policy(
            r, require_scale_valid=True, max_median_residual=2.5, min_significance=2.0
        )
        was = r.scale_direction_valid
        apply_direction_policy(
            r,
            require_scale_valid=False,
            max_median_residual=max_residual,
            min_significance=min_sig,
        )
        stab = e.get("stability")
        spatial_ok = True
        if stab is not None and stab.n_subset_observable >= 2:
            if stab.n_expand > 0 and stab.n_contract > 0:
                spatial_ok = False
            if (
                stab.dominant_direction in ("expanding", "contracting")
                and r.scale_direction in ("expanding", "contracting")
                and stab.dominant_direction != r.scale_direction
                and stab.agree_frac >= 0.8
            ):
                spatial_ok = False
        now = bool(r.scale_direction_valid and spatial_ok)
        if now and not was:
            newly += 1

    def landmark_stats(lm_map: Dict[Tuple[int, int], Any]) -> Dict[str, Any]:
        correct = 0
        opposite = 0
        ambiguous = 0
        compared = 0
        recovered_correct = 0
        for e in enriched:
            key = (e["reference_id"], e["frame_id"])
            lm = lm_map.get(key)
            if lm is None or not getattr(lm, "reliable", False):
                continue
            true_dir = landmark_direction(lm.scale)
            r = e["result"]
            apply_direction_policy(
                r,
                require_scale_valid=False,
                max_median_residual=max_residual,
                min_significance=min_sig,
            )
            stab = e.get("stability")
            spatial_ok = True
            if stab is not None and stab.n_subset_observable >= 2 and (
                stab.n_expand > 0 and stab.n_contract > 0
            ):
                spatial_ok = False
            pred = r.scale_direction if (r.scale_direction_valid and spatial_ok) else "uncertain"
            if true_dir == "uncertain" or pred == "uncertain":
                if pred != "uncertain" and true_dir == "uncertain":
                    ambiguous += 1
                elif pred == "uncertain" and true_dir != "uncertain":
                    ambiguous += 1
                continue
            compared += 1
            if pred == true_dir:
                correct += 1
                # recovered?
                apply_direction_policy(
                    r,
                    require_scale_valid=True,
                    max_median_residual=2.5,
                    min_significance=2.0,
                )
                was = r.scale_direction_valid
                if not was:
                    recovered_correct += 1
            else:
                opposite += 1
        return {
            "n_compared": compared,
            "n_correct": correct,
            "n_opposite": opposite,
            "n_ambiguous": ambiguous,
            "accuracy_pct": 100.0 * correct / max(compared, 1),
            "recovered_correct": recovered_correct,
        }

    return {
        "max_median_residual": max_residual,
        "min_significance": min_sig,
        "n_total": n,
        "n_accepted_directions": n_acc,
        "n_expanding": n_exp,
        "n_contracting": n_con,
        "availability_pct": 100.0 * n_acc / max(n, 1),
        "n_newly_recovered": newly,
        "original_direction_n": orig_dir,
        "landmarks_high_confidence": landmark_stats(landmarks_hi),
        "landmarks_low_confidence": landmark_stats(landmarks_lo),
    }


def main():
    flight_id = latest_wallhover_flight()
    print(f"Selected recording: {flight_id}")
    out_dir = os.path.join(OUT_ROOT, flight_id, "direction_policy")
    html_dir = os.path.join(out_dir, "large_delta_rejects")
    os.makedirs(html_dir, exist_ok=True)

    csv_path = os.path.join(OUT_ROOT, flight_id, "per_frame.csv")
    rows = [r for r in load_per_frame(csv_path) if r.get("pair_status") == "ok"]
    by_id = load_frame_index(os.path.join(FLIGHTS, flight_id, "frames"))
    cfg = EdgeNormalScaleConfig()

    enriched: List[Dict[str, Any]] = []
    large_rejects: List[Dict[str, Any]] = []

    for i, row in enumerate(rows):
        fid, rid = _i(row.get("frame_id")), _i(row.get("reference_id"))
        if fid not in by_id or rid not in by_id:
            continue
        ref = cv2.imread(by_id[rid], cv2.IMREAD_COLOR)
        cur = cv2.imread(by_id[fid], cv2.IMREAD_COLOR)
        if ref is None or cur is None:
            continue
        ex = existing_from_row(row)
        method = str(ex.get("method") or "")
        joint_ok = "joint_gradient" in method and "fail" not in method
        init_tx = float(ex["dx"] or 0.0) if joint_ok and ex.get("dx") is not None else 0.0
        init_ty = float(ex["dy"] or 0.0) if joint_ok and ex.get("dy") is not None else 0.0
        init_rot = (
            float(ex["rotation_deg"] or 0.0)
            if joint_ok and ex.get("rotation_deg") is not None
            else 0.0
        )
        # Spatial stability is expensive; compute for all ok pairs (132) — OK at ~50ms each
        est, stab = spatial_direction_stability(
            ref,
            cur,
            init_tx=init_tx,
            init_ty=init_ty,
            init_theta_deg=init_rot,
            cfg=cfg,
            min_significance=1.5,
        )
        # Restore CSV-aligned fields if needed — use live estimate
        entry = {
            "row": row,
            "frame_id": fid,
            "reference_id": rid,
            "result": est,
            "stability": stab,
            "ref_img": ref,
            "cur_img": cur,
        }
        enriched.append(entry)

        delta = abs(est.scale_delta)
        # Original direction invalid under strict policy
        apply_direction_policy(
            est, require_scale_valid=True, max_median_residual=2.5, min_significance=2.0
        )
        orig_dir_valid = est.scale_direction_valid
        if delta > 0.02 and not est.scale_valid:
            cause = classify_residual_cause(est, stab)
            large_rejects.append({**entry, "residual_cause": cause, "orig_dir_valid": orig_dir_valid})

        if i % 25 == 0:
            print(
                f"  [{i}/{len(rows)}] f{fid}/r{rid} s={est.scale:.4f} "
                f"med_r={est.median_abs_residual:.2f} stab={stab.note}"
            )

    print(f"Enriched {len(enriched)} pairs; large rejects |Δ|>2%: {len(large_rejects)}")

    # Landmarks
    landmarks_hi: Dict[Tuple[int, int], Any] = {}
    landmarks_lo: Dict[Tuple[int, int], Any] = {}
    for e in enriched:
        rid, fid = e["reference_id"], e["frame_id"]
        if rid == fid:
            continue
        lm = landmark_scale(e["ref_img"], e["cur_img"], rid, fid)
        key = (rid, fid)
        if rid in CURATED_DOOR_EDGES and fid in CURATED_DOOR_EDGES:
            if rid in CURATED_LOW_CONFIDENCE or fid in CURATED_LOW_CONFIDENCE:
                landmarks_lo[key] = lm
            elif lm.reliable:
                landmarks_hi[key] = lm
            else:
                landmarks_lo[key] = lm
        elif lm.reliable:
            # auto-tracked reliable → treat as low-confidence vs curated
            landmarks_lo[key] = lm

    # Sweep
    sweep = []
    for rmax in RESIDUAL_GRID:
        for ksig in SIGMA_GRID:
            stats = eval_policy_on_rows(
                enriched,
                max_residual=rmax,
                min_sig=ksig,
                landmarks_hi=landmarks_hi,
                landmarks_lo=landmarks_lo,
            )
            sweep.append(stats)
            hi = stats["landmarks_high_confidence"]
            print(
                f"  R<={rmax} k>={ksig}: acc={stats['n_accepted_directions']} "
                f"new={stats['n_newly_recovered']} "
                f"hi_acc={hi['accuracy_pct']:.0f}% opp={hi['n_opposite']} "
                f"rec_ok={hi['recovered_correct']}"
            )

    # Recommend: zero opposite on high-confidence landmarks, maximize recovered_correct
    candidates = [
        s
        for s in sweep
        if s["landmarks_high_confidence"]["n_opposite"] == 0
        and s["landmarks_high_confidence"]["n_compared"] >= 1
    ]
    if not candidates:
        candidates = [s for s in sweep if s["landmarks_high_confidence"]["n_opposite"] == 0]
    if candidates:
        # Prefer higher recovered_correct, then lower availability (more conservative), then lower residual
        candidates.sort(
            key=lambda s: (
                -s["landmarks_high_confidence"]["recovered_correct"],
                -s["landmarks_high_confidence"]["n_correct"],
                s["availability_pct"],
                s["max_median_residual"],
                -s["min_significance"],
            )
        )
        recommended = candidates[0]
    else:
        recommended = min(sweep, key=lambda s: s["landmarks_high_confidence"]["n_opposite"])

    # Original baseline stats
    original = eval_policy_on_rows(
        enriched,
        max_residual=2.5,
        min_sig=2.0,
        landmarks_hi=landmarks_hi,
        landmarks_lo=landmarks_lo,
    )
    # Force original to require scale_valid — patch by re-running with require True
    # eval_policy_on_rows uses require_scale_valid=False; compute original explicitly:
    orig_accepted = 0
    orig_exp = orig_con = 0
    for e in enriched:
        r = e["result"]
        apply_direction_policy(
            r, require_scale_valid=True, max_median_residual=2.5, min_significance=2.0
        )
        if r.scale_direction_valid:
            orig_accepted += 1
            if r.scale_direction == "expanding":
                orig_exp += 1
            elif r.scale_direction == "contracting":
                orig_con += 1
    original_forced = {
        "policy": "original_scale_valid_and_2sig_residual<=2.5",
        "n_accepted_directions": orig_accepted,
        "n_expanding": orig_exp,
        "n_contracting": orig_con,
        "availability_pct": 100.0 * orig_accepted / max(len(enriched), 1),
    }

    # HTML for large rejects
    cards = []
    large_rows = []
    for j, e in enumerate(sorted(large_rejects, key=lambda x: -abs(x["result"].scale_delta))):
        r = e["result"]
        stab = e["stability"]
        apply_direction_policy(
            r,
            require_scale_valid=False,
            max_median_residual=recommended["max_median_residual"],
            min_significance=recommended["min_significance"],
        )
        # Overlay
        ref, cur = e["ref_img"].copy(), e["cur_img"].copy()
        h = max(ref.shape[0], cur.shape[0])
        canvas = np.zeros((h, ref.shape[1] + cur.shape[1], 3), np.uint8)
        canvas[: ref.shape[0], : ref.shape[1]] = ref
        canvas[: cur.shape[0], ref.shape[1] :] = cur
        # Draw a few edge normals
        for o in r.observations:
            if o.rejected:
                col = (0, 0, 200)
            elif o.weight < 0.15:
                col = (0, 140, 255)
            else:
                col = (0, 220, 0)
            p0 = (int(round(o.x)), int(round(o.y)))
            p1 = (int(round(o.x + 8 * o.nx)), int(round(o.y + 8 * o.ny)))
            cv2.circle(canvas, p0, 2, col, -1)
            cv2.line(canvas, p0, p1, col, 1)
        sig = r.scale_sigma
        snr = abs(r.scale_delta) / max(sig, 1e-9)
        lines = [
            f"f{e['frame_id']} vs r{e['reference_id']}  raw_s={r.scale:.4f} "
            f"Δ={r.scale_delta:+.4f} σ={sig:.4f} SNR={snr:.2f}",
            f"med|r|={r.median_abs_residual:.2f} cause={e['residual_cause']} "
            f"inl={r.n_inliers}/{r.n_measured}",
            f"spatial: obs_sub={stab.n_subset_observable} exp={stab.n_expand} "
            f"con={stab.n_contract} agree={stab.agree_frac:.2f} "
            f"range=[{stab.scale_min:.3f},{stab.scale_max:.3f}] dep_single={stab.depends_on_single_region}",
            f"rec_dir={r.scale_direction} valid@{recommended['max_median_residual']}/"
            f"{recommended['min_significance']}σ={int(r.scale_direction_valid)} "
            f"orig_scale_valid={int(r.scale_valid)}",
        ]
        y = 14
        for ln in lines:
            cv2.putText(canvas, ln, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, ln, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 240, 240), 1, cv2.LINE_AA)
            y += 14
        img_name = f"{j:02d}_f{e['frame_id']}_r{e['reference_id']}.jpg"
        cv2.imwrite(os.path.join(html_dir, img_name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cards.append(
            f"<div class='card'><h3>{img_name}</h3><img src='large_delta_rejects/{img_name}'/>"
            f"<pre>{chr(10).join(lines)}</pre></div>"
        )
        large_rows.append(
            {
                "frame_id": e["frame_id"],
                "reference_id": e["reference_id"],
                "raw_scale": r.scale,
                "scale_delta": r.scale_delta,
                "sigma": sig,
                "significance": snr,
                "median_residual": r.median_abs_residual,
                "n_inliers": r.n_inliers,
                "n_measured": r.n_measured,
                "spatial_n_observable_subsets": stab.n_subset_observable,
                "spatial_agree_frac": stab.agree_frac,
                "spatial_scale_range": stab.scale_range,
                "spatial_depends_on_single_region": int(stab.depends_on_single_region),
                "spatial_dominant_direction": stab.dominant_direction,
                "residual_cause": e["residual_cause"],
                "recommended_direction_valid": int(r.scale_direction_valid),
                "recommended_direction": r.scale_direction,
            }
        )

    html_path = os.path.join(out_dir, "large_delta_rejects.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(
            "<!DOCTYPE html><html><head><meta charset='utf-8'/>"
            "<title>Large-Δ rejected pairs</title>"
            "<style>body{font-family:system-ui;background:#111;color:#eee;margin:16px}"
            ".card{margin:20px 0;padding:12px;background:#1a1a1a;border-radius:8px}"
            "img{max-width:100%}pre{font-size:12px;white-space:pre-wrap}</style></head><body>"
            f"<h1>|Δs|&gt;2% rejected pairs ({len(cards)})</h1>"
            + "".join(cards)
            + "</body></html>"
        )

    with open(os.path.join(out_dir, "large_delta_rejects.csv"), "w", newline="", encoding="utf-8") as f:
        if large_rows:
            w = csv.DictWriter(f, fieldnames=list(large_rows[0].keys()))
            w.writeheader()
            w.writerows(large_rows)

    with open(os.path.join(out_dir, "policy_sweep.csv"), "w", newline="", encoding="utf-8") as f:
        # Flatten landmark stats
        flat = []
        for s in sweep:
            row = {k: v for k, v in s.items() if not isinstance(v, dict)}
            for prefix in ("landmarks_high_confidence", "landmarks_low_confidence"):
                for k, v in s[prefix].items():
                    row[f"{prefix}.{k}"] = v
            flat.append(row)
        if flat:
            w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
            w.writeheader()
            w.writerows(flat)

    summary = {
        "flight_id": flight_id,
        "n_pairs": len(enriched),
        "n_large_delta_rejects": len(large_rejects),
        "original_policy": original_forced,
        "recommended_policy": recommended,
        "sweep": sweep,
        "residual_cause_counts": dict(Counter(e["residual_cause"] for e in large_rejects)),
        "note": (
            "Direction policy is independent of scale_valid. Spatial conflict "
            "(expand+contract observable subsets) blocks acceptance. "
            "Recommendation prioritizes zero opposite errors on high-confidence "
            "curated landmarks, then recovered correct directions."
        ),
    }
    with open(os.path.join(out_dir, "direction_policy_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    # Markdown report
    rec = recommended
    hi = rec["landmarks_high_confidence"]
    md = []
    md.append(f"# Direction-only policy evaluation — {flight_id}\n\n")
    md.append("Strict `scale_valid` unchanged. Uncertainty estimator unchanged. Controller untouched.\n\n")
    md.append("## Original policy\n")
    md.append(
        f"- Accepted directions: {original_forced['n_accepted_directions']} "
        f"({original_forced['availability_pct']:.1f}%) "
        f"exp={original_forced['n_expanding']} con={original_forced['n_contracting']}\n"
    )
    md.append("\n## Recommended direction-only policy\n")
    md.append(
        f"- max_median_residual = **{rec['max_median_residual']}**\n"
        f"- min_significance = **{rec['min_significance']}** σ\n"
        f"- require_scale_valid = **False**\n"
        f"- Plus: reject if leave-one-region subsets conflict on direction\n\n"
    )
    md.append(
        f"- Accepted directions: **{rec['n_accepted_directions']}** "
        f"({rec['availability_pct']:.1f}%) "
        f"exp={rec['n_expanding']} con={rec['n_contracting']}\n"
        f"- Newly recovered vs original: **{rec['n_newly_recovered']}**\n"
        f"- High-conf landmarks: compared={hi['n_compared']} correct={hi['n_correct']} "
        f"opposite={hi['n_opposite']} ambiguous={hi['n_ambiguous']} "
        f"accuracy={hi['accuracy_pct']:.1f}% recovered_correct={hi['recovered_correct']}\n"
    )
    md.append("\n## Sweep table (high-conf landmarks)\n\n")
    md.append(
        "| residual | σ thr | accepted | new | avail% | hi_acc% | hi_opp | hi_rec_ok | lo_opp |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    for s in sweep:
        hi_s = s["landmarks_high_confidence"]
        lo_s = s["landmarks_low_confidence"]
        md.append(
            f"| {s['max_median_residual']} | {s['min_significance']} | "
            f"{s['n_accepted_directions']} | {s['n_newly_recovered']} | "
            f"{s['availability_pct']:.1f} | {hi_s['accuracy_pct']:.0f} | "
            f"{hi_s['n_opposite']} | {hi_s['recovered_correct']} | {lo_s['n_opposite']} |\n"
        )
    md.append("\n## Large-|Δ| rejects\n")
    md.append(f"- Count: {len(large_rejects)}\n")
    md.append(f"- Residual causes: {dict(Counter(e['residual_cause'] for e in large_rejects))}\n")
    md.append(f"- Visual HTML: `{os.path.basename(html_path)}`\n")
    md.append(
        "\n## Suggested config (not applied to controller)\n\n"
        "```python\n"
        "cfg.direction_require_scale_valid = False\n"
        f"cfg.direction_max_median_residual = {rec['max_median_residual']}\n"
        f"cfg.direction_min_significance = {rec['min_significance']}\n"
        "```\n"
    )

    report_path = os.path.join(out_dir, "DIRECTION_POLICY_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("".join(md))

    print(f"Done. Report: {report_path}")
    print(f"HTML: {html_path}")
    print(json.dumps({"original": original_forced, "recommended": recommended}, indent=2, default=float)[:3000])


if __name__ == "__main__":
    main()
