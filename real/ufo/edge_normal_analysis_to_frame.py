#!/usr/bin/env python3
"""Re-run uncertainty audit + direction policy on a flight window.

The flight UI labels rows as "decision <frame_id>" (not the sequential
decision_id in per_frame.csv). Cutoffs therefore use **frame_id**.

Default: from takeoff through UI decision/frame 212.

Usage:
  cd real/ufo && .venv/bin/python edge_normal_analysis_to_frame.py \\
      --max-frame-id 212 --from-takeoff
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from edge_normal_direction_policy_eval import (
    RESIDUAL_GRID,
    SIGMA_GRID,
    classify_residual_cause,
    eval_policy_on_rows,
    spatial_direction_stability,
)
from edge_normal_scale import (
    EdgeNormalScaleConfig,
    apply_direction_policy,
)
from edge_normal_scale_eval import (
    existing_from_row,
    latest_wallhover_flight,
    load_decision_rows,
    load_frame_index,
)
from edge_normal_uncertainty_audit import (
    CURATED_DOOR_EDGES,
    CURATED_LOW_CONFIDENCE,
    OUT_ROOT,
    FLIGHTS,
    calibration_stats,
    decompose_uncertainty,
    draw_landmark_overlay,
    failure_mode_analysis,
    landmark_scale,
    load_eval_csv,
    plot_timeseries,
    reconstruct_cumulative,
    select_representative,
    write_inspection_html,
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


def first_takeoff_frame(flight_id: str) -> Optional[int]:
    """First frame_id where log phase enters takeoff (skip arming/post_arm)."""
    log_path = os.path.join(FLIGHTS, flight_id, "log.csv")
    if not os.path.isfile(log_path):
        return None
    dec = load_decision_rows(log_path)
    for r in dec:
        if str(r.get("phase") or "") == "takeoff":
            fid = _i(r.get("frame_id"))
            if fid >= 0:
                return fid
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--max-frame-id",
        type=int,
        default=212,
        help="UI 'decision N' == frame_id N; inclusive end cutoff",
    )
    ap.add_argument(
        "--min-frame-id",
        type=int,
        default=None,
        help="Optional inclusive start frame_id (UI decision label)",
    )
    ap.add_argument(
        "--from-takeoff",
        action="store_true",
        default=True,
        help="Skip pre-takeoff (arming/post_arm); start at first takeoff frame",
    )
    ap.add_argument("--no-from-takeoff", action="store_true")
    ap.add_argument(
        "--min-seq-decision-id",
        type=int,
        default=1,
        help="Also skip sequential per_frame decision_id below this (drops origin-lock row 0)",
    )
    args = ap.parse_args()
    max_fid = int(args.max_frame_id)
    min_seq = int(args.min_seq_decision_id)
    from_takeoff = bool(args.from_takeoff) and not bool(args.no_from_takeoff)

    flight_id = latest_wallhover_flight()
    takeoff_fid = first_takeoff_frame(flight_id) if from_takeoff else None
    min_fid = args.min_frame_id
    if min_fid is None and takeoff_fid is not None:
        min_fid = takeoff_fid
    if min_fid is None:
        min_fid = 0

    print(f"Selected recording: {flight_id}")
    print(
        "Window (UI decision label = frame_id): "
        f"frame_id {min_fid}..{max_fid}"
        + (" [from takeoff]" if from_takeoff and takeoff_fid is not None else "")
        + f", sequential decision_id>={min_seq}"
    )

    tag = f"ui_decision_f{min_fid}_to_f{max_fid}"
    out_dir = os.path.join(OUT_ROOT, flight_id, tag)
    insp_dir = os.path.join(out_dir, "inspection")
    reject_dir = os.path.join(out_dir, "large_delta_rejects")
    os.makedirs(insp_dir, exist_ok=True)
    os.makedirs(reject_dir, exist_ok=True)

    rows_all = load_eval_csv(os.path.join(OUT_ROOT, flight_id, "per_frame.csv"))
    rows = []
    for r in rows_all:
        if r.get("pair_status") != "ok":
            continue
        if _i(r.get("decision_id")) < min_seq:
            continue
        fid = _i(r.get("frame_id"))
        if fid < int(min_fid) or fid > max_fid:
            continue
        rows.append(r)
    print(
        f"OK pairs in window: {len(rows)} / "
        f"{sum(1 for r in rows_all if r.get('pair_status')=='ok')}"
    )
    if rows:
        print(
            f"Includes UI decisions/frames "
            f"{min(_i(r.get('frame_id')) for r in rows)}"
            f"..{max(_i(r.get('frame_id')) for r in rows)}; "
            f"seq decision_id "
            f"{min(_i(r.get('decision_id')) for r in rows)}"
            f"..{max(_i(r.get('decision_id')) for r in rows)}"
        )

    by_id = load_frame_index(os.path.join(FLIGHTS, flight_id, "frames"))
    cfg = EdgeNormalScaleConfig()

    # ---- Uncertainty-style timeseries / cumulative ----
    cum = reconstruct_cumulative(rows)
    plot_timeseries(rows, cum, os.path.join(out_dir, "scale_timeseries.png"))

    segments = sorted(
        [c for c in cum["per_reference_chains"] if c["raw_peak_abs_delta"] >= 0.015],
        key=lambda c: -c["raw_peak_abs_delta"],
    )

    # ---- Enrich all pairs with live fit + spatial stability ----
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
        est, stab = spatial_direction_stability(
            ref,
            cur,
            init_tx=init_tx,
            init_ty=init_ty,
            init_theta_deg=init_rot,
            cfg=cfg,
            min_significance=1.5,
        )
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
        apply_direction_policy(
            est, require_scale_valid=True, max_median_residual=2.5, min_significance=2.0
        )
        if abs(est.scale_delta) > 0.02 and not est.scale_valid:
            large_rejects.append(
                {
                    **entry,
                    "residual_cause": classify_residual_cause(est, stab),
                }
            )
        if i % 20 == 0:
            print(
                f"  [{i}/{len(rows)}] f{fid}/r{rid} s={est.scale:.4f} "
                f"med_r={est.median_abs_residual:.2f} stab={stab.note}"
            )

    print(f"Enriched {len(enriched)}; large-|Δ| rejects: {len(large_rejects)}")

    # ---- Landmarks ----
    landmarks_hi: Dict[Tuple[int, int], Any] = {}
    landmarks_lo: Dict[Tuple[int, int], Any] = {}
    all_lm_pairs = []
    for e in enriched:
        rid, fid = e["reference_id"], e["frame_id"]
        if rid == fid:
            continue
        lm = landmark_scale(e["ref_img"], e["cur_img"], rid, fid)
        key = (rid, fid)
        all_lm_pairs.append({"frame_id": fid, "reference_id": rid, "est": e["result"], "landmark": lm})
        if rid in CURATED_DOOR_EDGES and fid in CURATED_DOOR_EDGES:
            if rid in CURATED_LOW_CONFIDENCE or fid in CURATED_LOW_CONFIDENCE:
                landmarks_lo[key] = lm
            elif lm.reliable:
                landmarks_hi[key] = lm
            else:
                landmarks_lo[key] = lm
        elif lm.reliable:
            landmarks_lo[key] = lm

    curated_hi_pairs = [
        p
        for p in all_lm_pairs
        if (p["reference_id"], p["frame_id"]) in landmarks_hi
    ]
    cal_curated = calibration_stats(curated_hi_pairs)
    cal_all = calibration_stats(all_lm_pairs)

    # Uncertainty breakdown on representative set
    picked = select_representative(
        [e["row"] for e in enriched],
        k=min(24, len(enriched)),
    )
    picked_keys = {(_i(r.get("frame_id")), _i(r.get("reference_id"))) for r in picked}
    breakdown_rows = []
    inspection_items = []
    for j, e in enumerate(enriched):
        key = (e["frame_id"], e["reference_id"])
        if key not in picked_keys and j >= 0:
            # only process picked
            continue
    # Rebuild inspection from picked rows properly
    inspection_items = []
    breakdown_rows = []
    for j, row in enumerate(picked):
        fid, rid = _i(row.get("frame_id")), _i(row.get("reference_id"))
        match = next((e for e in enriched if e["frame_id"] == fid and e["reference_id"] == rid), None)
        if match is None:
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
        est, bd = decompose_uncertainty(
            match["ref_img"],
            match["cur_img"],
            init_tx=init_tx,
            init_ty=init_ty,
            init_theta_deg=init_rot,
            cfg=cfg,
        )
        lm = landmark_scale(match["ref_img"], match["cur_img"], rid, fid)
        overlay = draw_landmark_overlay(match["ref_img"], match["cur_img"], lm, est)
        img_name = f"{j:02d}_{row.get('select_tag')}_f{fid}_r{rid}.jpg"
        cv2.imwrite(os.path.join(insp_dir, img_name), overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
        text = (
            f"tag={row.get('select_tag')}\n"
            f"edge-normal s={est.scale:.5f} Δ={est.scale_delta:+.5f} σ={est.scale_sigma:.5f}\n"
            f"valid={est.scale_valid} dir={est.scale_direction}/{int(est.scale_direction_valid)} "
            f"med|r|={est.median_abs_residual:.3f}\n"
            f"uncertainty dominant={bd.dominant} redun={bd.redundancy:.2f} "
            f"geom={bd.geometric_factor:.5f} loro={bd.loro_std:.5f}\n"
            f"landmark s={lm.scale:.5f} rel={lm.reliable} {lm.reason}"
        )
        inspection_items.append(
            {
                "tag": row.get("select_tag"),
                "decision_id": row.get("decision_id"),
                "frame_id": fid,
                "reference_id": rid,
                "image": img_name,
                "text": text,
            }
        )
        breakdown_rows.append(
            {
                "frame_id": fid,
                "reference_id": rid,
                "scale": est.scale,
                "scale_valid": int(est.scale_valid),
                **{k: getattr(bd, k) for k in bd.__dataclass_fields__},
            }
        )

    html_insp = write_inspection_html(out_dir, inspection_items)

    fail = failure_mode_analysis(
        [e["row"] for e in enriched],
        cum,
        cal_curated if cal_curated.get("n_reliable_landmarks", 0) else cal_all,
        breakdown_rows,
    )

    # Raw stats in window
    scales = np.array([e["result"].scale for e in enriched])
    sigs = np.array([e["result"].scale_sigma for e in enriched])
    valid = np.array([e["result"].scale_valid for e in enriched])
    delta = scales - 1.0
    snr = np.abs(delta) / np.maximum(sigs, 1e-9)

    # ---- Direction policy sweep ----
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
                f"new={stats['n_newly_recovered']} hi_acc={hi['accuracy_pct']:.0f}% "
                f"opp={hi['n_opposite']} rec_ok={hi['recovered_correct']}"
            )

    # Original
    orig_accepted = orig_exp = orig_con = 0
    for e in enriched:
        r = e["result"]
        apply_direction_policy(
            r, require_scale_valid=True, max_median_residual=2.5, min_significance=2.0
        )
        if r.scale_direction_valid:
            orig_accepted += 1
            if r.scale_direction == "expanding":
                orig_exp += 1
            else:
                orig_con += 1
    original = {
        "n_accepted_directions": orig_accepted,
        "n_expanding": orig_exp,
        "n_contracting": orig_con,
        "availability_pct": 100.0 * orig_accepted / max(len(enriched), 1),
    }

    # Recommendations: zero hi opposite, maximize recovered_correct then be conservative
    safe = [
        s
        for s in sweep
        if s["landmarks_high_confidence"]["n_opposite"] == 0
        and s["landmarks_low_confidence"]["n_opposite"] == 0
    ]
    if not safe:
        safe = [s for s in sweep if s["landmarks_high_confidence"]["n_opposite"] == 0]
    conservative = sorted(
        safe,
        key=lambda s: (
            -s["landmarks_high_confidence"]["recovered_correct"],
            -s["landmarks_high_confidence"]["n_correct"],
            s["availability_pct"],
            s["max_median_residual"],
            -s["min_significance"],
        ),
    )[0]
    # Max recovery among safe with k >= 1.5
    safe_k = [s for s in safe if s["min_significance"] >= 1.5]
    max_recovery = sorted(
        safe_k or safe,
        key=lambda s: (
            -s["n_newly_recovered"],
            -s["landmarks_high_confidence"]["recovered_correct"],
            -s["min_significance"],
            s["max_median_residual"],
        ),
    )[0]

    # Large-reject HTML
    cards = []
    large_rows = []
    for j, e in enumerate(sorted(large_rejects, key=lambda x: -abs(x["result"].scale_delta))):
        r = e["result"]
        stab = e["stability"]
        apply_direction_policy(
            r,
            require_scale_valid=False,
            max_median_residual=conservative["max_median_residual"],
            min_significance=conservative["min_significance"],
        )
        ref, cur = e["ref_img"].copy(), e["cur_img"].copy()
        h = max(ref.shape[0], cur.shape[0])
        canvas = np.zeros((h, ref.shape[1] + cur.shape[1], 3), np.uint8)
        canvas[: ref.shape[0], : ref.shape[1]] = ref
        canvas[: cur.shape[0], ref.shape[1] :] = cur
        for o in r.observations:
            col = (0, 0, 200) if o.rejected else ((0, 140, 255) if o.weight < 0.15 else (0, 220, 0))
            p0 = (int(round(o.x)), int(round(o.y)))
            p1 = (int(round(o.x + 8 * o.nx)), int(round(o.y + 8 * o.ny)))
            cv2.circle(canvas, p0, 2, col, -1)
            cv2.line(canvas, p0, p1, col, 1)
        snr_v = abs(r.scale_delta) / max(r.scale_sigma, 1e-9)
        lines = [
            f"f{e['frame_id']} vs r{e['reference_id']} raw_s={r.scale:.4f} "
            f"Δ={r.scale_delta:+.4f} σ={r.scale_sigma:.4f} SNR={snr_v:.2f}",
            f"med|r|={r.median_abs_residual:.2f} cause={e['residual_cause']} "
            f"inl={r.n_inliers}/{r.n_measured}",
            f"spatial obs_sub={stab.n_subset_observable} exp={stab.n_expand} "
            f"con={stab.n_contract} agree={stab.agree_frac:.2f} "
            f"range=[{stab.scale_min:.3f},{stab.scale_max:.3f}]",
            f"dir@{conservative['max_median_residual']}/{conservative['min_significance']}σ="
            f"{r.scale_direction}/{int(r.scale_direction_valid)} scale_valid={int(r.scale_valid)}",
        ]
        y = 14
        for ln in lines:
            cv2.putText(canvas, ln, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, ln, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 240, 240), 1, cv2.LINE_AA)
            y += 14
        img_name = f"{j:02d}_f{e['frame_id']}_r{e['reference_id']}.jpg"
        cv2.imwrite(os.path.join(reject_dir, img_name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cards.append(
            f"<div class='card'><h3>{img_name}</h3>"
            f"<img src='large_delta_rejects/{img_name}'/><pre>{chr(10).join(lines)}</pre></div>"
        )
        large_rows.append(
            {
                "frame_id": e["frame_id"],
                "reference_id": e["reference_id"],
                "raw_scale": r.scale,
                "scale_delta": r.scale_delta,
                "sigma": r.scale_sigma,
                "significance": snr_v,
                "median_residual": r.median_abs_residual,
                "spatial_agree_frac": stab.agree_frac,
                "spatial_n_observable_subsets": stab.n_subset_observable,
                "spatial_depends_on_single_region": int(stab.depends_on_single_region),
                "residual_cause": e["residual_cause"],
                "conservative_direction_valid": int(r.scale_direction_valid),
                "conservative_direction": r.scale_direction,
            }
        )

    html_rej = os.path.join(out_dir, "large_delta_rejects.html")
    with open(html_rej, "w", encoding="utf-8") as f:
        f.write(
            "<!DOCTYPE html><html><head><meta charset='utf-8'/>"
            f"<title>Large-Δ rejects UI decision/frame {min_fid}..{max_fid}</title>"
            "<style>body{font-family:system-ui;background:#111;color:#eee;margin:16px}"
            ".card{margin:20px 0;padding:12px;background:#1a1a1a;border-radius:8px}"
            "img{max-width:100%}pre{font-size:12px;white-space:pre-wrap}</style></head><body>"
            f"<h1>|Δs|&gt;2% rejected pairs (UI decision/frame {min_fid}..{max_fid}, "
            f"n={len(cards)})</h1>"
            + "".join(cards)
            + "</body></html>"
        )

    with open(os.path.join(out_dir, "large_delta_rejects.csv"), "w", newline="", encoding="utf-8") as f:
        if large_rows:
            w = csv.DictWriter(f, fieldnames=list(large_rows[0].keys()))
            w.writeheader()
            w.writerows(large_rows)

    with open(os.path.join(out_dir, "policy_sweep.csv"), "w", newline="", encoding="utf-8") as f:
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

    # Component summary
    dom_counts = Counter(b["dominant"] for b in breakdown_rows)
    component_summary = {
        "dominant_counts": dict(dom_counts),
        "median_residual_mad_px": float(np.median([b["residual_sigma_px"] for b in breakdown_rows]))
        if breakdown_rows
        else None,
        "median_redundancy": float(np.median([b["redundancy"] for b in breakdown_rows]))
        if breakdown_rows
        else None,
        "median_sigma_final": float(np.median([b["sigma_final"] for b in breakdown_rows]))
        if breakdown_rows
        else None,
        "frac_loro_binds": float(
            np.mean(
                [
                    1.0
                    if b["loro_std"] >= b["sigma_after_redundancy"] - 1e-12 and b["loro_std"] > 0
                    else 0.0
                    for b in breakdown_rows
                ]
            )
        )
        if breakdown_rows
        else None,
    }

    summary = {
        "flight_id": flight_id,
        "ui_decision_equals_frame_id": True,
        "min_frame_id": int(min_fid),
        "max_frame_id": max_fid,
        "from_takeoff": from_takeoff,
        "takeoff_frame_id": takeoff_fid,
        "min_seq_decision_id": min_seq,
        "n_pairs": len(enriched),
        "pct_scale_valid": 100.0 * float(np.mean(valid)) if len(valid) else 0.0,
        "pct_raw_gt_2sig": 100.0 * float(np.mean(snr > 2)) if len(snr) else 0.0,
        "n_large_delta": int(np.sum(np.abs(delta) > 0.02)),
        "n_large_delta_rejected": len(large_rejects),
        "segments": segments[:12],
        "calibration_curated": cal_curated,
        "failure_modes": fail,
        "uncertainty_components": component_summary,
        "original_direction_policy": original,
        "recommended_conservative": conservative,
        "recommended_max_recovery_safe": max_recovery,
        "residual_cause_counts": dict(Counter(e["residual_cause"] for e in large_rejects)),
        "n_unique_refs_in_window": len(cum["per_reference_chains"]),
        "n_short_ref_chains_le3": sum(1 for c in cum["per_reference_chains"] if c["n"] <= 3),
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    # Report
    hi_c = conservative["landmarks_high_confidence"]
    hi_m = max_recovery["landmarks_high_confidence"]
    md = []
    md.append(f"# Edge-normal analysis — {flight_id}\n\n")
    md.append(
        f"Window: UI **decision/frame_id {min_fid}..{max_fid}** "
        f"({len(enriched)} OK pairs). "
        "Note: the UI label `decision N` is `frame_id=N` (not sequential "
        f"`decision_id` 0..N). Pre-takeoff skipped"
        + (f" (takeoff at frame {takeoff_fid})" if takeoff_fid else "")
        + "; after frame 212 treated as lost-cause.\n\n"
    )
    md.append("## Uncertainty / raw scale (this window)\n")
    md.append(
        f"- Scale valid (strict): {summary['pct_scale_valid']:.1f}%\n"
        f"- Raw |Δ|>2σ: {summary['pct_raw_gt_2sig']:.1f}%\n"
        f"- |Δ|>0.02: {summary['n_large_delta']} "
        f"(rejected magnitude: {summary['n_large_delta_rejected']})\n"
        f"- Unique refs: {summary['n_unique_refs_in_window']} "
        f"(short ≤3: {summary['n_short_ref_chains_le3']})\n"
        f"- Residual causes on large rejects: {summary['residual_cause_counts']}\n"
    )
    md.append("\n### Significant same-ref segments\n")
    for s in segments[:8]:
        md.append(
            f"- ref {s['reference_id']}: f{s['frame0']}→{s['frame1']} "
            f"n={s['n']} peak|Δ|={s['raw_peak_abs_delta']:.3f} last={s['raw_scale_last']:.4f}\n"
        )
    md.append("\n### Curated landmark calibration\n")
    md.append(f"```json\n{json.dumps(cal_curated, indent=2, default=float)[:2500]}\n```\n")
    md.append("\n### Failure modes (window)\n")
    md.append(
        f"- **A:** large-|Δ| rejected={fail['A_conservative_uncertainty']['large_abs_delta_rejected']}/"
        f"{fail['A_conservative_uncertainty']['large_abs_delta_gt_0p02']}; "
        f"rejected despite >2σ={fail['A_conservative_uncertainty']['rejected_despite_gt_2sig']}\n"
        f"- **B:** landmark disagreements={fail['B_estimator_misses_change']['n_landmark_disagreements']}; "
        f"low-conf sign flips={fail['B_estimator_misses_change'].get('n_low_confidence_sign_flips', 'n/a')}\n"
        f"- **C:** refs={fail['C_reference_replacement']['n_unique_references']}, "
        f"short={fail['C_reference_replacement']['n_short_chains_le3']}, "
        f"local max|Δ|={fail['C_reference_replacement']['local_max_abs_delta']:.3f}\n"
    )
    md.append("\n## Direction-only policy (window)\n")
    md.append(
        f"### Original\n- Accepted: {original['n_accepted_directions']} "
        f"({original['availability_pct']:.1f}%) "
        f"exp={original['n_expanding']} con={original['n_contracting']}\n"
    )
    md.append(
        f"\n### Conservative recommendation (prefer)\n"
        f"- residual ≤ **{conservative['max_median_residual']}**, "
        f"significance ≥ **{conservative['min_significance']}**σ, "
        f"`require_scale_valid=False`, block spatial direction conflicts\n"
        f"- Accepted: **{conservative['n_accepted_directions']}** "
        f"({conservative['availability_pct']:.1f}%), newly recovered "
        f"**{conservative['n_newly_recovered']}**\n"
        f"- High-conf landmarks: acc={hi_c['accuracy_pct']:.0f}% opp={hi_c['n_opposite']} "
        f"recovered_correct={hi_c['recovered_correct']} compared={hi_c['n_compared']}\n"
    )
    md.append(
        f"\n### Max-recovery still safe (0 hi/lo opposite, σ≥1.5)\n"
        f"- residual ≤ **{max_recovery['max_median_residual']}**, "
        f"significance ≥ **{max_recovery['min_significance']}**σ\n"
        f"- Accepted: **{max_recovery['n_accepted_directions']}**, newly recovered "
        f"**{max_recovery['n_newly_recovered']}**, "
        f"landmark recovered_correct={hi_m['recovered_correct']}\n"
        f"- Extra accepts beyond conservative are mostly **unvalidated** by curated landmarks\n"
    )
    md.append("\n## Sweep\n\n")
    md.append(
        "| residual | σ thr | accepted | new | avail% | hi_acc% | hi_opp | hi_rec_ok | lo_opp |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    for s in sweep:
        hi = s["landmarks_high_confidence"]
        lo = s["landmarks_low_confidence"]
        md.append(
            f"| {s['max_median_residual']} | {s['min_significance']} | "
            f"{s['n_accepted_directions']} | {s['n_newly_recovered']} | "
            f"{s['availability_pct']:.1f} | {hi['accuracy_pct']:.0f} | "
            f"{hi['n_opposite']} | {hi['recovered_correct']} | {lo['n_opposite']} |\n"
        )
    md.append(
        f"\n## Artifacts\n"
        f"- `{os.path.basename(html_insp)}`\n"
        f"- `large_delta_rejects.html` ({len(cards)} pairs)\n"
        f"- `scale_timeseries.png`\n"
        f"- `summary.json`\n"
    )
    md.append(
        f"\n## Bottom-line recommendation (UI decision/frame {min_fid}..{max_fid})\n\n"
        "1. Keep strict `scale_valid` for magnitude / control fusion.\n"
        "2. Enable **direction-only** acceptance with "
        f"`direction_require_scale_valid=False`, "
        f"`direction_max_median_residual={conservative['max_median_residual']}`, "
        f"`direction_min_significance={conservative['min_significance']}`, "
        "plus spatial leave-one-region conflict veto.\n"
        "3. Do not chase higher residual gates for more accepts until more landmark GT "
        "exists in this window — only curated recoveries should drive thresholds.\n"
        f"4. Thresholds chosen on UI decision/frame_id {min_fid}..{max_fid} only "
        "(ignore post-212 lost-cause segment).\n"
    )
    report = os.path.join(out_dir, "REPORT.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("".join(md))
    print(f"Done.\nReport: {report}\nHTML rejects: {html_rej}")
    print(
        json.dumps(
            {
                "ui_decision_frame_window": [int(min_fid), max_fid],
                "takeoff_frame_id": takeoff_fid,
                "n_pairs": len(enriched),
                "original": original,
                "conservative": {
                    k: conservative[k]
                    for k in (
                        "max_median_residual",
                        "min_significance",
                        "n_accepted_directions",
                        "n_newly_recovered",
                        "availability_pct",
                    )
                },
                "max_recovery": {
                    k: max_recovery[k]
                    for k in (
                        "max_median_residual",
                        "min_significance",
                        "n_accepted_directions",
                        "n_newly_recovered",
                        "availability_pct",
                    )
                },
                "cal_curated_n": cal_curated.get("n_reliable_landmarks"),
                "large_rejects": len(large_rejects),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
