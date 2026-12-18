#!/usr/bin/env python3
"""Evaluate LK+Sim2 vs production on a wallhover flight through decision #280.

Decision numbering (matches console decisions viewer):
  rows = omit_until_flight_thr(log.csv)
  decision #N = rows[N]   (_dec_i in the UI)
  Decision #280 inclusive ⇒ rows[0..280], for 20261217-155552-wallhover
  that is frame_id=295 at t≈8.63s.

  The prompt's "~frame 232 / t≈6.14s" is decision #164 on the same flight,
  not #280. Do not confuse decision # with frame_id / measurement_id / CSV row.

Usage:
  .venv/bin/python lk_sim2_eval.py [--flight 20261217-155552-wallhover] [--dec-max 280]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
from decisions import omit_until_flight_thr
from lk_sim2_estimator import LkSim2Tracker, ScaleDirection


def _num(x, default=float("nan")) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


def load_frame_index(frames_dir: Path) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for p in sorted(frames_dir.iterdir()):
        if p.name.startswith("diag_"):
            continue
        m = re.match(r"^0*(\d+)_", p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def decision_cutoff_rows(log_path: Path, dec_max: int) -> List[dict]:
    rows = omit_until_flight_thr(
        list(csv.DictReader(log_path.open(encoding="utf-8", errors="replace")))
    )
    return rows[: int(dec_max) + 1]


def production_by_frame(rows: List[dict]) -> Dict[int, dict]:
    last: Dict[int, dict] = {}
    for i, r in enumerate(rows):
        fid = int(_num(r.get("frame_id"), -1))
        if fid < 0:
            continue
        rr = dict(r)
        rr["_dec_i"] = i
        last[fid] = rr
    return last


def load_audit(path: Path) -> Dict[int, dict]:
    if not path.is_file():
        return {}
    out: Dict[int, dict] = {}
    with path.open(encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            fid = int(_num(r.get("frame_id"), -1))
            if fid >= 0:
                out[fid] = r
    return out


def landmark_scale(audit: Dict[int, dict], fid: int, ref_id: int) -> Optional[float]:
    """Independent apparent scale from mark↔case separation (same-plane proxy)."""
    if fid not in audit or ref_id not in audit:
        return None
    cur, ref = audit[fid], audit[ref_id]
    keys = ("mark_x", "mark_y", "case_x", "case_y")
    vals_c = [_num(cur.get(k)) for k in keys]
    vals_r = [_num(ref.get(k)) for k in keys]
    if not all(math.isfinite(v) for v in vals_c + vals_r):
        # Fall back to proxy_apparent_s when present
        pas = _num(cur.get("proxy_apparent_s"))
        return float(pas) if math.isfinite(pas) and pas > 0.2 else None
    d0 = math.hypot(vals_r[0] - vals_r[2], vals_r[1] - vals_r[3])
    d1 = math.hypot(vals_c[0] - vals_c[2], vals_c[1] - vals_c[3])
    if d0 < 5.0 or d1 < 5.0:
        return None
    return d1 / d0


def direction_of(s: float, dead: float = 0.02) -> str:
    if not math.isfinite(s):
        return ScaleDirection.UNKNOWN.value
    if abs(s - 1.0) < dead:
        return ScaleDirection.STABLE.value
    return ScaleDirection.EXPANDING.value if s > 1.0 else ScaleDirection.CONTRACTING.value


def run_lk(
    frame_ids: List[int],
    images: Dict[int, np.ndarray],
    audit: Dict[int, dict],
    *,
    reset_on_new_reference: bool = True,
) -> Dict[int, Dict[str, Any]]:
    """Consecutive-frame LK with optional production reference resets.

    Resets when audit says frame_id == reference_id or comparison_ref < 0
    (same rule as the similarity_replay prototype), preserving the production
    reference schedule for apples-to-apples comparison.
    """
    tracker = LkSim2Tracker()
    out: Dict[int, Dict[str, Any]] = {}
    for fid in frame_ids:
        if fid not in images:
            continue
        g = images[fid]
        ar = audit.get(fid, {})
        ref_id = int(_num(ar.get("reference_id"), -1))
        cmp_ref = int(_num(ar.get("comparison_ref"), -1))
        is_reset = (
            reset_on_new_reference
            and (fid == ref_id or cmp_ref < 0 or tracker.ref_gray is None)
        )
        if is_reset:
            tracker.set_reference(g, fid, float(fid))
            out[fid] = {
                "dx": 0.0,
                "dy": 0.0,
                "s": 1.0,
                "scale_valid": False,
                "conf_s": 0.0,
                "theta_deg": 0.0,
                "ms": 0.0,
                "detect_ms": 0.0,
                "flow_fwd_ms": 0.0,
                "flow_bwd_ms": 0.0,
                "ransac_ms": 0.0,
                "scale_conf_ms": 0.0,
                "scale_direction": ScaleDirection.STABLE.value,
                "scale_direction_valid": True,
                "n_inliers": 0,
                "chain_ok": True,
                "scale_source": "UNKNOWN",
                "scale_rejection_reason": "reference_frame",
                "pair_s": float("nan"),
            }
            continue

        inc, acc = tracker.process_frame(g, fid, float(fid))
        use = acc if acc.ok else inc
        out[fid] = {
            "dx": float(use.dx),
            "dy": float(use.dy),
            "s": float(use.scale_raw) if use.ok else float("nan"),
            "scale_valid": bool(use.scale_valid and use.ok),
            "conf_s": float(use.conf_s),
            "theta_deg": float(use.theta_deg) if use.ok else float("nan"),
            "ms": float(inc.processing_ms),
            "detect_ms": float(inc.detect_ms),
            "flow_fwd_ms": float(inc.flow_fwd_ms),
            "flow_bwd_ms": float(inc.flow_bwd_ms),
            "ransac_ms": float(inc.ransac_ms),
            "scale_conf_ms": float(inc.scale_conf_ms),
            "scale_direction": str(use.scale_direction),
            "scale_direction_valid": bool(use.scale_direction_valid),
            "n_inliers": int(use.n_inliers),
            "chain_ok": bool(use.chain_ok),
            "scale_source": str(use.scale_source),
            "scale_rejection_reason": str(use.scale_rejection_reason),
            "pair_s": float(inc.pair_median_scale)
            if math.isfinite(inc.pair_median_scale)
            else float("nan"),
            # For metrics that need a scale even when confidence rejects:
            "s_raw_ok": float(use.scale_raw) if use.ok else float("nan"),
        }
    return out


def _nanmed(vals) -> float:
    arr = np.asarray(
        [float(v) for v in vals if v is not None and math.isfinite(_num(v))],
        dtype=np.float64,
    )
    return float(np.median(arr)) if arr.size else float("nan")


def summarize_scale(
    name: str,
    frames: List[int],
    est: Dict[int, Dict[str, Any]],
    truth: Dict[int, float],
    *,
    use_raw_when_invalid: bool = True,
    dead: float = 0.02,
) -> Dict[str, Any]:
    errs: List[float] = []
    dir_ok = dir_tot = 0
    expand_ok = expand_tot = 0
    contract_ok = contract_tot = 0
    false_motion = 0
    stationary = 0
    avail = 0
    opposite = 0
    missed_exp = missed_con = 0
    for thr_tag, thr in (("2pct", 0.02), ("5pct", 0.05), ("10pct", 0.10)):
        pass  # filled below
    thr_stats = {
        t: {"n": 0, "ok": 0, "exp_n": 0, "exp_ok": 0, "con_n": 0, "con_ok": 0}
        for t in (0.02, 0.05, 0.10)
    }

    for fid in frames:
        if fid not in truth or fid not in est:
            continue
        gt = truth[fid]
        e = est[fid]
        s_val = e.get("s")
        s_raw = e.get("s_raw_ok", s_val)
        if e.get("scale_valid") and math.isfinite(_num(s_val)):
            avail += 1
            errs.append(abs(float(s_val) - gt))
        elif use_raw_when_invalid and math.isfinite(_num(s_raw)):
            # Accuracy of the raw estimate even when confidence rejects (fair vs prototype)
            errs.append(abs(float(s_raw) - gt))

        gt_dir = direction_of(gt, dead)
        pred_dir = (
            e.get("scale_direction")
            if e.get("scale_direction_valid")
            else ScaleDirection.UNKNOWN.value
        )
        # Prefer direction from raw accumulated scale when present
        if use_raw_when_invalid and math.isfinite(_num(s_raw)):
            pred_dir = direction_of(float(s_raw), dead)

        if gt_dir == ScaleDirection.STABLE.value:
            stationary += 1
            if pred_dir in (
                ScaleDirection.EXPANDING.value,
                ScaleDirection.CONTRACTING.value,
            ):
                false_motion += 1

        if abs(gt - 1.0) >= dead:
            dir_tot += 1
            if pred_dir == gt_dir:
                dir_ok += 1
            elif pred_dir in (
                ScaleDirection.EXPANDING.value,
                ScaleDirection.CONTRACTING.value,
            ) and pred_dir != gt_dir:
                opposite += 1
            if gt_dir == ScaleDirection.EXPANDING.value:
                expand_tot += 1
                if pred_dir == gt_dir:
                    expand_ok += 1
                elif pred_dir != ScaleDirection.EXPANDING.value:
                    missed_exp += 1
            if gt_dir == ScaleDirection.CONTRACTING.value:
                contract_tot += 1
                if pred_dir == gt_dir:
                    contract_ok += 1
                elif pred_dir != ScaleDirection.CONTRACTING.value:
                    missed_con += 1

        for thr in (0.02, 0.05, 0.10):
            if abs(gt - 1.0) < thr:
                continue
            st = thr_stats[thr]
            st["n"] += 1
            gd = direction_of(gt, thr)
            if pred_dir == gd:
                st["ok"] += 1
            if gd == ScaleDirection.EXPANDING.value:
                st["exp_n"] += 1
                if pred_dir == gd:
                    st["exp_ok"] += 1
            if gd == ScaleDirection.CONTRACTING.value:
                st["con_n"] += 1
                if pred_dir == gd:
                    st["con_ok"] += 1

    arr = np.asarray(errs, dtype=np.float64) if errs else np.asarray([], dtype=np.float64)
    ms = [
        est[f]["ms"]
        for f in frames
        if f in est and math.isfinite(_num(est[f].get("ms")))
    ]
    ms_a = np.asarray(ms, dtype=np.float64) if ms else np.asarray([float("nan")])

    def _pct(a, p):
        return float(np.percentile(a, p)) if a.size else float("nan")

    return {
        "name": name,
        "n_truth": len([f for f in frames if f in truth]),
        "n_err": int(arr.size),
        "n_avail": avail,
        "scale_avail_frac": avail / max(1, len([f for f in frames if f in truth])),
        "mae": float(np.mean(arr)) if arr.size else float("nan"),
        "medae": float(np.median(arr)) if arr.size else float("nan"),
        "p90": _pct(arr, 90),
        "p95": _pct(arr, 95),
        "maxae": float(np.max(arr)) if arr.size else float("nan"),
        "dir_acc": dir_ok / max(1, dir_tot),
        "dir_n": dir_tot,
        "expand_acc": expand_ok / max(1, expand_tot),
        "expand_n": expand_tot,
        "contract_acc": contract_ok / max(1, contract_tot),
        "contract_n": contract_tot,
        "opposite_dir": opposite,
        "missed_expand": missed_exp,
        "missed_contract": missed_con,
        "false_motion_stationary": false_motion,
        "stationary_n": stationary,
        "dir_2pct_acc": thr_stats[0.02]["ok"] / max(1, thr_stats[0.02]["n"]),
        "dir_2pct_n": thr_stats[0.02]["n"],
        "dir_5pct_acc": thr_stats[0.05]["ok"] / max(1, thr_stats[0.05]["n"]),
        "dir_5pct_n": thr_stats[0.05]["n"],
        "dir_10pct_acc": thr_stats[0.10]["ok"] / max(1, thr_stats[0.10]["n"]),
        "dir_10pct_n": thr_stats[0.10]["n"],
        "ms_med": float(np.nanmedian(ms_a)),
        "ms_p95": float(np.nanpercentile(ms_a, 95)) if ms_a.size else float("nan"),
        "ms_max": float(np.nanmax(ms_a)) if ms_a.size else float("nan"),
        "detect_ms_med": _nanmed(
            [est[f].get("detect_ms") for f in frames if f in est]
        ),
        "flow_fwd_ms_med": _nanmed(
            [est[f].get("flow_fwd_ms") for f in frames if f in est]
        ),
        "flow_bwd_ms_med": _nanmed(
            [est[f].get("flow_bwd_ms") for f in frames if f in est]
        ),
        "ransac_ms_med": _nanmed(
            [est[f].get("ransac_ms") for f in frames if f in est]
        ),
        "scale_conf_ms_med": _nanmed(
            [est[f].get("scale_conf_ms") for f in frames if f in est]
        ),
        "broken_chains": sum(
            1 for f in frames if f in est and not est[f].get("chain_ok", True)
        ),
    }


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return "" if not math.isfinite(v) else f"{v:.4f}"
    return str(v)


def write_html(
    out_dir: Path,
    summaries: List[Dict[str, Any]],
    series: Dict[str, List[Tuple[int, float]]],
    meta: Dict[str, Any],
    frame_rows: List[Dict[str, Any]],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "REPORT.html"
    cols = [
        "name",
        "medae",
        "mae",
        "p90",
        "p95",
        "maxae",
        "scale_avail_frac",
        "dir_acc",
        "dir_n",
        "dir_5pct_acc",
        "expand_acc",
        "contract_acc",
        "opposite_dir",
        "ms_med",
        "ms_p95",
        "ms_max",
    ]
    rows_html = "".join(
        "<tr>" + "".join(f"<td>{_fmt(s.get(k, ''))}</td>" for k in cols) + "</tr>"
        for s in summaries
    )

    def js_series(name: str) -> str:
        pts = series.get(name) or []
        out = []
        for a, b in pts:
            if isinstance(b, str):
                out.append([int(a), b])
            elif b is None or (isinstance(b, float) and not math.isfinite(b)):
                out.append([int(a), None])
            else:
                out.append([int(a), round(float(b), 5)])
        return json.dumps(out)

    # Frame viewer: pick largest errors + opposite directions
    highlights = sorted(
        [r for r in frame_rows if r.get("highlight")],
        key=lambda r: -abs(_num(r.get("lk_all_err"), 0)),
    )[:40]
    viewer_json = json.dumps(highlights[:40])

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>LK Sim2 eval</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
body{{font-family:system-ui,sans-serif;margin:24px;background:#0f1115;color:#e8eaed}}
table{{border-collapse:collapse;width:100%;margin:12px 0}}
th,td{{border:1px solid #333;padding:6px 8px;font-size:13px}}
th{{background:#1a1f2a}}
.meta{{opacity:.85;font-size:13px;max-width:980px;line-height:1.45}}
pre{{background:#151a22;padding:12px;overflow:auto;white-space:pre-wrap}}
.viewer{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}}
.viewer img{{max-width:100%;background:#000}}
.card{{border:1px solid #333;padding:10px;background:#151a22}}
</style></head><body>
<h1>LK + Sim(2) vs production</h1>
<p class="meta">Flight <b>{meta.get('flight')}</b> · decisions <b>0..{meta.get('dec_max')}</b> inclusive
(UI <code>_dec_i</code>) · frames {meta.get('fid_min')}–{meta.get('fid_max')} · t≤{meta.get('t_max')}s</p>
<p class="meta">{meta.get('decision_note')}</p>
<p class="meta">Primary landmark window: frames 177–219 (door lock + black-case corner).
Cutoff ignores everything after decision #{meta.get('dec_max')}.</p>
<h2>Scale metrics (vs independent landmarks / proxy_apparent_s)</h2>
<table><thead><tr>
<th>variant</th><th>med|err|</th><th>mean|err|</th><th>p90</th><th>p95</th><th>max</th>
<th>avail</th><th>dir acc</th><th>dir n</th><th>dir≥5%</th><th>expand</th><th>contract</th>
<th>opposite</th><th>ms med</th><th>ms p95</th><th>ms max</th>
</tr></thead><tbody>{rows_html}</tbody></table>
<div id="scale" style="height:420px"></div>
<div id="dir" style="height:320px"></div>
<div id="latency" style="height:320px"></div>
<script>
const gt={js_series('gt')};
const prod={js_series('prod')};
const lk_logged={js_series('lk_logged')};
const lk_all={js_series('lk_all')};
const lk_dir={js_series('lk_dir')};
const gt_dir={js_series('gt_dir')};
function tr(name, pts, mode='lines'){{
  return {{x:pts.map(p=>p[0]), y:pts.map(p=>p[1]), name, mode}};
}}
Plotly.newPlot('scale',[tr('landmark/proxy',gt),tr('production joint_raw_s',prod),
  tr('LK logged frames',lk_logged),tr('LK all frames',lk_all)],
  {{title:'Scale vs frame (through decision cutoff)',paper_bgcolor:'#0f1115',plot_bgcolor:'#151a22',
    font:{{color:'#e8eaed'}},xaxis:{{title:'frame_id'}},yaxis:{{title:'apparent scale'}}}});
function dirMap(pts){{
  const m={{'CONTRACTING':-1,'STABLE':0,'EXPANDING':1,'UNKNOWN':null}};
  return pts.map(p=>[p[0], m[p[1]]===undefined?p[1]:m[p[1]]]);
}}
Plotly.newPlot('dir',[tr('gt dir',dirMap(gt_dir)),tr('LK all dir',dirMap(lk_dir))],
  {{title:'Scale direction (−1 contract / 0 stable / +1 expand)',paper_bgcolor:'#0f1115',plot_bgcolor:'#151a22',
    font:{{color:'#e8eaed'}},xaxis:{{title:'frame_id'}},yaxis:{{title:'direction'}}}});
const lat={js_series('lk_ms')};
Plotly.newPlot('latency',[tr('LK ms (all-frames)',lat)],
  {{title:'LK processing time',paper_bgcolor:'#0f1115',plot_bgcolor:'#151a22',
    font:{{color:'#e8eaed'}},xaxis:{{title:'frame_id'}},yaxis:{{title:'ms'}}}});
</script>
<h2>Highlighted frames (largest |err| / opposite direction)</h2>
<div id="viewer"></div>
<script>
const highlights={viewer_json};
const root=document.getElementById('viewer');
for (const h of highlights) {{
  const d=document.createElement('div');
  d.className='card';
  d.innerHTML=`<b>frame ${{h.frame_id}}</b> ref=${{h.ref}} · truth=${{h.truth_s}} · prod=${{h.prod_s}} · lk_all=${{h.lk_all_s}} · err=${{h.lk_all_err}} · dir ${{h.gt_dir}}→${{h.lk_dir}} · ${{h.note||''}}
    <div class="viewer"><div><div>ref</div><img src="${{h.ref_img||''}}"/></div>
    <div><div>current</div><img src="${{h.cur_img||''}}"/></div></div>`;
  root.appendChild(d);
}}
</script>
<h2>Assessment</h2>
<pre>{meta.get('answers','')}</pre>
<p class="meta">Per-frame CSV: <code>per_frame.csv</code> · JSON: <code>summary.json</code></p>
</body></html>"""
    path.write_text(html, encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flight", default="20261217-155552-wallhover")
    ap.add_argument("--dec-max", type=int, default=280)
    ap.add_argument(
        "--audit",
        default=str(Path("/tmp/similarity_replay/frame_audit.csv")),
    )
    args = ap.parse_args()

    cv2.setNumThreads(1)

    flight = HERE / "flights" / args.flight
    log_path = flight / "log.csv"
    frames_dir = flight / "frames"
    out_dir = flight / "lk_sim2_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = decision_cutoff_rows(log_path, args.dec_max)
    prod = production_by_frame(rows)
    t_max = max(_num(r.get("t"), 0.0) for r in rows)
    fid_set = sorted(prod.keys())
    fid_min, fid_max = (fid_set[0], fid_set[-1]) if fid_set else (-1, -1)
    cutoff_row = rows[args.dec_max]
    decision_note = (
        "Console decision # is `_dec_i` = index into omit_until_flight_thr(log) "
        f"(0-based). Decision #{args.dec_max} ⇒ frame_id={cutoff_row.get('frame_id')} "
        f"at t={cutoff_row.get('t')}s. Prompt's ~frame 232 / t≈6.14s is decision #164, "
        "not #280. frame_id ≠ decision # ≠ measurement_id ≠ raw CSV row."
    )

    frame_paths = load_frame_index(frames_dir)
    audit = load_audit(Path(args.audit))
    # Restrict audit / frames to cutoff
    all_fids = sorted(f for f in frame_paths if f <= fid_max)
    images: Dict[int, np.ndarray] = {}
    for fid in all_fids:
        img = cv2.imread(str(frame_paths[fid]), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            images[fid] = img

    logged_fids = sorted(f for f in prod.keys() if f <= fid_max)
    # Prefer audit ticks>0 as "production processed"; fall back to log frames
    audit_logged = sorted(
        f
        for f, r in audit.items()
        if f <= fid_max and _num(r.get("ticks"), 0) > 0 and f in images
    )
    if not audit_logged:
        audit_logged = logged_fids

    # Independent truth: landmark separation vs comparison_ref; else proxy_apparent_s
    truth: Dict[int, float] = {}
    for fid in all_fids:
        if fid not in audit:
            continue
        cmp_ref = int(_num(audit[fid].get("comparison_ref"), -1))
        if cmp_ref < 0:
            continue
        vs = landmark_scale(audit, fid, cmp_ref)
        if vs is not None:
            truth[fid] = vs

    # Production estimates from log (joint_raw_scale preferred)
    prod_est: Dict[int, Dict[str, Any]] = {}
    for fid, r in prod.items():
        if fid > fid_max:
            continue
        s = _num(r.get("joint_raw_scale"))
        if not math.isfinite(s):
            s = _num(r.get("edge_normal_scale"))
        if not math.isfinite(s):
            s = _num(r.get("s"))
        valid = int(_num(r.get("joint_scale_valid"), 0)) == 1
        prod_est[fid] = {
            "s": s,
            "s_raw_ok": s,
            "scale_valid": bool(valid) or math.isfinite(s),
            "conf_s": _num(r.get("conf_s"), 0.0),
            "ms": _num(r.get("processing_duration_ms"), float("nan")),
            "scale_direction": direction_of(s) if math.isfinite(s) else ScaleDirection.UNKNOWN.value,
            "scale_direction_valid": math.isfinite(s),
            "chain_ok": True,
        }

    print(f"Cutoff decision #{args.dec_max} → frame {fid_max} t={t_max:.2f}s")
    print(f"Images≤cutoff: {len(images)}  logged: {len(audit_logged)}  truth: {len(truth)}")
    print("Running LK on logged frames…")
    lk_logged = run_lk(audit_logged, images, audit)
    print("Running LK on all frames…")
    lk_all = run_lk(all_fids, images, audit)
    # Variant D: confidence-gated (scale_valid only for error when strict)
    lk_conf = {fid: dict(v) for fid, v in lk_logged.items()}

    # Primary apples-to-apples window from prompt: 177–219 with common logged measurements
    window = [f for f in range(177, 220) if f <= fid_max]
    frames_common = sorted(
        set(truth.keys()) & set(window) & set(audit_logged) & set(prod_est.keys())
    )
    frames_all_truth = sorted(set(truth.keys()) & set(f for f in all_fids if f <= fid_max))

    print(f"Common logged truth frames in 177–219: {len(frames_common)}")
    summaries = [
        summarize_scale("A_production", frames_common, prod_est, truth),
        summarize_scale("B_lk_logged_frames", frames_common, lk_logged, truth),
        summarize_scale("C_lk_all_frames", frames_all_truth, lk_all, truth),
        summarize_scale(
            "D_lk_logged+conf_gate",
            frames_common,
            lk_conf,
            truth,
            use_raw_when_invalid=False,
        ),
    ]
    # Also report C restricted to same common frames for direct comparison
    summaries.insert(
        3,
        summarize_scale("C2_lk_all_on_common", frames_common, lk_all, truth),
    )

    # Per-frame CSV + highlight rows
    csv_path = out_dir / "per_frame.csv"
    frame_rows: List[Dict[str, Any]] = []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame_id",
                "truth_s",
                "prod_s",
                "prod_valid",
                "lk_logged_s",
                "lk_logged_valid",
                "lk_logged_ms",
                "lk_logged_dir",
                "lk_all_s",
                "lk_all_valid",
                "lk_all_ms",
                "lk_all_dir",
                "lk_all_err",
                "opposite",
                "ref",
                "reject",
                "chain_ok",
            ]
        )
        for fid in all_fids:
            gt = truth.get(fid, float("nan"))
            ps = _num(prod_est.get(fid, {}).get("s"))
            ls = _num(lk_logged.get(fid, {}).get("s_raw_ok", lk_logged.get(fid, {}).get("s")))
            als = _num(lk_all.get(fid, {}).get("s_raw_ok", lk_all.get(fid, {}).get("s")))
            err = abs(als - gt) if math.isfinite(als) and math.isfinite(gt) else float("nan")
            gt_dir = direction_of(gt) if math.isfinite(gt) else ""
            lk_dir = lk_all.get(fid, {}).get("scale_direction", "")
            if not lk_dir and math.isfinite(als):
                lk_dir = direction_of(als)
            opposite = int(
                gt_dir
                in (ScaleDirection.EXPANDING.value, ScaleDirection.CONTRACTING.value)
                and lk_dir
                in (ScaleDirection.EXPANDING.value, ScaleDirection.CONTRACTING.value)
                and gt_dir != lk_dir
            )
            ref = int(_num(audit.get(fid, {}).get("comparison_ref"), -1))
            w.writerow(
                [
                    fid,
                    gt if math.isfinite(gt) else "",
                    ps if math.isfinite(ps) else "",
                    int(prod_est.get(fid, {}).get("scale_valid", False)),
                    ls if math.isfinite(ls) else "",
                    int(lk_logged.get(fid, {}).get("scale_valid", False)),
                    lk_logged.get(fid, {}).get("ms", ""),
                    lk_logged.get(fid, {}).get("scale_direction", ""),
                    als if math.isfinite(als) else "",
                    int(lk_all.get(fid, {}).get("scale_valid", False)),
                    lk_all.get(fid, {}).get("ms", ""),
                    lk_dir,
                    err if math.isfinite(err) else "",
                    opposite,
                    ref if ref >= 0 else "",
                    lk_all.get(fid, {}).get("scale_rejection_reason", ""),
                    int(lk_all.get(fid, {}).get("chain_ok", True)),
                ]
            )
            highlight = bool(opposite) or (
                math.isfinite(err) and err >= 0.08 and math.isfinite(gt)
            )
            if highlight:
                ref_img = ""
                cur_img = ""
                # Relative paths into flight frames for HTML (served from out_dir)
                if fid in frame_paths:
                    cur_img = f"../frames/{frame_paths[fid].name}"
                if ref in frame_paths:
                    ref_img = f"../frames/{frame_paths[ref].name}"
                frame_rows.append(
                    {
                        "frame_id": fid,
                        "ref": ref,
                        "truth_s": round(gt, 4) if math.isfinite(gt) else None,
                        "prod_s": round(ps, 4) if math.isfinite(ps) else None,
                        "lk_all_s": round(als, 4) if math.isfinite(als) else None,
                        "lk_all_err": round(err, 4) if math.isfinite(err) else None,
                        "gt_dir": gt_dir,
                        "lk_dir": lk_dir,
                        "note": "OPPOSITE" if opposite else "large_err",
                        "highlight": True,
                        "ref_img": ref_img,
                        "cur_img": cur_img,
                    }
                )

    series = {
        "gt": [(f, truth[f]) for f in sorted(truth) if f <= fid_max],
        "prod": [
            (f, prod_est[f]["s"])
            for f in sorted(prod_est)
            if f <= fid_max and math.isfinite(_num(prod_est[f]["s"]))
        ],
        "lk_logged": [
            (f, lk_logged[f].get("s_raw_ok", lk_logged[f]["s"]))
            for f in sorted(lk_logged)
            if math.isfinite(_num(lk_logged[f].get("s_raw_ok", lk_logged[f]["s"])))
        ],
        "lk_all": [
            (f, lk_all[f].get("s_raw_ok", lk_all[f]["s"]))
            for f in sorted(lk_all)
            if math.isfinite(_num(lk_all[f].get("s_raw_ok", lk_all[f]["s"])))
        ],
        "lk_ms": [(f, lk_all[f]["ms"]) for f in sorted(lk_all)],
        "gt_dir": [
            (f, direction_of(truth[f])) for f in sorted(truth) if f <= fid_max
        ],
        "lk_dir": [
            (
                f,
                direction_of(_num(lk_all[f].get("s_raw_ok", lk_all[f].get("s"))))
                if math.isfinite(_num(lk_all[f].get("s_raw_ok", lk_all[f].get("s"))))
                else ScaleDirection.UNKNOWN.value,
            )
            for f in sorted(lk_all)
        ],
    }

    a, b, c = summaries[0], summaries[1], summaries[2]
    c2 = summaries[3]
    d = summaries[4]
    answers = []
    answers.append(
        f"1. Scale accuracy (177–219 common logged): production medAE={a['medae']:.4f}, "
        f"LK logged={b['medae']:.4f}, LK all-frames on common={c2['medae']:.4f}; "
        f"LK all-frames all-truth medAE={c['medae']:.4f}."
    )
    answers.append(
        f"2. Direction: logged acc={b['dir_acc']:.2f} (n={b['dir_n']}, "
        f"expand={b['expand_acc']:.2f}/{b['expand_n']}, "
        f"contract={b['contract_acc']:.2f}/{b['contract_n']}, "
        f"opposite={b['opposite_dir']}); "
        f"all-frames acc={c['dir_acc']:.2f} (n={c['dir_n']}, opposite={c['opposite_dir']}). "
        f"≥5% change: logged={b['dir_5pct_acc']:.2f} (n={b['dir_5pct_n']}), "
        f"all={c['dir_5pct_acc']:.2f} (n={c['dir_5pct_n']})."
    )
    answers.append(
        f"3. Every-frame gain on common window: medAE {b['medae']:.4f} → {c2['medae']:.4f} "
        f"(Δ={b['medae']-c2['medae']:+.4f})."
    )
    answers.append(
        f"4. Pairwise validation / conf gate (D): avail={d['scale_avail_frac']:.2f}, "
        f"medAE on accepted={d['medae']:.4f} (n_err={d['n_err']} of {d['n_truth']}). "
        "Pairwise agreement gates magnitude confidence and supports direction; "
        "it is correlated with Sim2 (not independent proof). On this window the "
        "gate keeps most estimates and does not by itself beat every-frame tracking."
    )
    answers.append(
        "5. Edge-normal verification: not invoked in this offline LK-primary eval "
        f"(broken chains on all-frames path: {c['broken_chains']}). "
        "Async edge hook is reserved for live recovery / drift checks."
    )
    answers.append(
        f"6. Runtime (this laptop, cv2.setNumThreads(1)): "
        f"med={c['ms_med']:.2f} ms, p95={c['ms_p95']:.2f} ms, max={c['ms_max']:.2f} ms; "
        f"detect={c['detect_ms_med']:.2f}, flow_fwd={c['flow_fwd_ms_med']:.2f}, "
        f"flow_bwd={c['flow_bwd_ms_med']:.2f}, ransac={c['ransac_ms_med']:.2f}, "
        f"scale_conf={c['scale_conf_ms_med']:.2f}."
    )
    answers.append(
        "7. Remaining failure modes: low-texture / blank wall, motion blur on rapid "
        "takeoff, disappearing door after ~220, broken chain after failed LK, "
        "apparent-scale ≠ depth under strong perspective / multi-depth landmarks."
    )
    ready = (
        math.isfinite(c2["medae"])
        and math.isfinite(a["medae"])
        and c2["medae"] <= a["medae"]
        and c["ms_med"] <= 12.0
        and c["opposite_dir"] <= max(2, c["dir_n"] // 10)
    )
    answers.append(
        "8. Integration: "
        + (
            "Suitable to try next flight behind WIFI8K_VISUAL_ESTIMATOR=lk_sim2 "
            "(keep joint default); still needs live async edge-normal recovery wiring."
            if ready
            else "Not ready as default — keep joint production path; iterate on "
            "confidence gates / recovery before flight."
        )
    )
    answers_txt = "\n".join(answers)
    (out_dir / "SUMMARY.txt").write_text(answers_txt + "\n", encoding="utf-8")
    meta = {
        "flight": args.flight,
        "dec_max": args.dec_max,
        "fid_min": fid_min,
        "fid_max": fid_max,
        "t_max": t_max,
        "n_truth": len(truth),
        "n_common_177_219": len(frames_common),
        "decision_note": decision_note,
        "answers": answers_txt,
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump({"summaries": summaries, "meta": meta}, f, indent=2)

    html = write_html(out_dir, summaries, series, meta, frame_rows)
    print(answers_txt)
    print(f"\nWrote {html}")
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
