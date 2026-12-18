"""Aggregate the preprocess benchmark. Does not fly and does not change config."""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

from image_preprocess import experiment_configs
from preprocess_bench import (
    HOLDOUT,
    OUT,
    SELECTION,
    _degrade,
    _gray,
    _warp,
    load_flight,
)
from wall_hover_vision import match_pair

HERE = os.path.dirname(os.path.abspath(__file__))
METRIC_KEYS = (
    "frames",
    "origin_features",
    "abs_pct",
    "rel_pct",
    "any_pct",
    "abs_loss_100",
    "abs_loss_250",
    "abs_loss_500",
    "abs_loss_1000",
    "longest_abs_loss_s",
    "any_loss_250",
    "untracked_s",
    "ref_replacements",
    "failed_acquisitions",
    "mean_ref_lifetime_s",
    "mean_detected",
    "mean_tracked",
    "mean_inliers",
    "inlier_pct_of_tracked",
    "mean_cell_fraction",
    "mean_fb",
    "median_reproj",
    "jitter_dx",
    "jitter_dy",
    "jitter_dtheta",
    "jitter_dscale",
    "implausible_jumps",
    "stationary_abs_rms_px",
    "stationary_samples",
)


def _r(v, n=4):
    if v is None:
        return None
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, float) or isinstance(v, np.floating):
        if not np.isfinite(v):
            return None
        return round(float(v), n)
    return v


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _load_jsonl(name):
    path = os.path.join(OUT, name)
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _slim(row):
    out = {"flight": row["flight"], "config": row["config"], "tag": row.get("tag")}
    for k in METRIC_KEYS:
        out[k] = _r(row.get(k))
    proc = row.get("process_ms") or {}
    pre = row.get("preprocess_ms") or {}
    out["process_mean_ms"] = _r(proc.get("mean"))
    out["process_median_ms"] = _r(proc.get("median"))
    out["process_p95_ms"] = _r(proc.get("p95"))
    out["process_p99_ms"] = _r(proc.get("p99"))
    out["process_max_ms"] = _r(proc.get("max"))
    for gate in (10, 20, 50, 80):
        out[f"over_{gate}ms"] = int(proc.get(f"over_{gate}ms") or 0)
    out["preprocess_mean_ms"] = _r(pre.get("mean"))
    out["preprocess_p95_ms"] = _r(pre.get("p95"))
    out["preprocess_max_ms"] = _r(pre.get("max"))
    return out


def _runs(mask):
    """Return (start, end exclusive, length) for True runs."""
    runs = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i, i - start))
            start = None
    if start is not None:
        runs.append((start, len(mask), len(mask) - start))
    return runs


def _family(key: str) -> str:
    if key == "none":
        return "none"
    mode = "det" if key.endswith("_det") else "full"
    if key.startswith("bilateral_d5_c25_unsharp"):
        method = "bilateral+unsharp"
    elif key.startswith("clahe_") and "_unsharp_" in key:
        method = "clahe+unsharp"
    elif key.startswith("unsharp_"):
        method = "unsharp"
    elif key.startswith("clahe_"):
        method = "clahe"
    elif key.startswith("bilateral_"):
        method = "bilateral"
    elif key.startswith("gaussian_"):
        method = "gaussian"
    else:
        method = key
    return f"{method} {mode}"


def synthetic_detail(image_bgr, prep):
    import wall_flow_v3

    matcher = wall_flow_v3
    matcher._prep = prep
    h, w = _gray(image_bgr).shape
    rng = np.random.RandomState(20261216)
    transforms = []
    for tx in (0.5, 1, 2, 5, 10, 20):
        transforms.append((f"shift_{tx:g}px", tx, 0.0, 0.0, 1.0, "shift"))
    for deg in (1, 3, 5, 10):
        transforms.append((f"rot_{deg:g}deg", 0.0, 0.0, float(deg), 1.0, "rot"))
    for pct in (1, 2, 5, 10):
        transforms.append((f"scale_{pct:g}pct", 0.0, 0.0, 0.0, 1.0 + pct / 100.0, "scale"))
    transforms.append(("combined", 5.0, -3.0, 3.0, 1.02, "combined"))
    transforms.append(("still", 0.0, 0.0, 0.0, 1.0, "still"))
    kinds = ("clean", "jpeg75", "jpeg40", "noise", "blur", "bright", "contrast")
    by_tf = {name: [] for name, *_ in transforms}
    by_kind = {k: [] for k in kinds}
    jpeg_det, jpeg_inl = [], []
    for name, tx, ty, deg, scale, group in transforms:
        warped = _warp(image_bgr, tx, ty, deg, scale)
        margin = int(max(8, abs(tx) + 2, abs(ty) + 2, min(h, w) * (abs(deg) / 90.0) * 0.5))
        margin = min(margin, min(h, w) // 5)
        mask = np.zeros((h, w), np.uint8)
        mask[margin : h - margin, margin : w - margin] = 255
        for kind in kinds:
            cur = _degrade(warped, kind, rng) if kind != "clean" else warped
            hit = match_pair(matcher, _gray(image_bgr), _gray(cur), allow_wide=False, mask=mask)
            if hit is None:
                rec = {"ok": 0, "trans": None, "rot": None, "scale": None, "detected": 0, "inliers": 0}
            else:
                rec = {
                    "ok": 1,
                    "trans": float(np.hypot(hit["x"] - tx, hit["y"] - ty)),
                    "rot": abs(float(np.degrees(hit["pose"].theta)) - deg),
                    "scale": abs(float(hit["s"]) - scale),
                    "detected": int(hit.get("n_detected") or 0),
                    "inliers": int(hit["n"]),
                }
            by_tf[name].append(rec)
            by_kind[kind].append(rec)
            if kind == "jpeg40" and rec["ok"]:
                jpeg_det.append(rec["detected"])
                jpeg_inl.append(rec["inliers"])

    def pack(recs, want_rot=False, want_scale=False):
        ok = [r for r in recs if r["ok"]]
        trans = [r["trans"] for r in ok if r["trans"] is not None]
        out = {
            "trials": len(recs),
            "success_pct": _r(100.0 * len(ok) / len(recs) if recs else 0.0, 2),
            "median_trans_px": _r(float(np.median(trans)) if trans else None, 4),
        }
        if want_rot:
            rot = [r["rot"] for r in ok if r["rot"] is not None]
            out["median_rot_deg"] = _r(float(np.median(rot)) if rot else None, 3)
        if want_scale:
            sc = [r["scale"] for r in ok if r["scale"] is not None]
            out["median_scale_err"] = _r(float(np.median(sc)) if sc else None, 5)
        return out

    detail = {
        "by_transform": {
            name: pack(
                recs,
                want_rot=name.startswith("rot") or name == "combined",
                want_scale=name.startswith("scale") or name == "combined",
            )
            for name, recs in by_tf.items()
        },
        "by_kind": {k: pack(v) for k, v in by_kind.items()},
        "jpeg40_mean_detected": _r(float(np.mean(jpeg_det)) if jpeg_det else None, 2),
        "jpeg40_mean_inliers": _r(float(np.mean(jpeg_inl)) if jpeg_inl else None, 2),
    }
    still_by_kind = dict(zip(kinds, by_tf["still"]))
    detail["still_trans_px"] = {k: _r(still_by_kind[k]["trans"], 4) for k in ("clean", "jpeg40", "jpeg75", "noise")}
    detail["still_detected"] = {k: int(still_by_kind[k]["detected"]) for k in ("clean", "jpeg40", "noise")}
    return detail


def _annotate(gray, detected, inliers, label):
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for x, y in detected:
        cv2.circle(bgr, (int(round(x)), int(round(y))), 2, (40, 180, 255), -1, cv2.LINE_AA)
    for x, y in inliers:
        cv2.circle(bgr, (int(round(x)), int(round(y))), 3, (40, 220, 80), 1, cv2.LINE_AA)
    cv2.putText(bgr, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return bgr


def _pair_view(ref_bgr, cur_bgr, prep):
    """Detected corners on the detection image; inliers from LK + RANSAC on the flow images."""
    import wall_flow_v3

    wall_flow_v3._prep = prep
    flow_ref, flow_cur, detect = prep.views(_gray(ref_bgr), _gray(cur_bgr))
    src = flow_ref if detect is None else detect
    corners = cv2.goodFeaturesToTrack(src, 300, 0.01, 10, blockSize=5)
    detected = [] if corners is None else corners.reshape(-1, 2)
    pair = wall_flow_v3.track(flow_ref, flow_cur, False, detect=detect)
    inliers = np.zeros((0, 2))
    if pair is not None:
        p, q = pair
        H, hm = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
        if H is not None and hm is not None and int(hm.sum()) >= 6:
            inliers = q[hm.ravel() > 0]
        else:
            M, mask = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=2)
            if M is not None and mask is not None:
                inliers = q[mask.ravel() > 0]
    panel_det = _annotate(src, detected, [], f"{prep.key} detect {len(detected)}")
    panel_flow = _annotate(flow_cur, [], inliers, f"inliers {len(inliers)}")
    return np.hstack([panel_det, panel_flow])


def main():
    selection = _load_jsonl("selection.jsonl")
    holdout = _load_jsonl("holdout.jsonl")
    synth_rows = {r["config"]: r for r in _load_jsonl("synthetic.jsonl")}
    by_cfg = {}
    for r in selection:
        if "error" in r:
            continue
        by_cfg.setdefault(r["config"], []).append(r)
    base_rows = {r["flight"]: r for r in by_cfg["none"]}
    tags = {fid: tag for fid, _, tag in SELECTION}

    def agg(rows):
        return {
            "flights": len(rows),
            "any_pct": _r(_mean([r["any_pct"] for r in rows]), 2),
            "abs_pct": _r(_mean([r["abs_pct"] for r in rows]), 2),
            "rel_pct": _r(_mean([r["rel_pct"] for r in rows]), 2),
            "longest_abs_loss_s": _r(_mean([r["longest_abs_loss_s"] for r in rows]), 3),
            "untracked_s": _r(_mean([r["untracked_s"] for r in rows]), 3),
            "abs_loss_250": _r(_mean([r["abs_loss_250"] for r in rows]), 2),
            "abs_loss_1000": _r(_mean([r["abs_loss_1000"] for r in rows]), 2),
            "ref_replacements": _r(_mean([r["ref_replacements"] for r in rows]), 2),
            "failed_acquisitions": _r(_mean([r["failed_acquisitions"] for r in rows]), 2),
            "mean_ref_lifetime_s": _r(_mean([r["mean_ref_lifetime_s"] for r in rows]), 3),
            "mean_detected": _r(_mean([r["mean_detected"] for r in rows]), 2),
            "mean_tracked": _r(_mean([r["mean_tracked"] for r in rows]), 2),
            "mean_inliers": _r(_mean([r["mean_inliers"] for r in rows]), 2),
            "mean_cell_fraction": _r(_mean([r["mean_cell_fraction"] for r in rows]), 3),
            "mean_fb": _r(_mean([r["mean_fb"] for r in rows]), 4),
            "median_reproj": _r(_mean([r["median_reproj"] for r in rows]), 4),
            "jitter_dx": _r(_mean([r["jitter_dx"] for r in rows]), 4),
            "jitter_dy": _r(_mean([r["jitter_dy"] for r in rows]), 4),
            "jitter_dtheta": _r(_mean([r["jitter_dtheta"] for r in rows]), 4),
            "jitter_dscale": _r(_mean([r["jitter_dscale"] for r in rows]), 5),
            "implausible_jumps": _r(_mean([r["implausible_jumps"] for r in rows]), 2),
            "stationary_abs_rms_px": _r(_mean([r["stationary_abs_rms_px"] for r in rows]), 3),
            "process_mean_ms": _r(_mean([r["process_ms"]["mean"] for r in rows]), 2),
            "process_p95_ms": _r(_mean([r["process_ms"]["p95"] for r in rows]), 2),
            "process_max_ms": _r(_mean([max(r["process_ms"]["max"] for r in rows)]), 2),
            "preprocess_mean_ms": _r(_mean([r["preprocess_ms"]["mean"] for r in rows]), 3),
            "over_10ms": int(sum(r["process_ms"]["over_10ms"] for r in rows)),
            "over_20ms": int(sum(r["process_ms"]["over_20ms"] for r in rows)),
            "over_50ms": int(sum(r["process_ms"]["over_50ms"] for r in rows)),
            "over_80ms": int(sum(r["process_ms"]["over_80ms"] for r in rows)),
            "frames": int(sum(r["frames"] for r in rows)),
        }

    base_agg = agg(list(base_rows.values()))
    summaries = []
    recoveries = []
    for key, rows in by_cfg.items():
        a = agg(rows)
        hard = [r for r in rows if tags[r["flight"]] in ("climb_loss", "short_abort")]
        easy = [r for r in rows if tags[r["flight"]] in ("recorded", "longer")]
        rec_any = lost_any = rec_abs = lost_abs = 0
        best_rec = None
        best_lost = None
        flight_rows = []
        for r in rows:
            b = base_rows[r["flight"]]
            ba, ca = np.array(b["any_ok"]), np.array(r["any_ok"])
            bb, cb = np.array(b["abs_ok"]), np.array(r["abs_ok"])
            if len(ba) != len(ca):
                continue
            got = (ba == 0) & (ca == 1)
            gave = (ba == 1) & (ca == 0)
            got_a = (bb == 0) & (cb == 1)
            gave_a = (bb == 1) & (cb == 0)
            rec_any += int(got.sum())
            lost_any += int(gave.sum())
            rec_abs += int(got_a.sum())
            lost_abs += int(gave_a.sum())
            times = r["times"]
            for mask, store_name in ((got, "rec"), (gave, "lost")):
                runs = _runs(mask.tolist())
                if not runs:
                    continue
                s, e, n = max(runs, key=lambda t: t[2])
                item = {
                    "flight": r["flight"],
                    "tag": tags[r["flight"]],
                    "frames": n,
                    "t0": _r(times[s], 3),
                    "t1": _r(times[e - 1], 3),
                    "index": int(s),
                }
                if store_name == "rec" and (best_rec is None or n > best_rec["frames"]):
                    best_rec = item
                if store_name == "lost" and (best_lost is None or n > best_lost["frames"]):
                    best_lost = item
            flight_rows.append(
                {
                    "flight": r["flight"],
                    "tag": tags[r["flight"]],
                    "any_pct": _r(r["any_pct"], 2),
                    "abs_pct": _r(r["abs_pct"], 2),
                    "rel_pct": _r(r["rel_pct"], 2),
                    "longest_abs_loss_s": _r(r["longest_abs_loss_s"], 3),
                    "untracked_s": _r(r["untracked_s"], 3),
                    "abs_loss_250": r["abs_loss_250"],
                    "abs_loss_1000": r["abs_loss_1000"],
                    "ref_replacements": r["ref_replacements"],
                    "failed_acquisitions": r["failed_acquisitions"],
                    "mean_ref_lifetime_s": _r(r["mean_ref_lifetime_s"], 3),
                    "implausible_jumps": r["implausible_jumps"],
                    "stationary_abs_rms_px": _r(r["stationary_abs_rms_px"], 3),
                    "process_mean_ms": _r(r["process_ms"]["mean"], 2),
                    "mean_detected": _r(r["mean_detected"], 1),
                    "mean_inliers": _r(r["mean_inliers"], 1),
                    "mean_fb": _r(r["mean_fb"], 4),
                    "median_reproj": _r(r["median_reproj"], 3),
                    "d_any": _r(r["any_pct"] - b["any_pct"], 2),
                    "d_abs": _r(r["abs_pct"] - b["abs_pct"], 2),
                }
            )
        syn = synth_rows[key]
        summaries.append(
            {
                "config": key,
                "family": _family(key),
                **a,
                "d_any": _r(a["any_pct"] - base_agg["any_pct"], 2),
                "d_abs": _r(a["abs_pct"] - base_agg["abs_pct"], 2),
                "hard_any": _r(_mean([r["any_pct"] for r in hard]), 2),
                "hard_abs": _r(_mean([r["abs_pct"] for r in hard]), 2),
                "easy_any": _r(_mean([r["any_pct"] for r in easy]), 2),
                "easy_abs": _r(_mean([r["abs_pct"] for r in easy]), 2),
                "recovered_any_frames": rec_any,
                "lost_any_frames": lost_any,
                "recovered_abs_frames": rec_abs,
                "lost_abs_frames": lost_abs,
                "best_recovery": best_rec,
                "worst_regression": best_lost,
                "synth_success_pct": _r(syn["success_pct"], 2),
                "synth_trans_px": _r(syn["median_trans_err_px"], 4),
                "synth_rot_deg": _r(syn["median_rot_err_deg"], 3),
                "synth_scale": _r(syn["median_scale_err"], 5),
                "jpeg40_detected": _r(syn["jpeg40_mean_detected"], 2),
                "jpeg40_inliers": _r(syn["jpeg40_mean_inliers"], 2),
                "jpeg40_inlier_ratio": _r(syn["jpeg40_inlier_ratio"], 3),
                "noise_still_px": _r(syn["noise_shift_err_px"], 4),
                "flights_detail": flight_rows,
            }
        )

    # Reliability score matches preprocess_bench._score, averaged per flight there.
    # Here we only have aggregates, so recompute from per-flight rows the same way.
    from preprocess_bench import _score

    score = {}
    for key, rows in by_cfg.items():
        score[key] = float(np.mean([_score(r) for r in rows]))
    for s in summaries:
        s["reliability_score"] = _r(score[s["config"]], 3)
        # Ground truth enters the rank. Time is already inside reliability_score.
        # Translation error is the primary accuracy term; rotation is reported, not
        # weighted heavily, because every config's rotation error is several degrees.
        trans = s["synth_trans_px"] if s["synth_trans_px"] is not None else 1.0
        succ = s["synth_success_pct"] or 0.0
        s["rank_score"] = _r(score[s["config"]] + 0.08 * succ - 25.0 * trans, 3)
    summaries.sort(key=lambda s: -s["rank_score"])

    families = {}
    for s in summaries:
        families.setdefault(s["family"], []).append(s)
    family_rows = []
    for name, items in families.items():
        family_rows.append(
            {
                "family": name,
                "n": len(items),
                "any_pct": _r(_mean([i["any_pct"] for i in items]), 2),
                "abs_pct": _r(_mean([i["abs_pct"] for i in items]), 2),
                "hard_abs": _r(_mean([i["hard_abs"] for i in items]), 2),
                "process_mean_ms": _r(_mean([i["process_mean_ms"] for i in items]), 2),
                "synth_success_pct": _r(_mean([i["synth_success_pct"] for i in items]), 2),
                "synth_trans_px": _r(_mean([i["synth_trans_px"] for i in items]), 4),
                "jpeg40_detected": _r(_mean([i["jpeg40_detected"] for i in items]), 1),
                "jpeg40_inlier_ratio": _r(_mean([i["jpeg40_inlier_ratio"] for i in items]), 3),
                "noise_still_px": _r(_mean([i["noise_still_px"] for i in items]), 4),
                "recovered_abs_frames": int(np.mean([i["recovered_abs_frames"] for i in items])),
                "lost_abs_frames": int(np.mean([i["lost_abs_frames"] for i in items])),
            }
        )
    family_rows.sort(key=lambda r: -r["abs_pct"])

    hold_by = {}
    for r in holdout:
        hold_by.setdefault(r["config"], []).append(_slim(r))

    # Synthetic per-transform detail for baseline, rank top 5, and the
    # strongest full-image unsharp / bilateral (artifact and failure cases).
    focus = ["none"]
    for s in summaries:
        if s["config"] not in focus:
            focus.append(s["config"])
        if len(focus) == 6:
            break
    for extra in (
        "unsharp_a1.5_s1_full",
        "unsharp_a1.5_s0.7_full",
        "bilateral_d7_c50_s7_full",
        "clahe_c1.2_t8_full",
        "gaussian_s0.6_full",
    ):
        if extra not in focus:
            focus.append(extra)
    configs = {c.key: c for c in experiment_configs()}
    src = load_flight(dict((a, b) for a, b, _ in SELECTION)["20261216-140304"])[0][2]
    detail = {}
    for key in focus:
        print("detail", key, flush=True)
        detail[key] = synthetic_detail(src, configs[key])

    # Visualizations. Consecutive frames at a recovery and a regression.
    viz_dir = os.path.join(OUT, "viz")
    os.makedirs(viz_dir, exist_ok=True)
    flights = {}

    def frames_of(fid):
        if fid not in flights:
            rel = dict((a, b) for a, b, _ in SELECTION + HOLDOUT)[fid]
            flights[fid] = load_flight(rel)
        return flights[fid]

    def save_pair(fid, index, prep_key, name):
        frames = frames_of(fid)
        # rows start at frames[1]
        i = index + 1
        if i < 1 or i >= len(frames):
            return None
        ref, cur = frames[i - 1][2], frames[i][2]
        panel_none = _pair_view(ref, cur, configs["none"])
        panel = _pair_view(ref, cur, configs[prep_key])
        img = np.vstack([panel_none, panel])
        path = os.path.join(viz_dir, name)
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return path

    best = summaries[0]
    # A full-mode config that lost the most absolute frames.
    regressor = max(summaries, key=lambda s: s["lost_abs_frames"])
    viz = []
    if best["best_recovery"]:
        ex = best["best_recovery"]
        path = save_pair(ex["flight"], ex["index"], best["config"], "recovery.jpg")
        viz.append({"kind": "recovery", "config": best["config"], "path": path, **ex})
    if regressor["worst_regression"]:
        ex = regressor["worst_regression"]
        path = save_pair(ex["flight"], ex["index"], regressor["config"], "regression.jpg")
        viz.append({"kind": "regression", "config": regressor["config"], "path": path, **ex})

    # JPEG artifact panel: same real frame, quality 40, features on gray vs strong unsharp.
    gray = _gray(src)
    ok, buf = cv2.imencode(".jpg", src, [cv2.IMWRITE_JPEG_QUALITY, 40])
    jpeg = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    jgray = _gray(jpeg)
    sharp = configs["unsharp_a1.5_s1_full"].enhance(jgray)
    clahe = configs["clahe_c1.2_t8_det"].enhance(jgray)

    def corners(im):
        p = cv2.goodFeaturesToTrack(im, 300, 0.01, 10, blockSize=5)
        return np.zeros((0, 2)) if p is None else p.reshape(-1, 2)

    c0, c1, c2 = corners(jgray), corners(sharp), corners(clahe)
    jpeg_panel = np.hstack(
        [
            _annotate(jgray, c0, [], f"jpeg40 gray {len(c0)}"),
            _annotate(sharp, c1, [], f"unsharp a1.5 {len(c1)}"),
            _annotate(clahe, c2, [], f"clahe 1.2/8 {len(c2)}"),
        ]
    )
    # Zoom the center so block edges are visible.
    h, w = jgray.shape
    y0, x0 = h // 2 - 50, w // 2 - 70
    crops = []
    for im, pts, label in (
        (jgray, c0, "jpeg40"),
        (sharp, c1, "unsharp"),
        (clahe, c2, "clahe"),
    ):
        crop = im[y0 : y0 + 100, x0 : x0 + 140]
        local = pts - np.array([x0, y0])
        keep = (local[:, 0] >= 0) & (local[:, 0] < crop.shape[1]) & (local[:, 1] >= 0) & (local[:, 1] < crop.shape[0])
        big = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        crops.append(_annotate(big, local[keep] * 3, [], label))
    zoom = np.hstack(crops)
    cv2.imwrite(os.path.join(viz_dir, "jpeg_features.jpg"), jpeg_panel, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(os.path.join(viz_dir, "jpeg_zoom.jpg"), zoom, [cv2.IMWRITE_JPEG_QUALITY, 90])
    viz.append(
        {
            "kind": "jpeg",
            "gray_features": int(len(c0)),
            "unsharp_features": int(len(c1)),
            "clahe_features": int(len(c2)),
        }
    )

    # Drop per-flight detail from configs that are neither extreme nor baseline,
    # so the canvas payload stays readable. Keep a one-line summary for all.
    keep_detail = {s["config"] for s in summaries[:8]} | {s["config"] for s in summaries[-5:]} | {"none", regressor["config"]}
    public = []
    for s in summaries:
        item = {k: v for k, v in s.items() if k != "flights_detail"}
        if s["config"] in keep_detail:
            item["flights_detail"] = s["flights_detail"]
        public.append(item)

    # Holdout deltas vs none.
    hold_base = {r["flight"]: r for r in hold_by.get("none", [])}
    hold_summary = []
    for key, rows in hold_by.items():
        b_any = _mean([hold_base[r["flight"]]["any_pct"] for r in rows])
        b_abs = _mean([hold_base[r["flight"]]["abs_pct"] for r in rows])
        hold_summary.append(
            {
                "config": key,
                "any_pct": _r(_mean([r["any_pct"] for r in rows]), 2),
                "abs_pct": _r(_mean([r["abs_pct"] for r in rows]), 2),
                "d_any": _r(_mean([r["any_pct"] for r in rows]) - b_any, 2),
                "d_abs": _r(_mean([r["abs_pct"] for r in rows]) - b_abs, 2),
                "process_mean_ms": _r(_mean([r["process_mean_ms"] for r in rows]), 2),
                "flights": rows,
            }
        )

    out = {
        "selection_flights": [{"id": a, "tag": c} for a, _, c in SELECTION],
        "holdout_flights": [{"id": a, "tag": c} for a, _, c in HOLDOUT],
        "n_configs": len(summaries),
        "baseline": base_agg,
        "ranking": public,
        "families": family_rows,
        "holdout": hold_summary,
        "synthetic_detail": detail,
        "viz": viz,
        "regressor": regressor["config"],
        "notes": {
            "score": "Per-flight mean of 0.55*any + 0.35*abs - 4*longest_abs_loss_s - jump penalty - time penalty above 10ms. Rank adds 0.08*synthetic success - 25*median translation error.",
            "budget": "Match deadline disabled so a slower preprocess is not scored as a tracking failure. Time is reported on its own.",
            "not_measured": [
                "Absolute-vs-relative consistency: the tracker emits one pose mode per frame.",
                "Cumulative drift on return to a marked reference: recordings have no marked return.",
            ],
        },
    }
    dest = os.path.join(OUT, "analysis.json")
    with open(dest, "w") as f:
        json.dump(out, f)
    print("wrote", dest, "configs", len(public), "viz", viz_dir, flush=True)


if __name__ == "__main__":
    main()
