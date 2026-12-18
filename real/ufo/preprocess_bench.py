"""Offline preprocess comparison. Does not fly and does not change the controller.

Selection recordings are scored for every config. Held-out recordings are scored
only for the baseline and the five configs that won on the selection set.

The match-budget deadline is not applied (offline_ignore_match_budget). A slower
preprocess would otherwise skip matches because of wall-clock, which confuses
image quality with scheduler noise. Processing time is reported separately.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from image_preprocess import Preprocess, experiment_configs
from wall_hover_vision import PoseMode, ReferenceTracker, _gray, match_pair

HERE = os.path.dirname(os.path.abspath(__file__))
MATCHER = os.path.join(HERE, "wall_flow_v3.py")
OUT = os.path.join(HERE, "preprocess_results")
FRAME_RE = __import__("re").compile(r"^(\d+)_t([0-9.]+)\.jpg$")

# Diverse recorded flights. Holdout is not used while ranking.
SELECTION = [
    ("20261216-140304", "flights/20261216-140304-wallhover/frames", "climb_loss"),
    ("20261216-141652", "flights/20261216-141652-wallhover/frames", "climb_loss"),
    ("20261216-143106", "flights/20261216-143106-wallhover/frames", "short_abort"),
    ("20261216-140150", "flights/20261216-140150-wallhover/frames", "recorded"),
    ("20261216-150836", "flights/20261216-150836-wallhover/frames", "recorded"),
    ("20261216-124457", "flights/20261216-124457-wallhover/frames", "recorded"),
    ("20261214-084600", "results/20261214/20261214-084600-wallhover-frames", "longer"),
    ("20261213-163638", "results/20261213/20261213-163638-wallhover-frames", "longer"),
]
HOLDOUT = [
    ("20261214-085232", "results/20261214/20261214-085232-wallhover-frames", "holdout"),
    ("20261214-102811", "results/20261214/20261214-102811-wallhover-frames", "holdout"),
    ("20261216-150903", "flights/20261216-150903-wallhover/frames", "holdout"),
]


def load_flight(rel: str):
    folder = os.path.join(HERE, rel)
    rows = []
    for name in os.listdir(folder):
        m = FRAME_RE.match(name)
        if not m:
            continue
        rows.append((float(m.group(2)), int(m.group(1)), os.path.join(folder, name)))
    rows.sort(key=lambda r: (r[0], r[1]))
    frames = []
    for t, fid, path in rows:
        im = cv2.imread(path)
        if im is None:
            continue
        frames.append((t, fid, im))
    return frames


def _arming_times(flight_id: str):
    candidates = [
        os.path.join(HERE, "flights", flight_id, "log.csv"),
        os.path.join(HERE, "flights", flight_id + "-wallhover", "log.csv"),
    ]
    path = next((p for p in candidates if os.path.isfile(p)), None)
    if path is None:
        return []
    spans = []
    start = None
    prev_t = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            try:
                t = float(row.get("t") or 0)
            except ValueError:
                continue
            arming = (row.get("phase") or "") == "arming"
            if arming and start is None:
                start = t
            elif not arming and start is not None:
                spans.append((start, prev_t if prev_t is not None else t))
                start = None
            prev_t = t
    if start is not None and prev_t is not None:
        spans.append((start, prev_t))
    return spans


def _in_spans(t, spans) -> bool:
    return any(a - 1e-6 <= t <= b + 1e-6 for a, b in spans)


def _loss_durations(times: List[float], ok: List[bool]) -> List[float]:
    durs = []
    start = None
    for i, good in enumerate(ok):
        if not good and start is None:
            start = i
        elif good and start is not None:
            durs.append(_run_len(times, start, i - 1))
            start = None
    if start is not None:
        durs.append(_run_len(times, start, len(ok) - 1))
    return durs


def _run_len(times, a, b) -> float:
    if b > a:
        return float(times[b] - times[a])
    if a + 1 < len(times):
        return float(times[a + 1] - times[a])
    if a > 0:
        return float(times[a] - times[a - 1])
    return 0.05


def _pct(xs, p):
    if not xs:
        return None
    ys = sorted(xs)
    i = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
    return ys[i]


def _time_stats(xs: List[float]) -> Dict:
    if not xs:
        return {}
    return {
        "mean": float(np.mean(xs)),
        "median": float(np.median(xs)),
        "p95": _pct(xs, 95),
        "p99": _pct(xs, 99),
        "max": float(max(xs)),
        "over_10ms": int(sum(v > 10 for v in xs)),
        "over_20ms": int(sum(v > 20 for v in xs)),
        "over_50ms": int(sum(v > 50 for v in xs)),
        "over_80ms": int(sum(v > 80 for v in xs)),
    }


def replay(frames, prep: Preprocess, flight_id: str) -> Dict:
    tracker = ReferenceTracker(
        MATCHER, offline_ignore_match_budget=True, preprocess=prep
    )
    prep.reset_timing()
    hits = []
    real = match_pair

    def wrapped(matcher, ref, cur, allow_wide=True, mask=None):
        hit = real(matcher, ref, cur, allow_wide=allow_wide, mask=mask)
        hits.append(hit)
        return hit

    import wall_hover_vision as whv

    whv.match_pair = wrapped
    try:
        t0, _, _ = frames[0]
        # Timestamps in the filename are seconds from the recording start.
        ok, n0, _ = tracker.lock_origin(frames[0][2], frames[0][0])
        rows = []
        proc = []
        pre_ms = []
        if not ok:
            return {"flight": flight_id, "config": prep.key, "error": "origin_lock_failed", "origin_features": n0}
        for t, fid, im in frames[1:]:
            hits.clear()
            prep.times_ms.clear()
            wall0 = time.perf_counter()
            snap = tracker.process_frame(im, t)
            dt = (time.perf_counter() - wall0) * 1000.0
            proc.append(dt)
            pre_ms.append(float(sum(prep.times_ms)))
            m = snap.measurement
            hit = next((h for h in reversed(hits) if h), None)
            mode = getattr(m.pose_mode, "value", str(m.pose_mode))
            rows.append(
                dict(
                    t=t,
                    valid=bool(m.valid),
                    mode=mode,
                    absolute=bool(m.valid and m.absolute_to_origin and mode == PoseMode.ABSOLUTE.value),
                    relative=bool(m.valid and mode in (PoseMode.RELATIVE.value, PoseMode.LOCAL.value)),
                    x=float(m.x),
                    y=float(m.y),
                    s=float(m.s),
                    theta=float(m.theta_deg),
                    ref=int(m.reference_id),
                    local_ref=int(m.local_reference_id),
                    inliers=int(m.inlier_count or 0),
                    reproj=None if m.reprojection_error != m.reprojection_error else float(m.reprojection_error),
                    n=int(m.n or 0),
                    n_detected=int((hit or {}).get("n_detected") or 0) if m.valid else 0,
                    n_tracked=int((hit or {}).get("n_tracked") or 0) if m.valid else 0,
                    fb=None if not m.valid else (hit or {}).get("fb_median"),
                    cells=float((hit or {}).get("inlier_cell_fraction") or 0) if m.valid else 0.0,
                    reject=str(getattr(m, "candidate_rejection_reason", "") or ""),
                )
            )
    finally:
        whv.match_pair = real

    n = len(rows)
    abs_ok = [r["absolute"] for r in rows]
    rel_ok = [r["relative"] for r in rows]
    any_ok = [r["valid"] for r in rows]
    times = [r["t"] for r in rows]
    abs_loss = _loss_durations(times, abs_ok)
    any_loss = _loss_durations(times, any_ok)

    def _count_over(durs, sec):
        return int(sum(d >= sec for d in durs))

    replacements = 0
    lifetimes = []
    prev_ref = None
    seg_t = None
    for r in rows:
        rid = r["ref"]
        if rid < 0:
            continue
        if prev_ref is None:
            prev_ref = rid
            seg_t = r["t"]
            continue
        if rid != prev_ref:
            replacements += 1
            lifetimes.append(float(r["t"] - seg_t))
            prev_ref = rid
            seg_t = r["t"]
    if prev_ref is not None and seg_t is not None and rows:
        lifetimes.append(float(rows[-1]["t"] - seg_t))
    failed_acq = int(sum(1 for r in rows if r["reject"]))
    valid_rows = [r for r in rows if r["valid"]]
    abs_rows = [r for r in rows if r["absolute"]]

    def _med_abs_delta(key):
        vals = [r[key] for r in abs_rows]
        if len(vals) < 2:
            return None
        d = [abs(vals[i] - vals[i - 1]) for i in range(1, len(vals))]
        return float(np.median(d))

    jumps = 0
    for i in range(1, len(abs_rows)):
        a, b = abs_rows[i - 1], abs_rows[i]
        if b["t"] - a["t"] > 0.25:
            continue
        if (
            abs(b["x"] - a["x"]) > 25
            or abs(b["y"] - a["y"]) > 25
            or abs(b["s"] - a["s"]) > 0.08
            or abs(b["theta"] - a["theta"]) > 8
        ):
            jumps += 1

    spans = _arming_times(flight_id)
    stationary = [r for r in abs_rows if _in_spans(r["t"], spans)]
    stationary_rms = None
    if len(stationary) >= 8:
        stationary_rms = float(np.sqrt(np.mean([r["x"] ** 2 + r["y"] ** 2 for r in stationary])))

    def _mean(key, src):
        vals = [r[key] for r in src if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    inl = [r["inliers"] for r in valid_rows]
    det = [r["n_detected"] for r in valid_rows if r["n_detected"]]
    return {
        "flight": flight_id,
        "config": prep.key,
        "frames": n,
        "origin_features": int(n0),
        "abs_pct": 100.0 * sum(abs_ok) / n if n else 0.0,
        "rel_pct": 100.0 * sum(rel_ok) / n if n else 0.0,
        "any_pct": 100.0 * sum(any_ok) / n if n else 0.0,
        "abs_loss_100": _count_over(abs_loss, 0.10),
        "abs_loss_250": _count_over(abs_loss, 0.25),
        "abs_loss_500": _count_over(abs_loss, 0.50),
        "abs_loss_1000": _count_over(abs_loss, 1.00),
        "longest_abs_loss_s": float(max(abs_loss) if abs_loss else 0.0),
        "any_loss_250": _count_over(any_loss, 0.25),
        "untracked_s": float(sum(any_loss)),
        "ref_replacements": replacements,
        "failed_acquisitions": failed_acq,
        "mean_ref_lifetime_s": float(np.mean(lifetimes)) if lifetimes else None,
        "mean_detected": _mean("n_detected", valid_rows),
        "mean_tracked": _mean("n_tracked", valid_rows),
        "mean_inliers": float(np.mean(inl)) if inl else None,
        "inlier_pct_of_tracked": (
            None
            if not valid_rows or not any(r["n_tracked"] for r in valid_rows)
            else float(
                100.0
                * np.mean(
                    [
                        r["inliers"] / r["n_tracked"]
                        for r in valid_rows
                        if r["n_tracked"]
                    ]
                )
            )
        ),
        "mean_cell_fraction": _mean("cells", valid_rows),
        "mean_fb": _mean("fb", valid_rows),
        "median_reproj": float(np.median([r["reproj"] for r in valid_rows if r["reproj"] is not None]))
        if any(r["reproj"] is not None for r in valid_rows)
        else None,
        "jitter_dx": _med_abs_delta("x"),
        "jitter_dy": _med_abs_delta("y"),
        "jitter_dtheta": _med_abs_delta("theta"),
        "jitter_dscale": _med_abs_delta("s"),
        "implausible_jumps": jumps,
        "stationary_abs_rms_px": stationary_rms,
        "stationary_samples": len(stationary),
        "preprocess_ms": _time_stats(pre_ms),
        "process_ms": _time_stats(proc),
        # Per-frame validity, kept so we can point at recoveries vs the baseline.
        "abs_ok": [int(v) for v in abs_ok],
        "any_ok": [int(v) for v in any_ok],
        "times": [round(t, 4) for t in times],
    }


def _warp(image, tx, ty, deg, scale):
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _degrade(image, kind, rng):
    if kind == "clean":
        return image
    if kind == "jpeg40":
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 40])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else image
    if kind == "jpeg75":
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else image
    if kind == "noise":
        noise = rng.normal(0, 8, image.shape)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if kind == "blur":
        return cv2.GaussianBlur(image, (7, 7), 1.4)
    if kind == "bright":
        return np.clip(image.astype(np.float32) * 1.25 + 15, 0, 255).astype(np.uint8)
    if kind == "contrast":
        mean = image.mean()
        return np.clip((image.astype(np.float32) - mean) * 0.6 + mean, 0, 255).astype(np.uint8)
    raise ValueError(kind)


def synthetic(image_bgr, prep: Preprocess) -> Dict:
    """Known warps of one real drone frame. Border features are masked out."""
    import wall_flow_v3

    matcher = wall_flow_v3
    matcher._prep = prep
    gray0 = _gray(image_bgr)
    h, w = gray0.shape
    rng = np.random.RandomState(20261216)
    transforms = []
    for tx in (0.5, 1, 2, 5, 10, 20):
        transforms.append(("shift_x", tx, 0.0, 0.0, 1.0))
    for deg in (1, 3, 5, 10):
        transforms.append(("rot", 0.0, 0.0, float(deg), 1.0))
    for pct in (1, 2, 5, 10):
        transforms.append(("scale", 0.0, 0.0, 0.0, 1.0 + pct / 100.0))
    transforms.append(("combined", 5.0, -3.0, 3.0, 1.02))
    transforms.append(("still", 0.0, 0.0, 0.0, 1.0))
    kinds = ("clean", "jpeg75", "jpeg40", "noise", "blur", "bright", "contrast")
    errors = []
    feature_rows = []
    for name, tx, ty, deg, scale in transforms:
        warped = _warp(image_bgr, tx, ty, deg, scale)
        margin = int(max(8, abs(tx) + 2, abs(ty) + 2, min(h, w) * (abs(deg) / 90.0) * 0.5))
        margin = min(margin, min(h, w) // 5)
        mask = np.zeros((h, w), np.uint8)
        mask[margin : h - margin, margin : w - margin] = 255
        for kind in kinds:
            prep.reset_timing()
            cur = _degrade(warped, kind, rng) if kind != "clean" else warped
            # Independent noise on an unmoved frame: the "no movement" case.
            t0 = time.perf_counter()
            hit = match_pair(matcher, gray0, _gray(cur), allow_wide=False, mask=mask)
            dt = (time.perf_counter() - t0) * 1000.0
            if hit is None:
                errors.append(
                    dict(transform=name, kind=kind, ok=0, trans_err=None, rot_err=None, scale_err=None, ms=dt)
                )
                continue
            trans_err = float(np.hypot(hit["x"] - tx, hit["y"] - ty))
            rot_err = abs(float(np.degrees(hit["pose"].theta)) - deg)
            scale_err = abs(float(hit["s"]) - scale)
            errors.append(
                dict(
                    transform=name,
                    kind=kind,
                    ok=1,
                    trans_err=trans_err,
                    rot_err=rot_err,
                    scale_err=scale_err,
                    inliers=int(hit["n"]),
                    detected=int(hit.get("n_detected") or 0),
                    ms=dt,
                )
            )
            feature_rows.append(hit.get("n_detected") or 0)
    # Identity plus fresh noise: do sharpened features stick to compression speckle?
    ident_errs = [e["trans_err"] for e in errors if e["transform"] == "still" and e["kind"] in ("noise", "jpeg40", "jpeg75") and e["trans_err"] is not None]
    jpeg_detect = [e.get("detected") or 0 for e in errors if e["kind"] == "jpeg40" and e["ok"]]
    jpeg_inliers = [e.get("inliers") or 0 for e in errors if e["kind"] == "jpeg40" and e["ok"]]
    ok_n = sum(e["ok"] for e in errors)
    trans = [e["trans_err"] for e in errors if e["trans_err"] is not None]
    rot = [e["rot_err"] for e in errors if e["rot_err"] is not None and e["transform"] in ("rot", "combined")]
    scale = [e["scale_err"] for e in errors if e["scale_err"] is not None and e["transform"] in ("scale", "combined")]
    return {
        "config": prep.key,
        "trials": len(errors),
        "success_pct": 100.0 * ok_n / len(errors) if errors else 0.0,
        "median_trans_err_px": float(np.median(trans)) if trans else None,
        "median_rot_err_deg": float(np.median(rot)) if rot else None,
        "median_scale_err": float(np.median(scale)) if scale else None,
        "jpeg40_mean_detected": float(np.mean(jpeg_detect)) if jpeg_detect else None,
        "jpeg40_mean_inliers": float(np.mean(jpeg_inliers)) if jpeg_inliers else None,
        "jpeg40_inlier_ratio": (
            float(np.mean(jpeg_inliers) / np.mean(jpeg_detect))
            if jpeg_detect and np.mean(jpeg_detect) > 0
            else None
        ),
        "noise_shift_err_px": float(np.median(ident_errs)) if ident_errs else None,
    }


def _score(row: Dict) -> float:
    """Reliability first, then motion stability. Feature count is not in the score."""
    time_pen = 0.0
    mean_ms = (row.get("process_ms") or {}).get("mean") or 0.0
    if mean_ms > 10:
        time_pen = min(15.0, (mean_ms - 10.0) * 1.5)
    jump_pen = min(10.0, 0.4 * float(row.get("implausible_jumps") or 0))
    return (
        0.55 * float(row.get("any_pct") or 0)
        + 0.35 * float(row.get("abs_pct") or 0)
        - 4.0 * float(row.get("longest_abs_loss_s") or 0)
        - jump_pen
        - time_pen
    )


def main():
    os.makedirs(OUT, exist_ok=True)
    configs = experiment_configs()
    print(f"configs {len(configs)}", flush=True)
    loaded = {}
    for fid, rel, tag in SELECTION + HOLDOUT:
        loaded[fid] = (load_flight(rel), tag)
        print(f"loaded {fid} frames={len(loaded[fid][0])} tag={tag}", flush=True)
    # One real frame for the synthetic warp, taken from a climb-loss flight.
    synth_src = loaded["20261216-140304"][0][0][2]

    path = os.path.join(OUT, "selection.jsonl")
    done = set()
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done.add((rec["config"], rec["flight"]))
    with open(path, "a") as f:
        for prep in configs:
            for fid, _, _ in SELECTION:
                if (prep.key, fid) in done:
                    continue
                frames = loaded[fid][0]
                t0 = time.perf_counter()
                row = replay(frames, prep, fid)
                row["split"] = "selection"
                row["tag"] = dict((a, c) for a, b, c in SELECTION)[fid]
                row["wall_s"] = time.perf_counter() - t0
                # The per-frame masks are large; keep them, they are 0/1.
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(
                    f"{prep.key} {fid} any={row.get('any_pct')} abs={row.get('abs_pct')} "
                    f"proc={(row.get('process_ms') or {}).get('mean')} wall={row['wall_s']:.1f}s",
                    flush=True,
                )

    rows = [json.loads(l) for l in open(path) if l.strip() and json.loads(l).get("split", "selection") == "selection"]
    # Re-read properly
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    by_cfg: Dict[str, List[Dict]] = {}
    for r in rows:
        if "error" in r:
            continue
        by_cfg.setdefault(r["config"], []).append(r)
    ranking = []
    for key, items in by_cfg.items():
        ranking.append(
            {
                "config": key,
                "score": float(np.mean([_score(i) for i in items])),
                "any_pct": float(np.mean([i["any_pct"] for i in items])),
                "abs_pct": float(np.mean([i["abs_pct"] for i in items])),
                "rel_pct": float(np.mean([i["rel_pct"] for i in items])),
                "longest_abs_loss_s": float(np.mean([i["longest_abs_loss_s"] for i in items])),
                "process_mean_ms": float(np.mean([i["process_ms"]["mean"] for i in items if i.get("process_ms")])),
                "preprocess_mean_ms": float(
                    np.mean([i["preprocess_ms"]["mean"] for i in items if i.get("preprocess_ms")])
                ),
            }
        )
    ranking.sort(key=lambda r: -r["score"])
    top = [r["config"] for r in ranking[:5]]
    print("top", top, flush=True)

    synth_path = os.path.join(OUT, "synthetic.jsonl")
    synth_done = set()
    if os.path.isfile(synth_path):
        with open(synth_path) as f:
            for line in f:
                if line.strip():
                    synth_done.add(json.loads(line)["config"])
    wanted = {c.key for c in configs}
    with open(synth_path, "a") as f:
        for prep in configs:
            if prep.key in synth_done:
                continue
            if prep.key not in wanted:
                continue
            row = synthetic(synth_src, prep)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(
                f"synth {prep.key} ok={row['success_pct']:.0f} trans={row['median_trans_err_px']}",
                flush=True,
            )

    hold_path = os.path.join(OUT, "holdout.jsonl")
    hold_done = set()
    if os.path.isfile(hold_path):
        with open(hold_path) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    hold_done.add((rec["config"], rec["flight"]))
    hold_cfgs = []
    for prep in configs:
        if prep.key == "none" or prep.key in top:
            hold_cfgs.append(prep)
    with open(hold_path, "a") as f:
        for prep in hold_cfgs:
            for fid, _, _ in HOLDOUT:
                if (prep.key, fid) in hold_done:
                    continue
                row = replay(loaded[fid][0], prep, fid)
                row["split"] = "holdout"
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"holdout {prep.key} {fid} any={row.get('any_pct')} abs={row.get('abs_pct')}", flush=True)

    summary = {"ranking": ranking, "top": top, "worst": [r["config"] for r in ranking[-5:]]}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote summary", flush=True)


if __name__ == "__main__":
    main()
