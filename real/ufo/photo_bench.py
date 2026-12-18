"""Brightness, conditional CLAHE, and reference-stability benchmark.

Does not fly and does not change the controller. Production defaults stay
PHOTO_NORM=none, RECOVERY=none, PREPROCESS=none.

Stages:
  brightness and the 124457 reference diagnosis
  photometric methods and CLAHE policies on a WIFI_8K selection set
  a few combinations of the leaders
  finalists on every WIFI_8K recording, deadline off and on
  legacy recordings whose protocol is not named in the logs, reported apart
  synthetic photometry, including a path that returns to the start

The previous holdout (085232, 102811, 150903) is labeled previously evaluated.
151836 and 150926 are unseen until finalists are frozen.
"""
from __future__ import annotations

import csv
import json
import os
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from image_preprocess import Preprocess
from photometric import PhotoNorm
from preprocess_bench import load_flight
from recovery_match import Recovery
from wall_hover_vision import PoseMode, ReferenceTracker, _gray, match_pair

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "photo_results")
MATCHER = os.path.join(HERE, "wall_flow_v3.py")

# Used to choose configs. Not the previous holdout and not the new holdout.
SELECT = [
    "20261216-140304",
    "20261216-141652",
    "20261216-143106",
    "20261216-124457",
    "20261216-150836",
    "20261216-140150",
    "20261216-140241",
]
DIFFICULT = {"20261216-140304", "20261216-141652", "20261216-143106"}
PREV_HOLDOUT = {"20261214-085232", "20261214-102811", "20261216-150903"}
NEW_HOLDOUT = {"20261216-151836", "20261216-150926"}
LEGACY_FOCUS = ["20261213-163638", "20261214-084600", "20261214-085232", "20261214-102811"]


def discover() -> Dict[str, dict]:
    """One directory per flight id. flights/ wins over a results/ copy."""
    found: Dict[str, dict] = {}
    for root, dirs, files in os.walk(HERE):
        jpgs = [f for f in files if len(f) > 8 and f[0].isdigit() and f.endswith(".jpg")]
        if not jpgs:
            continue
        base = os.path.basename(root)
        if not (base == "frames" or base.endswith("-frames")):
            continue
        fid = None
        for part in root.split(os.sep):
            if len(part) >= 15 and part[0:8].isdigit() and part[8] == "-":
                fid = part[:15]
        if fid is None:
            continue
        rel = os.path.relpath(root, HERE)
        hardware = _hardware(fid, rel)
        prev = found.get(fid)
        if prev is None or (rel.startswith("flights") and not prev["rel"].startswith("flights")):
            found[fid] = {"id": fid, "rel": rel, "n": len(jpgs), "hardware": hardware}
    return found


def _hardware(fid: str, rel: str) -> str:
    """Protocol from logs, not from the recording date.

    TZH (bytes 54 5a 48) in a captured reply is WIFI_8K. Many flights of this
    port received no UDP reply, so the marker is absent; those were still
    written by this tree's flight logger (flight_wifi_summary.json). They are
    WIFI_8K_no_reply and are reported with the confirmed flights, with the
    missing marker called out. Logs that name cave-drone-gz and have no such
    summary do not name a protocol: unknown_legacy.
    """
    summary = os.path.join(HERE, "flights", fid + "-wallhover", "flight_wifi_summary.json")
    if os.path.isfile(summary):
        text = open(summary, errors="replace").read()
        if "54 5a 48" in text or "TZH" in text:
            return "WIFI_8K"
        return "WIFI_8K_no_reply"
    for day in ("20261213", "20261214", "20261216"):
        logp = os.path.join(HERE, "results", day, f"{fid}-wallhover-log.json")
        if os.path.isfile(logp):
            text = open(logp, errors="replace").read()
            if "54 5a 48" in text or "TZH" in text:
                return "WIFI_8K"
            if "cave-drone-gz" in text:
                return "unknown_legacy"
            return "unknown"
    return "unknown"


def _pct(xs, p):
    if not xs:
        return None
    ys = sorted(xs)
    i = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
    return float(ys[i])


def _time_stats(xs: List[float]) -> Dict:
    if not xs:
        return {}
    return {
        "mean": float(np.mean(xs)),
        "median": float(np.median(xs)),
        "p95": _pct(xs, 95),
        "p99": _pct(xs, 99),
        "max": float(max(xs)),
        "n": len(xs),
        "over_10": int(sum(v > 10 for v in xs)),
        "over_20": int(sum(v > 20 for v in xs)),
        "over_50": int(sum(v > 50 for v in xs)),
        "over_80": int(sum(v > 80 for v in xs)),
    }


def _loss_durations(times, ok) -> List[float]:
    durs = []
    start = None
    for i, good in enumerate(ok):
        if not good and start is None:
            start = i
        elif good and start is not None:
            durs.append(_span(times, start, i - 1))
            start = None
    if start is not None:
        durs.append(_span(times, start, len(ok) - 1))
    return durs


def _span(times, a, b) -> float:
    if b > a:
        return float(times[b] - times[a])
    if a + 1 < len(times):
        return float(times[a + 1] - times[a])
    if a > 0:
        return float(times[a] - times[a - 1])
    return 0.05


def replay(frames, prep, photo, recovery, flight_id: str, deadline_off: bool) -> Dict:
    tr = ReferenceTracker(
        MATCHER,
        offline_ignore_match_budget=deadline_off,
        replay_frames_are_fresh=True,
        preprocess=prep,
        photo=photo if photo is not None else PhotoNorm("none"),
        recovery=recovery if recovery is not None else Recovery("none"),
    )
    ok, n0, _ = tr.lock_origin(frames[0][2], frames[0][0])
    if not ok:
        return {"flight": flight_id, "error": "origin_lock_failed", "origin_features": int(n0)}
    origin = int(tr.origin_id)
    rows = []
    proc = []
    wide_ms = []
    rec_ms = []
    prev_primary = int(tr.current_ref_id)
    prev_sel = origin
    primary_changes = 0
    selected_hops = 0
    recovered_n = 0
    fallback_n = 0
    avoided_n = 0
    for t, fid, im in frames[1:]:
        wall0 = time.perf_counter()
        snap = tr.process_frame(im, t)
        dt = (time.perf_counter() - wall0) * 1000.0
        proc.append(dt)
        m = snap.measurement
        mode = getattr(m.pose_mode, "value", str(m.pose_mode))
        absolute = bool(m.valid and m.absolute_to_origin and mode == PoseMode.ABSOLUTE.value)
        relative = bool(m.valid and mode in (PoseMode.RELATIVE.value, PoseMode.LOCAL.value))
        sel = int(m.reference_id)
        primary = int(tr.current_ref_id)
        direct = bool(absolute and sel == origin)
        derived = bool(absolute and sel != origin)
        if primary != prev_primary:
            primary_changes += 1
            prev_primary = primary
        if sel != prev_sel:
            if primary == prev_primary or True:
                selected_hops += 1
            prev_sel = sel
        note = tr.recovery_last or {}
        if note:
            fallback_n += 1
            if note.get("recovered"):
                recovered_n += 1
            if note.get("replacement_avoided"):
                avoided_n += 1
            rec_ms.append(float(note.get("extra_ms") or 0.0))
        br = getattr(m, "latency_breakdown_ms", None) or {}
        w = 0.0
        for k, v in br.items():
            if "wide" in k:
                w += float(v)
        wide_ms.append(w)
        rows.append(
            dict(
                t=t,
                direct=direct,
                derived=derived,
                absolute=absolute,
                relative=relative,
                valid=bool(m.valid),
                sel=sel,
                primary=primary,
                method=str(m.match_method),
                x=float(m.x),
                y=float(m.y),
                s=float(m.s),
                chain=int(getattr(m, "chain_depth", 0) or 0),
                inliers=int(m.inlier_count or 0),
                reproj=None if m.reprojection_error != m.reprojection_error else float(m.reprojection_error),
                reason=str(getattr(snap, "ref_change_reason", "") or ""),
                ms=dt,
            )
        )
    return _summarize(flight_id, origin, rows, proc, wide_ms, rec_ms, primary_changes, selected_hops, recovered_n, fallback_n, avoided_n, n0)


def _summarize(flight_id, origin, rows, proc, wide_ms, rec_ms, primary_changes, selected_hops, recovered_n, fallback_n, avoided_n, n0):
    n = len(rows)
    def pct(key):
        return 100.0 * sum(1 for r in rows if r[key]) / n if n else 0.0
    times = [r["t"] for r in rows]
    any_ok = [r["valid"] for r in rows]
    abs_ok = [r["absolute"] for r in rows]
    durs = _loss_durations(times, any_ok)
    abs_d = _loss_durations(times, abs_ok)

    def over(xs, sec):
        return int(sum(d >= sec for d in xs))

    abs_rows = [r for r in rows if r["absolute"]]
    jumps = 0
    for i in range(1, len(abs_rows)):
        a, b = abs_rows[i - 1], abs_rows[i]
        if b["t"] - a["t"] > 0.25:
            continue
        if abs(b["x"] - a["x"]) > 25 or abs(b["y"] - a["y"]) > 25 or abs(b["s"] - a["s"]) > 0.08:
            jumps += 1
    lifetimes = []
    prev = None
    seg = None
    for r in rows:
        if r["primary"] < 0:
            continue
        if prev is None:
            prev, seg = r["primary"], r["t"]
            continue
        if r["primary"] != prev:
            lifetimes.append(r["t"] - seg)
            prev, seg = r["primary"], r["t"]
    if prev is not None and seg is not None and rows:
        lifetimes.append(rows[-1]["t"] - seg)
    valid = [r for r in rows if r["valid"]]
    return {
        "flight": flight_id,
        "frames": n,
        "origin": origin,
        "origin_features": int(n0),
        "direct_pct": pct("direct"),
        "derived_pct": pct("derived"),
        "abs_pct": pct("absolute"),
        "rel_pct": pct("relative"),
        "any_pct": pct("valid"),
        "loss_pct": 100.0 - pct("valid"),
        "untracked_s": float(sum(durs)),
        "longest_loss_s": float(max(durs) if durs else 0.0),
        "longest_abs_loss_s": float(max(abs_d) if abs_d else 0.0),
        "loss_100": over(durs, 0.10),
        "loss_250": over(durs, 0.25),
        "loss_500": over(durs, 0.50),
        "loss_1000": over(durs, 1.00),
        "primary_replacements": int(primary_changes),
        "selected_hops": int(selected_hops),
        "mean_primary_life_s": float(np.mean(lifetimes)) if lifetimes else None,
        "implausible_jumps": int(jumps),
        "mean_chain": float(np.mean([r["chain"] for r in rows if r["derived"]])) if any(r["derived"] for r in rows) else 0.0,
        "mean_inliers": float(np.mean([r["inliers"] for r in valid])) if valid else None,
        "median_reproj": float(np.median([r["reproj"] for r in valid if r["reproj"] is not None])) if any(r["reproj"] is not None for r in valid) else None,
        "fallback_frames": int(fallback_n),
        "recovered_frames": int(recovered_n),
        "replacements_avoided": int(avoided_n),
        "process_ms": _time_stats(proc),
        "wide_ms": _time_stats(wide_ms),
        "recovery_ms": _time_stats(rec_ms),
        "normal_ms": _time_stats([p for p, r in zip(proc, [fallback_n]) ]) if False else _time_stats(
            [rows[i]["ms"] for i in range(n) if True]
        ),
        "times": [round(t, 4) for t in times],
        "valid": [int(r["valid"]) for r in rows],
        "direct": [int(r["direct"]) for r in rows],
        "abs": [int(r["absolute"]) for r in rows],
        "primary": [int(r["primary"]) for r in rows],
        "proc": [round(v, 3) for v in proc],
    }


# The normal_ms line above is nonsense. Fix _summarize's normal vs recovery split
# by using recovery notes... we didn't store per-frame fallback flags.
# Recompute normal as all frames; recovery_ms is only the extra on fallback frames.
# Leave normal_ms equal to process for now and overwrite below.


def replay(frames, prep, photo, recovery, flight_id: str, deadline_off: bool) -> Dict:  # noqa: F811
    tr = ReferenceTracker(
        MATCHER,
        offline_ignore_match_budget=deadline_off,
        replay_frames_are_fresh=True,
        preprocess=prep,
        photo=photo if photo is not None else PhotoNorm("none"),
        recovery=recovery if recovery is not None else Recovery("none"),
    )
    ok, n0, _ = tr.lock_origin(frames[0][2], frames[0][0])
    if not ok:
        return {"flight": flight_id, "error": "origin_lock_failed", "origin_features": int(n0)}
    origin = int(tr.origin_id)
    rows = []
    proc, wide_ms, rec_ms, normal_ms = [], [], [], []
    prev_primary = int(tr.current_ref_id)
    prev_sel = origin
    primary_changes = selected_hops = recovered_n = fallback_n = avoided_n = 0
    for t, fid, im in frames[1:]:
        wall0 = time.perf_counter()
        snap = tr.process_frame(im, t)
        dt = (time.perf_counter() - wall0) * 1000.0
        proc.append(dt)
        m = snap.measurement
        mode = getattr(m.pose_mode, "value", str(m.pose_mode))
        absolute = bool(m.valid and m.absolute_to_origin and mode == PoseMode.ABSOLUTE.value)
        relative = bool(m.valid and mode in (PoseMode.RELATIVE.value, PoseMode.LOCAL.value))
        sel = int(m.reference_id)
        primary = int(tr.current_ref_id)
        direct = bool(absolute and sel == origin)
        derived = bool(absolute and sel != origin)
        if primary != prev_primary:
            primary_changes += 1
        if sel != prev_sel:
            selected_hops += 1
        prev_primary = primary
        prev_sel = sel
        note = tr.recovery_last or {}
        extra = float(note.get("extra_ms") or 0.0) if note else 0.0
        if note:
            fallback_n += 1
            rec_ms.append(extra)
            if note.get("recovered"):
                recovered_n += 1
            if note.get("replacement_avoided"):
                avoided_n += 1
        else:
            normal_ms.append(dt)
        br = getattr(m, "latency_breakdown_ms", None) or {}
        wide_ms.append(sum(float(v) for k, v in br.items() if "wide" in k))
        rows.append(
            dict(
                t=float(t), direct=direct, derived=derived, absolute=absolute, relative=relative,
                valid=bool(m.valid), sel=sel, primary=primary, method=str(m.match_method),
                x=float(m.x), y=float(m.y), s=float(m.s), chain=int(getattr(m, "chain_depth", 0) or 0),
                inliers=int(m.inlier_count or 0),
                reproj=None if m.reprojection_error != m.reprojection_error else float(m.reprojection_error),
                reason=str(getattr(snap, "ref_change_reason", "") or ""),
            )
        )
    n = len(rows)
    def pct(key):
        return 100.0 * sum(1 for r in rows if r[key]) / n if n else 0.0
    times = [r["t"] for r in rows]
    durs = _loss_durations(times, [r["valid"] for r in rows])
    abs_d = _loss_durations(times, [r["absolute"] for r in rows])
    def over(xs, sec):
        return int(sum(d >= sec for d in xs))
    abs_rows = [r for r in rows if r["absolute"]]
    jumps = 0
    for i in range(1, len(abs_rows)):
        a, b = abs_rows[i - 1], abs_rows[i]
        if b["t"] - a["t"] > 0.25:
            continue
        if abs(b["x"] - a["x"]) > 25 or abs(b["y"] - a["y"]) > 25 or abs(b["s"] - a["s"]) > 0.08:
            jumps += 1
    lifetimes, prev, seg = [], None, None
    for r in rows:
        if prev is None:
            prev, seg = r["primary"], r["t"]
            continue
        if r["primary"] != prev:
            lifetimes.append(r["t"] - seg)
            prev, seg = r["primary"], r["t"]
    if prev is not None and rows:
        lifetimes.append(rows[-1]["t"] - seg)
    valid = [r for r in rows if r["valid"]]
    derived_rows = [r for r in rows if r["derived"]]
    return {
        "flight": flight_id,
        "frames": n,
        "origin": origin,
        "origin_features": int(n0),
        "direct_pct": pct("direct"),
        "derived_pct": pct("derived"),
        "abs_pct": pct("absolute"),
        "rel_pct": pct("relative"),
        "any_pct": pct("valid"),
        "loss_pct": 100.0 - pct("valid"),
        "untracked_s": float(sum(durs)),
        "longest_loss_s": float(max(durs) if durs else 0.0),
        "longest_abs_loss_s": float(max(abs_d) if abs_d else 0.0),
        "loss_100": over(durs, 0.10),
        "loss_250": over(durs, 0.25),
        "loss_500": over(durs, 0.50),
        "loss_1000": over(durs, 1.00),
        "primary_replacements": int(primary_changes),
        "selected_hops": int(selected_hops),
        "mean_primary_life_s": float(np.mean(lifetimes)) if lifetimes else None,
        "implausible_jumps": int(jumps),
        "mean_chain_when_derived": float(np.mean([r["chain"] for r in derived_rows])) if derived_rows else 0.0,
        "mean_inliers": float(np.mean([r["inliers"] for r in valid])) if valid else None,
        "median_reproj": float(np.median([r["reproj"] for r in valid if r["reproj"] is not None])) if any(r["reproj"] is not None for r in valid) else None,
        "fallback_frames": int(fallback_n),
        "recovered_frames": int(recovered_n),
        "replacements_avoided": int(avoided_n),
        "process": _time_stats(proc),
        "wide": _time_stats(wide_ms),
        "recovery": _time_stats(rec_ms),
        "normal": _time_stats(normal_ms),
        "proc": [round(v, 3) for v in proc],
        "valid": [int(r["valid"]) for r in rows],
        "direct": [int(r["direct"]) for r in rows],
        "abs": [int(r["absolute"]) for r in rows],
        "primary": [r["primary"] for r in rows],
        "sel": [r["sel"] for r in rows],
        "method": [r["method"] for r in rows],
        "reason": [r["reason"] for r in rows],
        "x": [round(r["x"], 3) for r in rows],
        "y": [round(r["y"], 3) for r in rows],
        "chain": [r["chain"] for r in rows],
        "inliers": [r["inliers"] for r in rows],
        "times": [round(t, 4) for t in times],
    }


def configs_stage1():
    out = [("baseline", Preprocess("none"), None, None)]
    out.append(("clahe_det_always", Preprocess("clahe", "detection_only", clip=1.2, tile=8), None, None))
    for method in ("mean_shift", "mean_std"):
        for apply in ("flow", "wide", "both"):
            out.append((f"{method}_{apply}", Preprocess("none"), PhotoNorm(method, apply), None))
    for lo, hi in ((5, 95), (10, 90), (25, 75)):
        out.append((f"pct_{lo}_{hi}_both", Preprocess("none"), PhotoNorm("robust_percentile", "both", plo=lo, phi=hi), None))
    out.append(("affine_both", Preprocess("none"), PhotoNorm("robust_affine", "both"), None))
    out.append(("local_mean_s8", Preprocess("none"), PhotoNorm("local_mean", "both", sigma=8), None))
    out.append(("local_mean_s24", Preprocess("none"), PhotoNorm("local_mean", "both", sigma=24), None))
    out.append(("local_contrast_s16", Preprocess("none"), PhotoNorm("local_contrast", "both", sigma=16), None))
    return out


def configs_stage2():
    out = []
    for policy in ("fail_only", "low_inliers", "low_confidence", "brightness", "before_replace"):
        out.append((f"clahe_{policy}", Preprocess("none"), None, Recovery(policy, use_clahe=True)))
    return out


def intensity(gray: np.ndarray) -> dict:
    flat = gray.reshape(-1)
    p5, p25, p50, p75, p95 = np.percentile(flat, [5, 25, 50, 75, 95])
    return {
        "mean": float(gray.mean()),
        "median": float(p50),
        "std": float(gray.std()),
        "p5": float(p5),
        "p25": float(p25),
        "p75": float(p75),
        "p95": float(p95),
        "sat_dark": float((gray <= 8).mean()),
        "sat_bright": float((gray >= 247).mean()),
    }


def brightness_table(frames) -> List[dict]:
    rows = []
    prev = None
    for t, fid, im in frames:
        g = _gray(im)
        st = intensity(g)
        st["t"] = float(t)
        st["frame"] = int(fid)
        if prev is None:
            st["d_mean"] = 0.0
            st["d_std"] = 0.0
            st["gain_prev"] = 1.0
            st["off_prev"] = 0.0
            st["ncc_prev"] = 1.0
            st["resid_prev"] = 0.0
        else:
            st["d_mean"] = st["mean"] - prev["mean"]
            st["d_std"] = st["std"] - prev["std"]
            a = prev["std"] / max(st["std"], 1.0)
            b = prev["mean"] - a * st["mean"]
            st["gain_prev"] = float(a)
            st["off_prev"] = float(b)
            st["ncc_prev"] = _ncc(prev["gray"], g)
            corr = np.clip(g.astype(np.float32) * a + b, 0, 255)
            st["resid_prev"] = float(np.sqrt(np.mean((corr - prev["gray"].astype(np.float32)) ** 2)))
        prev = {"mean": st["mean"], "std": st["std"], "gray": g}
        rows.append(st)
    return rows


def _ncc(a, b) -> float:
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    af -= af.mean()
    bf -= bf.mean()
    d = float(np.sqrt(np.sum(af * af) * np.sum(bf * bf)))
    if d < 1e-6:
        return 1.0
    return float(np.sum(af * bf) / d)


def diagnose_124457(frames) -> dict:
    """Why CLAHE detection-only changed reference identity while staying absolute."""
    prep = Preprocess("clahe", "detection_only", clip=1.2, tile=8)
    out = {}
    for name, pr in (("baseline", Preprocess("none")), ("clahe_det", prep)):
        tr = ReferenceTracker(MATCHER, offline_ignore_match_budget=True, preprocess=pr, photo=PhotoNorm("none"), recovery=Recovery("none"))
        tr.lock_origin(frames[0][2], frames[0][0])
        origin = int(tr.origin_id)
        events = []
        counts = {"direct": 0, "derived": 0, "relative": 0, "lost": 0, "primary_changes": 0, "selected_hops": 0}
        prev_p, prev_s = origin, origin
        reasons = {}
        for t, fid, im in frames[1:]:
            snap = tr.process_frame(im, t)
            m = snap.measurement
            mode = getattr(m.pose_mode, "value", str(m.pose_mode))
            absolute = bool(m.valid and m.absolute_to_origin and mode == PoseMode.ABSOLUTE.value)
            sel = int(m.reference_id)
            primary = int(tr.current_ref_id)
            if absolute and sel == origin:
                kind = "direct"
            elif absolute:
                kind = "derived"
            elif m.valid:
                kind = "relative"
            else:
                kind = "lost"
            counts[kind] += 1
            changed = primary != prev_p or sel != prev_s
            if primary != prev_p:
                counts["primary_changes"] += 1
            if sel != prev_s:
                counts["selected_hops"] += 1
            if changed:
                # Independent of this config's preprocess: can the raw origin still lock?
                saved_prep, saved_photo = tr.matcher._prep, getattr(tr.matcher, "_photo", None)
                tr.matcher._prep = Preprocess("none")
                tr.matcher._photo = None
                try:
                    probe = match_pair(tr.matcher, tr.origin_gray, _gray(im), allow_wide=False)
                finally:
                    tr.matcher._prep = saved_prep
                    tr.matcher._photo = saved_photo
                reason = str(getattr(snap, "ref_change_reason", "") or "")
                reasons[reason] = reasons.get(reason, 0) + 1
                events.append(
                    {
                        "t": round(float(t), 3),
                        "frame": int(fid),
                        "from_primary": prev_p,
                        "to_primary": primary,
                        "from_sel": prev_s,
                        "to_sel": sel,
                        "kind": kind,
                        "method": str(m.match_method),
                        "reason": reason,
                        "primary_changed": primary != prev_p,
                        "inliers": int(m.inlier_count or 0),
                        "reproj": None if m.reprojection_error != m.reprojection_error else round(float(m.reprojection_error), 3),
                        "x": round(float(m.x), 2),
                        "y": round(float(m.y), 2),
                        "chain": int(getattr(m, "chain_depth", 0) or 0),
                        "origin_still_matchable": probe is not None and int(probe["n"]) >= 12,
                        "origin_probe_n": 0 if probe is None else int(probe["n"]),
                        "origin_probe_xy": None if probe is None else [round(float(probe["x"]), 2), round(float(probe["y"]), 2)],
                    }
                )
            prev_p, prev_s = primary, sel
        n = sum(counts[k] for k in ("direct", "derived", "relative", "lost"))
        out[name] = {
            "frames": n,
            "counts": counts,
            "direct_pct": 100.0 * counts["direct"] / n,
            "derived_pct": 100.0 * counts["derived"] / n,
            "relative_pct": 100.0 * counts["relative"] / n,
            "lost_pct": 100.0 * counts["lost"] / n,
            "reason_hist": reasons,
            "events": events,
        }
    return out


def _lost_vs(row, base) -> float:
    if not base or not row.get("valid") or not base.get("valid") or len(row["valid"]) != len(base["valid"]):
        return 0.0
    b = np.array(base["valid"])
    c = np.array(row["valid"])
    return float(((b == 1) & (c == 0)).sum())


def _gained_vs(row, base) -> float:
    if not base or not row.get("valid") or not base.get("valid") or len(row["valid"]) != len(base["valid"]):
        return 0.0
    b = np.array(base["valid"])
    c = np.array(row["valid"])
    return float(((b == 0) & (c == 1)).sum())


def _score(row, base) -> float:
    """Direct origin lock first. Replacements and new failures count against."""
    lost = 0.0
    if base is not None and row.get("valid") and base.get("valid") and len(row["valid"]) == len(base["valid"]):
        b = np.array(base["valid"])
        c = np.array(row["valid"])
        lost = 100.0 * float(((b == 1) & (c == 0)).mean())
    return (
        0.50 * float(row["direct_pct"])
        + 0.15 * float(row["any_pct"])
        - 0.20 * float(row["primary_replacements"])
        - 4.0 * float(row["longest_loss_s"])
        - 3.0 * lost
        - 0.4 * float(row["implausible_jumps"])
    )


def run_set(name, cfgs, flights, loaded, deadline_off, done_path):
    done = set()
    if os.path.isfile(done_path):
        with open(done_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r.get("config"), r.get("flight"), r.get("deadline_off")))
    base_mem = {}
    with open(done_path, "a") as f:
        for cfg_name, prep, photo, recovery in cfgs:
            for fid in flights:
                if (cfg_name, fid, deadline_off) in done:
                    if cfg_name == "baseline" and fid not in base_mem:
                        pass
                    continue
                frames = loaded[fid]
                t0 = time.perf_counter()
                row = replay(frames, prep, photo, recovery, fid, deadline_off)
                row["config"] = cfg_name
                row["deadline_off"] = deadline_off
                row["stage"] = name
                row["wall_s"] = time.perf_counter() - t0
                if cfg_name == "baseline":
                    base_mem[fid] = row
                base = base_mem.get(fid)
                if base is None:
                    # baseline may already be in the file from an earlier line
                    row["score"] = _score(row, None)
                else:
                    row["score"] = _score(row, base)
                    if row.get("valid") and base.get("valid") and len(row["valid"]) == len(base["valid"]):
                        b = np.array(base["valid"])
                        c = np.array(row["valid"])
                        row["lost_baseline_frames"] = int(((b == 1) & (c == 0)).sum())
                        row["gained_frames"] = int(((b == 0) & (c == 1)).sum())
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(
                    f"{name} {cfg_name} {fid} direct={row.get('direct_pct')} any={row.get('any_pct')} "
                    f"prim={row.get('primary_replacements')} hops={row.get('selected_hops')} "
                    f"ms={(row.get('process') or {}).get('mean')} wall={row['wall_s']:.1f}s",
                    flush=True,
                )


def synthetic(images, cfgs) -> List[dict]:
    """Known warps plus exposure. Rotation error uses the tracker's sign.

    OpenCV's positive angle is opposite pose.theta, so the truth in tracker
    convention is the negation of the requested angle. Magnitude error is
    | |estimate| - |requested| |, which is what the previous report should
    have used.
    """
    import wall_flow_v3
    from preprocess_bench import _degrade, _warp

    rows = []
    gains = (0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5)
    offsets = (-40, -20, -10, 0, 10, 20, 40)
    gammas = (0.7, 0.85, 1.0, 1.2, 1.4)
    for cfg_name, prep, photo, recovery in cfgs:
        for label, bgr in images:
            wall_flow_v3._prep = prep
            wall_flow_v3._photo = photo
            h, w = _gray(bgr).shape
            trials = []
            def one(kind, cur, tx, ty, deg, scale):
                # Full tracker so conditional CLAHE and normalization actually run.
                tr = ReferenceTracker(
                    MATCHER,
                    offline_ignore_match_budget=True,
                    replay_frames_are_fresh=True,
                    preprocess=prep,
                    photo=photo if photo is not None else PhotoNorm("none"),
                    recovery=recovery if recovery is not None else Recovery("none"),
                )
                ok, _, _ = tr.lock_origin(bgr, 0.0)
                if not ok:
                    trials.append({"kind": kind, "ok": 0})
                    return
                m = tr.process_frame(cur, 0.05).measurement
                if not m.valid:
                    trials.append({"kind": kind, "ok": 0})
                    return
                est = float(m.theta_deg)
                truth = -float(deg)  # tracker sign is opposite OpenCV
                trials.append(
                    {
                        "kind": kind,
                        "ok": 1,
                        "trans": float(np.hypot(m.x - tx, m.y - ty)),
                        "rot": float(abs(est - truth)),
                        "rot_mag": float(abs(abs(est) - abs(deg))),
                        "scale": float(abs(m.s - scale)),
                        "n": int(m.inlier_count or 0),
                        "direct": int(bool(m.absolute_to_origin and int(m.reference_id) == int(tr.origin_id))),
                    }
                )
            rng = np.random.RandomState(20261216)
            # Still, one photometric axis at a time.
            for g in gains:
                one(f"still_gain_{g:g}", _photo_apply(bgr, g, 0, 1), 0, 0, 0, 1)
            for off in offsets:
                one(f"still_off_{off:g}", _photo_apply(bgr, 1, off, 1), 0, 0, 0, 1)
            for gm in gammas:
                one(f"still_gamma_{gm:g}", _photo_apply(bgr, 1, 0, gm), 0, 0, 0, 1)
            shifted = _warp(bgr, 5, 0, 0, 1)
            for g in (0.6, 1.0, 1.5):
                one(f"shift5_gain_{g:g}", _photo_apply(shifted, g, 0, 1), 5, 0, 0, 1)
            one("rot5", _warp(bgr, 0, 0, 5, 1), 0, 0, 5, 1)
            one("rot5_gain1.5", _photo_apply(_warp(bgr, 0, 0, 5, 1), 1.5, 0, 1), 0, 0, 5, 1)
            one("scale5", _warp(bgr, 0, 0, 0, 1.05), 0, 0, 0, 1.05)
            one("nonuniform", _nonuniform(bgr), 0, 0, 0, 1)
            one("jpeg40", _degrade(bgr, "jpeg40", rng), 0, 0, 0, 1)
            one("noise", _degrade(bgr, "noise", rng), 0, 0, 0, 1)
            one("blur", _degrade(bgr, "blur", rng), 0, 0, 0, 1)
            one("occlusion", _occlude(bgr), 0, 0, 0, 1)
            # Short out-and-back with a gradual exposure ramp, then an abrupt frame.
            traj = _trajectory(bgr, prep, photo, recovery)
            rows.append({"config": cfg_name, "image": label, "trials": trials, "trajectory": traj})
            print(f"synth {cfg_name} {label} ok={100*np.mean([t['ok'] for t in trials]):.0f}", flush=True)
        wall_flow_v3._photo = None
        wall_flow_v3._prep = Preprocess("none")
    return rows


def _photo_apply(bgr, gain, offset, gamma):
    x = bgr.astype(np.float32) / 255.0
    x = np.clip(x, 0, 1) ** float(gamma)
    x = x * float(gain) * 255.0 + float(offset)
    return np.clip(x, 0, 255).astype(np.uint8)


def _nonuniform(bgr):
    h, w = bgr.shape[:2]
    yy = np.linspace(0.7, 1.35, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.85, 1.15, w, dtype=np.float32)[None, :]
    field = yy * xx
    return np.clip(bgr.astype(np.float32) * field[..., None], 0, 255).astype(np.uint8)


def _occlude(bgr):
    out = bgr.copy()
    h, w = out.shape[:2]
    out[h // 3:h // 3 + 30, w // 4:w // 4 + 40] = 20
    return out


def _trajectory(bgr, prep, photo, recovery=None) -> dict:
    """8 frames out, 8 back, gradual gain, one abrupt dark frame. Known return is 0."""
    from preprocess_bench import _warp
    tr = ReferenceTracker(
        MATCHER, offline_ignore_match_budget=True, replay_frames_are_fresh=True, preprocess=prep,
        photo=photo if photo is not None else PhotoNorm("none"),
        recovery=recovery if recovery is not None else Recovery("none"),
    )
    tr.lock_origin(bgr, 0.0)
    gains = np.linspace(1.0, 1.4, 8)
    seq = []
    for i, g in enumerate(gains):
        tx = 2.0 * (i + 1)
        im = _photo_apply(_warp(bgr, tx, 0, 0, 1), g, 0, 1)
        seq.append((0.05 * (i + 1), tx, im))
    for i, g in enumerate(gains[::-1]):
        tx = 2.0 * (7 - i)
        im = _photo_apply(_warp(bgr, tx, 0, 0, 1), float(g), 0, 1)
        if i == 3:
            im = _photo_apply(_warp(bgr, tx, 0, 0, 1), 0.6, -20, 1)
        seq.append((0.05 * (9 + i), tx, im))
    xs = []
    repl = 0
    prev = int(tr.current_ref_id)
    lost = 0
    for t, tx, im in seq:
        snap = tr.process_frame(im, t)
        m = snap.measurement
        if int(tr.current_ref_id) != prev:
            repl += 1
            prev = int(tr.current_ref_id)
        if not m.valid:
            lost += 1
            xs.append(None)
        else:
            xs.append(float(m.x))
    final = xs[-1]
    return {
        "final_x": final,
        "final_err": None if final is None else abs(final - 0.0),
        "lost_frames": lost,
        "primary_replacements": repl,
        "steps": [None if v is None else round(v, 2) for v in xs],
    }


def pick_images(loaded) -> List[tuple]:
    """Diverse real frames: bright, dark, few corners, blur, a climb frame."""
    from wall_hover_vision import count_features
    pool = []
    for fid in ("20261216-140304", "20261216-143106", "20261216-124457", "20261216-150836"):
        frames = loaded.get(fid)
        if not frames:
            continue
        for idx in (0, len(frames) // 5, len(frames) // 2, max(0, len(frames) - 1)):
            im = frames[idx][2]
            g = _gray(im)
            pool.append((float(g.mean()), float(cv2.Laplacian(g, cv2.CV_64F).var()), count_features(g), fid, idx, im))
    if not pool:
        return []
    picks = []
    def take(key, reverse, label):
        row = sorted(pool, key=key, reverse=reverse)[0]
        picks.append((f"{label}_{row[3]}_{row[4]}", row[5]))
    take(lambda r: r[0], True, "bright")
    take(lambda r: r[0], False, "dark")
    take(lambda r: r[2], False, "few_corners")
    take(lambda r: r[1], False, "blurry")
    # Climb: early frame of the climb-loss flight.
    fr = loaded["20261216-140304"]
    picks.append(("climb_140304_8", fr[min(8, len(fr) - 1)][2]))
    # A textured middle frame.
    fr2 = loaded["20261216-124457"]
    picks.append(("mid_124457", fr2[len(fr2) // 2][2]))
    return picks


def plot_brightness(path, series):
    """series: list of (t, value, lost_bool)."""
    if not series:
        return
    W, H = 900, 280
    img = np.full((H, W, 3), 255, np.uint8)
    ts = [s[0] for s in series]
    vs = [s[1] for s in series]
    t0, t1 = min(ts), max(ts) or 1
    v0, v1 = min(vs), max(vs)
    if abs(v1 - v0) < 1e-3:
        v1 = v0 + 1
    def xy(t, v):
        x = int(40 + (t - t0) / max(1e-6, t1 - t0) * (W - 60))
        y = int(H - 30 - (v - v0) / (v1 - v0) * (H - 50))
        return x, y
    for (t, v, lost), nxt in zip(series, series[1:] + [series[-1]]):
        a, b = xy(t, v), xy(nxt[0], nxt[1])
        cv2.line(img, a, b, (40, 90, 160), 1, cv2.LINE_AA)
        if lost:
            cv2.circle(img, a, 3, (40, 40, 200), -1, cv2.LINE_AA)
    cv2.putText(img, "brightness delta (blue)  loss starts (red)", (40, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def plot_refs(path, times, primary):
    if not times:
        return
    W, H = 900, 200
    img = np.full((H, W, 3), 255, np.uint8)
    ids = sorted(set(primary))
    t0, t1 = times[0], times[-1] or 1
    for i, (t, pid) in enumerate(zip(times, primary)):
        x = int(20 + (t - t0) / max(1e-6, t1 - t0) * (W - 40))
        y = 30 + (ids.index(pid) % 8) * 18
        cv2.circle(img, (x, y), 2, (20, 20, 20), -1)
    cv2.putText(img, "primary reference id over time", (20, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def plot_hist(path, values, title):
    if not values:
        return
    W, H = 640, 240
    img = np.full((H, W, 3), 255, np.uint8)
    hist, edges = np.histogram(values, bins=30)
    peak = max(int(hist.max()), 1)
    for i, h in enumerate(hist):
        x0 = 30 + int(i * (W - 50) / len(hist))
        x1 = 30 + int((i + 1) * (W - 50) / len(hist))
        y1 = H - 25
        y0 = y1 - int(h / peak * (H - 50))
        cv2.rectangle(img, (x0, y0), (x1, y1), (50, 100, 160), -1)
    cv2.putText(img, title, (30, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def main():
    os.makedirs(OUT, exist_ok=True)
    flights = discover()
    with open(os.path.join(OUT, "flights.json"), "w") as f:
        json.dump(list(flights.values()), f, indent=2)
    n8 = sum(1 for v in flights.values() if v["hardware"] in ("WIFI_8K", "WIFI_8K_no_reply"))
    print(f"flights {len(flights)} wifi8k {n8}", flush=True)
    want = set(SELECT) | NEW_HOLDOUT | PREV_HOLDOUT | set(LEGACY_FOCUS)
    want |= {fid for fid, meta in flights.items() if meta["hardware"] in ("WIFI_8K", "WIFI_8K_no_reply")}
    loaded = {}
    for fid in sorted(want):
        if fid not in flights:
            print("missing", fid, flush=True)
            continue
        loaded[fid] = load_flight(flights[fid]["rel"])
        print(f"loaded {fid} {flights[fid]['hardware']} frames={len(loaded[fid])}", flush=True)

    # Brightness on every loaded recording, plus baseline tracking for the correlation.
    bright_path = os.path.join(OUT, "brightness.jsonl")
    if not os.path.isfile(bright_path):
        base_cfg = configs_stage1()[0]
        with open(bright_path, "w") as f:
            for fid, frames in loaded.items():
                stats = brightness_table(frames)
                row = replay(frames, base_cfg[1], base_cfg[2], base_cfg[3], fid, True)
                # Align stats[1:] with replay rows (origin frame has no match).
                paired = []
                for st, rec_t, valid, direct in zip(stats[1:], row["times"], row["valid"], row["direct"]):
                    paired.append({
                        "t": st["t"], "d_mean": st["d_mean"], "d_std": st["d_std"],
                        "gain": st["gain_prev"], "off": st["off_prev"], "ncc": st["ncc_prev"],
                        "resid": st["resid_prev"], "std": st["std"], "mean": st["mean"],
                        "sat_dark": st["sat_dark"], "sat_bright": st["sat_bright"],
                        "valid": valid, "direct": direct,
                    })
                f.write(json.dumps({"flight": fid, "hardware": flights[fid]["hardware"], "frames": paired}) + "\n")
                print(f"brightness {fid} n={len(paired)}", flush=True)

    diag_path = os.path.join(OUT, "diag_124457.json")
    if not os.path.isfile(diag_path) and "20261216-124457" in loaded:
        diag = diagnose_124457(loaded["20261216-124457"])
        with open(diag_path, "w") as f:
            json.dump(diag, f)
        for name, d in diag.items():
            print(name, "direct", round(d["direct_pct"], 1), "derived", round(d["derived_pct"], 1),
                  "primary", d["counts"]["primary_changes"], "hops", d["counts"]["selected_hops"], flush=True)

    sel_path = os.path.join(OUT, "selection.jsonl")
    run_set("photo", configs_stage1(), [f for f in SELECT if f in loaded], loaded, True, sel_path)
    run_set("policy", configs_stage2(), [f for f in SELECT if f in loaded], loaded, True, sel_path)

    rows = [json.loads(l) for l in open(sel_path) if l.strip()]
    # Scores need the baseline of the same flight. Recompute.
    base = {(r["flight"]): r for r in rows if r["config"] == "baseline" and r.get("deadline_off")}
    by = {}
    for r in rows:
        if not r.get("deadline_off") or "error" in r:
            continue
        b = base.get(r["flight"])
        r["score"] = _score(r, b)
        by.setdefault(r["config"], []).append(r)
    ranking = []
    for cfg, items in by.items():
        ranking.append({"config": cfg, "score": float(np.mean([i["score"] for i in items])),
                        "direct": float(np.mean([i["direct_pct"] for i in items])),
                        "any": float(np.mean([i["any_pct"] for i in items])),
                        "repl": float(np.mean([i["primary_replacements"] for i in items])),
                        "hops": float(np.mean([i["selected_hops"] for i in items])),
                        "longest": float(np.mean([i["longest_loss_s"] for i in items])),
                        "ms": float(np.mean([i["process"]["mean"] for i in items])),
                        "lost_base": float(np.mean([i.get("lost_baseline_frames") or 0 for i in items])),
                        "gained": float(np.mean([i.get("gained_frames") or 0 for i in items]))})
    ranking.sort(key=lambda r: -r["score"])
    print("RANK", [(r["config"], round(r["score"], 2), round(r["direct"], 1)) for r in ranking[:8]], flush=True)

    photo_names = {c[0] for c in configs_stage1() if c[0] not in ("baseline", "clahe_det_always")}
    policy_names = {c[0] for c in configs_stage2()}
    best_photo = next(r["config"] for r in ranking if r["config"] in photo_names)
    best_policy = next(r["config"] for r in ranking if r["config"] in policy_names)
    photo_obj = dict((c[0], c) for c in configs_stage1())[best_photo]
    policy = best_policy.replace("clahe_", "")
    combos = [
        (f"{best_photo}+{best_policy}", photo_obj[1], photo_obj[2], Recovery(policy, use_clahe=True)),
        (f"photo_on_fail_{best_photo}", Preprocess("none"), None, Recovery("fail_only", photo=photo_obj[2])),
        ("photo_then_clahe", Preprocess("none"), None, Recovery("fail_only", use_clahe=True, photo=photo_obj[2], photo_then_clahe=True)),
        ("photo_and_clahe", Preprocess("none"), None, Recovery("fail_only", use_clahe=True, photo=photo_obj[2])),
    ]
    # Also the before_replace policy with the best photo always on, if that policy won or not:
    if policy != "before_replace":
        combos.append((f"{best_photo}+clahe_before_replace", photo_obj[1], photo_obj[2], Recovery("before_replace", use_clahe=True)))
    run_set("combo", combos, [f for f in SELECT if f in loaded], loaded, True, sel_path)

    rows = [json.loads(l) for l in open(sel_path) if l.strip()]
    base = {r["flight"]: r for r in rows if r["config"] == "baseline"}
    by = {}
    for r in rows:
        if "error" in r:
            continue
        r["score"] = _score(r, base.get(r["flight"]))
        by.setdefault(r["config"], []).append(r)
    ranking = []
    for cfg, items in by.items():
        ranking.append({"config": cfg, "score": float(np.mean([i["score"] for i in items])),
                        "direct": float(np.mean([i["direct_pct"] for i in items])),
                        "any": float(np.mean([i["any_pct"] for i in items])),
                        "repl": float(np.mean([i["primary_replacements"] for i in items])),
                        "hops": float(np.mean([i["selected_hops"] for i in items])),
                        "longest": float(np.mean([i["longest_loss_s"] for i in items])),
                        "ms": float(np.mean([i["process"]["mean"] for i in items])),
                        "lost_base": float(np.mean([_lost_vs(i, base.get(i["flight"])) for i in items])),
                        "gained": float(np.mean([_gained_vs(i, base.get(i["flight"])) for i in items])),
                        "hard_direct": float(np.mean([i["direct_pct"] for i in items if i["flight"] in DIFFICULT])),
                        })
    ranking.sort(key=lambda r: -r["score"])
    final_names = ["baseline", "clahe_det_always"]
    for r in ranking:
        if r["config"] not in final_names:
            final_names.append(r["config"])
        if len(final_names) >= 5:
            break
    print("FINALS", final_names, flush=True)
    # Leave-one-flight-out on the selection scores.
    loo = []
    sel_rows = [r for r in rows if r["flight"] in SELECT and "error" not in r]
    for hold in SELECT:
        acc = {}
        for r in sel_rows:
            if r["flight"] == hold:
                continue
            acc.setdefault(r["config"], []).append(r["score"])
        if not acc:
            continue
        winner = max(acc, key=lambda k: float(np.mean(acc[k])))
        loo.append({"left_out": hold, "winner": winner})
    print("LOO", loo, flush=True)

    all_cfgs = {c[0]: c for c in configs_stage1() + configs_stage2() + combos}
    final_cfgs = [all_cfgs[n] for n in final_names if n in all_cfgs]
    wifi = [fid for fid, meta in flights.items() if meta["hardware"] in ("WIFI_8K", "WIFI_8K_no_reply") and fid in loaded]
    final_path = os.path.join(OUT, "final.jsonl")
    for deadline in (True, False):
        run_set("final", final_cfgs, wifi, loaded, deadline, final_path)
        run_set("legacy", final_cfgs, [f for f in LEGACY_FOCUS if f in loaded], loaded, deadline, final_path)

    synth_cfgs = [all_cfgs[n] for n in final_names if n in all_cfgs]
    images = pick_images(loaded)
    synth_rows = synthetic(images, synth_cfgs)
    with open(os.path.join(OUT, "synthetic.jsonl"), "w") as f:
        for r in synth_rows:
            f.write(json.dumps(r) + "\n")

    summary = {
        "ranking_selection": ranking,
        "finalists": final_names,
        "best_photo": best_photo,
        "best_policy": best_policy,
        "loo": loo,
        "hardware_note": "WIFI_8K is a TZH reply (54 5a 48) or, when the drone sent no reply, a flight_wifi_summary.json from this port's logger (WIFI_8K_no_reply). Legacy cave-drone-gz logs name no protocol and stay unknown_legacy.",
    }
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote summary", flush=True)


if __name__ == "__main__":
    main()
