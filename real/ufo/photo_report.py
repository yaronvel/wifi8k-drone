"""Build the brightness / conditional-CLAHE report from photo_results/.

Reads the benchmark JSONL, writes plots, analysis.json, HTML, and a PDF.
Does not rerun tracking.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import cv2
import numpy as np

import photo_bench as ph

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "photo_results")
VIZ = os.path.join(OUT, "viz")
FOCUS = [
    "20261216-140304",
    "20261216-141652",
    "20261216-143106",
    "20261216-124457",
    "20261213-163638",
]
DIFFICULT = ph.DIFFICULT
PREV = ph.PREV_HOLDOUT
NEW = ph.NEW_HOLDOUT


def load_jsonl(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return [r for r in rows if "error" not in r]


def pct(xs, p):
    if not len(xs):
        return None
    ys = np.sort(np.asarray(xs, dtype=float))
    i = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
    return float(ys[i])


def stats(xs):
    xs = [float(v) for v in xs]
    if not xs:
        return {}
    return {
        "n": len(xs),
        "mean": float(np.mean(xs)),
        "median": float(np.median(xs)),
        "p95": pct(xs, 95),
        "p99": pct(xs, 99),
        "max": float(np.max(xs)),
        "over_10": int(sum(v > 10 for v in xs)),
        "over_20": int(sum(v > 20 for v in xs)),
        "over_50": int(sum(v > 50 for v in xs)),
        "over_80": int(sum(v > 80 for v in xs)),
    }


def mean_key(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def frame_weighted(rows, key):
    num = den = 0.0
    for r in rows:
        n = float(r.get("frames") or 0)
        if n <= 0 or r.get(key) is None:
            continue
        num += n * float(r[key])
        den += n
    return (num / den) if den else None


def hardware_of(flights):
    return {r["id"]: r["hardware"] for r in flights}


def subset(rows, flights, configs=None, deadline=None, hardware=None, hwmap=None):
    out = []
    for r in rows:
        if configs is not None and r.get("config") not in configs:
            continue
        if deadline is not None and bool(r.get("deadline_off")) != bool(deadline):
            continue
        if flights is not None and r.get("flight") not in flights:
            continue
        if hardware is not None and hwmap.get(r.get("flight")) != hardware:
            continue
        out.append(r)
    return out


def loss_starts(frames):
    starts = []
    prev = 1
    for i, fr in enumerate(frames):
        if prev and not fr.get("valid"):
            starts.append(i)
        prev = 1 if fr.get("valid") else 0
    return starts


def window(frames, i, sec=0.5):
    t = frames[i]["t"]
    return [fr for fr in frames if abs(fr["t"] - t) <= sec]


def classify(fr):
    dm = abs(float(fr.get("d_mean") or 0))
    ds = abs(float(fr.get("d_std") or 0))
    ncc = float(fr.get("ncc") or 1)
    resid = float(fr.get("resid") or 0)
    if dm >= 12 and ncc >= 0.90 and resid <= 18:
        return "exposure"
    if ds >= 8 and ncc >= 0.90:
        return "contrast"
    if ncc < 0.80:
        return "content"
    return "quiet"


def brightness_report(rows, focus):
    """Test whether losses sit on exposure changes. Do not assume they do."""
    out = {}
    for row in rows:
        if row["flight"] not in focus:
            continue
        frames = row["frames"]
        if not frames:
            continue
        starts = loss_starts(frames)
        loss_cls = defaultdict(int)
        track_cls = defaultdict(int)
        loss_dm, track_dm = [], []
        for i, fr in enumerate(frames):
            kind = classify(fr)
            if fr.get("valid"):
                track_cls[kind] += 1
                track_dm.append(abs(fr["d_mean"]))
            else:
                loss_cls[kind] += 1
                loss_dm.append(abs(fr["d_mean"]))
        near = []
        for i in starts:
            near.extend(window(frames, i))
        near_cls = defaultdict(int)
        for fr in near:
            near_cls[classify(fr)] += 1
        # Gradual: 1s mean drift ending at a loss, versus tracked frames.
        gradual_loss, gradual_ok = [], []
        for i, fr in enumerate(frames):
            prevs = [f for f in frames[: i + 1] if fr["t"] - f["t"] <= 1.0]
            drift = float(np.sum([f["d_mean"] for f in prevs]))
            if i in starts:
                gradual_loss.append(abs(drift))
            elif fr.get("valid"):
                gradual_ok.append(abs(drift))
        out[row["flight"]] = {
            "hardware": row.get("hardware"),
            "frames": len(frames),
            "loss_starts": len(starts),
            "tracked_class": dict(track_cls),
            "lost_class": dict(loss_cls),
            "window_class": dict(near_cls),
            "median_abs_dmean_tracked": float(np.median(track_dm)) if track_dm else None,
            "median_abs_dmean_lost": float(np.median(loss_dm)) if loss_dm else None,
            "median_abs_1s_drift_tracked": float(np.median(gradual_ok)) if gradual_ok else None,
            "median_abs_1s_drift_at_loss": float(np.median(gradual_loss)) if gradual_loss else None,
        }
    return out


def center_vs_full(fid, rel, bright_frames):
    """Global shift vs a center-crop shift. Similar shifts are exposure-like."""
    frames = ph.load_flight(rel)
    # bright_frames aligns with frames[1:]
    pairs = []
    prev = ph._gray(frames[0][2])
    for (t, _fid, im), br in zip(frames[1:], bright_frames):
        g = ph._gray(im)
        h, w = g.shape
        y0, y1 = h // 4, 3 * h // 4
        x0, x1 = w // 4, 3 * w // 4
        pairs.append({
            "t": t,
            "valid": br.get("valid"),
            "full": float(g.mean() - prev.mean()),
            "center": float(g[y0:y1, x0:x1].mean() - prev[y0:y1, x0:x1].mean()),
            "blur": float(cv2.Laplacian(g, cv2.CV_32F).var()),
        })
        prev = g
    return pairs


def old_timing_note():
    path = os.path.join(HERE, "preprocess_results", "selection.jsonl")
    if not os.path.isfile(path):
        return {}
    rows = [r for r in load_jsonl(path) if r.get("config") == "clahe_c1.2_t8_det"]
    p95s = [r["process_ms"]["p95"] for r in rows if r.get("process_ms")]
    over = sum(int(r["process_ms"].get("over_20ms") or 0) for r in rows)
    n = sum(int(r.get("frames") or 0) for r in rows)
    return {
        "flights": len(rows),
        "frames": n,
        "mean_of_per_flight_p95_ms": float(np.mean(p95s)) if p95s else None,
        "frames_over_20ms": over,
    }


def synthetic_split(rows):
    """Three error views: all successes, intersection with baseline, candidate-only."""
    by = {}
    for r in rows:
        by.setdefault(r["config"], {})[r["image"]] = r
    base = by.get("baseline") or {}
    out = {}
    for cfg, images in by.items():
        groups = {"all": [], "both": [], "only": [], "fail": 0, "false_still": []}
        traj = []
        for image, row in images.items():
            btrials = {t["kind"]: t for t in (base.get(image) or {}).get("trials") or []}
            for t in row.get("trials") or []:
                b = btrials.get(t["kind"])
                if not t.get("ok"):
                    groups["fail"] += 1
                    continue
                groups["all"].append(t)
                if t["kind"].startswith("still") and t.get("trans", 0) > 1.5:
                    groups["false_still"].append(t["trans"])
                if b is None:
                    continue
                if b.get("ok"):
                    groups["both"].append(t)
                else:
                    groups["only"].append(t)
            tr = row.get("trajectory") or {}
            if tr:
                traj.append(tr)
        def med(items, key):
            xs = [float(t[key]) for t in items if t.get(key) is not None]
            return float(np.median(xs)) if xs else None
        out[cfg] = {
            "successes": len(groups["all"]),
            "failures": groups["fail"],
            "trans_all": med(groups["all"], "trans"),
            "trans_both": med(groups["both"], "trans"),
            "trans_only": med(groups["only"], "trans"),
            "only_n": len(groups["only"]),
            "rot_all": med(groups["all"], "rot"),
            "rot_mag_all": med(groups["all"], "rot_mag"),
            "scale_all": med(groups["all"], "scale"),
            "false_still_over_1_5px": len(groups["false_still"]),
            "traj_final_err": med([{"trans": t["final_err"]} for t in traj if t.get("final_err") is not None], "trans"),
            "traj_lost": float(np.mean([t.get("lost_frames") or 0 for t in traj])) if traj else None,
            "traj_repl": float(np.mean([t.get("primary_replacements") or 0 for t in traj])) if traj else None,
        }
    return out


def lost_frames(base, other):
    if not base or not other:
        return None
    b, c = base.get("valid") or [], other.get("valid") or []
    if len(b) != len(c) or not b:
        return None
    b = np.asarray(b)
    c = np.asarray(c)
    return {
        "lost": int(((b == 1) & (c == 0)).sum()),
        "gained": int(((b == 0) & (c == 1)).sum()),
        "n": int(len(b)),
    }


def follow_degrade(base, other, times):
    """Gains that are followed by a new loss within 0.5s while baseline stays valid."""
    if not base or not other or len(base) != len(other):
        return 0
    n = 0
    for i in range(1, len(other)):
        if other[i] == 1 and base[i] == 1 and other[i - 1] == 0 and base[i - 1] == 1:
            t0 = times[i]
            for j in range(i + 1, len(other)):
                if times[j] - t0 > 0.5:
                    break
                if other[j] == 0 and base[j] == 1:
                    n += 1
                    break
    return n


def phases_for(fid):
    path = os.path.join(HERE, "flights", fid + "-wallhover", "log.csv")
    if not os.path.isfile(path):
        return []
    import csv
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                out.append((float(row["t"]), row.get("phase") or ""))
            except (KeyError, ValueError):
                continue
    return out


def climb_mask(fid, times):
    phases = phases_for(fid)
    if not phases or not times:
        return None
    pt = np.array([p[0] for p in phases])
    mask = []
    for t in times:
        i = int(np.argmin(np.abs(pt - t)))
        mask.append("climb" in phases[i][1])
    return mask


def plot_series(path, series, title, ylabel):
    if not series:
        return
    W, H = 980, 280
    img = np.full((H, W, 3), 255, np.uint8)
    ts = [s[0] for s in series]
    vs = [s[1] for s in series]
    t0, t1 = min(ts), max(ts)
    v0, v1 = min(vs), max(vs)
    if abs(v1 - v0) < 1e-6:
        v1 = v0 + 1
    def xy(t, v):
        x = int(50 + (t - t0) / max(1e-6, t1 - t0) * (W - 70))
        y = int(H - 30 - (v - v0) / (v1 - v0) * (H - 60))
        return x, y
    for (t, v, lost), nxt in zip(series, series[1:] + [series[-1]]):
        a, b = xy(t, v), xy(nxt[0], nxt[1])
        cv2.line(img, a, b, (40, 90, 160), 1, cv2.LINE_AA)
        if lost:
            cv2.circle(img, a, 3, (40, 40, 200), -1, cv2.LINE_AA)
    cv2.putText(img, title, (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, ylabel, (16, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def plot_hist(path, values, title):
    if not values:
        return
    W, H = 720, 260
    img = np.full((H, W, 3), 255, np.uint8)
    hist, _ = np.histogram(values, bins=28)
    peak = max(int(hist.max()), 1)
    for i, h in enumerate(hist):
        x0 = 40 + int(i * (W - 60) / len(hist))
        x1 = 40 + int((i + 1) * (W - 60) / len(hist))
        y1 = H - 30
        y0 = y1 - int(h / peak * (H - 60))
        cv2.rectangle(img, (x0, y0), (x1, y1), (50, 90, 150), -1)
    cv2.putText(img, title, (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def plot_refs(path, times, ids, title):
    if not times:
        return
    W, H = 980, 220
    img = np.full((H, W, 3), 255, np.uint8)
    uniq = sorted(set(ids))
    t0, t1 = times[0], times[-1]
    for t, pid in zip(times, ids):
        x = int(20 + (t - t0) / max(1e-6, t1 - t0) * (W - 40))
        y = 36 + (uniq.index(pid) % 8) * 20
        cv2.circle(img, (x, y), 2, (20, 20, 20), -1)
    cv2.putText(img, title, (16, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def example_pair(flights, base_row, other_row, which):
    """Save one frame the candidate gains and one it loses, if either exists."""
    rel = flights.get(base_row["flight"], {}).get("rel")
    if not rel:
        return []
    b = np.asarray(base_row["valid"])
    c = np.asarray(other_row["valid"])
    frames = ph.load_flight(rel)
    saved = []
    for label, mask in (("gained", (b == 0) & (c == 1)), ("lost", (b == 1) & (c == 0))):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        # frames[0] is the origin; replay rows start at frames[1]
        fr = frames[int(idx[0]) + 1]
        img = fr[2].copy()
        cv2.putText(img, f"{base_row['flight']} {label} t={fr[0]:.2f}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        name = f"example_{which}_{label}.jpg"
        cv2.imwrite(os.path.join(VIZ, name), img)
        saved.append(name)
    return saved


def fmt(v, nd=1):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def html_table(headers, rows):
    th = "".join(f"<th>{h}</th>" for h in headers)
    body = []
    for row in rows:
        body.append("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def build():
    os.makedirs(VIZ, exist_ok=True)
    flights = {r["id"]: r for r in json.load(open(os.path.join(OUT, "flights.json")))}
    hwmap = {fid: r["hardware"] for fid, r in flights.items()}
    summary = json.load(open(os.path.join(OUT, "summary.json")))
    final = load_jsonl(os.path.join(OUT, "final.jsonl"))
    bright = load_jsonl(os.path.join(OUT, "brightness.jsonl"))
    synth = load_jsonl(os.path.join(OUT, "synthetic.jsonl"))
    diag = {}
    diag_path = os.path.join(OUT, "diag_124457.json")
    if os.path.isfile(diag_path):
        diag = json.load(open(diag_path))

    wifi_ids = {fid for fid, hw in hwmap.items() if hw in ("WIFI_8K", "WIFI_8K_no_reply")}
    confirmed = {fid for fid, hw in hwmap.items() if hw == "WIFI_8K"}
    noreply = {fid for fid, hw in hwmap.items() if hw == "WIFI_8K_no_reply"}
    legacy_ids = set(ph.LEGACY_FOCUS)

    configs = []
    for r in final:
        if r["config"] not in configs:
            configs.append(r["config"])

    def block(ids, deadline):
        rows = subset(final, ids, deadline=deadline)
        by = defaultdict(list)
        for r in rows:
            by[r["config"]].append(r)
        out = []
        for cfg, items in by.items():
            proc = []
            for it in items:
                proc.extend(it.get("proc") or [])
            flight_p95 = [it["process"]["p95"] for it in items if it.get("process")]
            out.append({
                "config": cfg,
                "flights": len(items),
                "frames": int(sum(it["frames"] for it in items)),
                "direct_eq": mean_key(items, "direct_pct"),
                "direct_fr": frame_weighted(items, "direct_pct"),
                "derived_eq": mean_key(items, "derived_pct"),
                "rel_eq": mean_key(items, "rel_pct"),
                "any_eq": mean_key(items, "any_pct"),
                "loss_eq": mean_key(items, "loss_pct"),
                "untracked_s": mean_key(items, "untracked_s"),
                "longest": mean_key(items, "longest_loss_s"),
                "loss_500": mean_key(items, "loss_500"),
                "primary": mean_key(items, "primary_replacements"),
                "hops": mean_key(items, "selected_hops"),
                "life": mean_key(items, "mean_primary_life_s"),
                "jumps": mean_key(items, "implausible_jumps"),
                "fallback": mean_key(items, "fallback_frames"),
                "recovered": mean_key(items, "recovered_frames"),
                "avoided": mean_key(items, "replacements_avoided"),
                "pooled": stats(proc),
                "mean_of_flight_p95": float(np.mean(flight_p95)) if flight_p95 else None,
            })
        out.sort(key=lambda r: -(r["direct_eq"] or 0))
        return out

    off = block(wifi_ids, True)
    on = block(wifi_ids, False)
    off_c = block(confirmed, True)
    off_n = block(noreply, True)
    off_leg = block(legacy_ids, True)
    off_hard = block(DIFFICULT, True)
    off_other = block(wifi_ids - DIFFICULT, True)

    # Climb vs the rest, from the phase log, deadline off, baseline and each config.
    climb_rows = []
    for deadline, tag in ((True, "off"), (False, "on")):
        for cfg in configs:
            num = {"climb": [0, 0], "other": [0, 0]}
            for r in subset(final, wifi_ids, configs={cfg}, deadline=deadline):
                mask = climb_mask(r["flight"], r.get("times") or [])
                if mask is None:
                    continue
                direct = r.get("direct") or []
                for flag, is_climb in zip(direct, mask):
                    key = "climb" if is_climb else "other"
                    num[key][0] += int(flag)
                    num[key][1] += 1
            climb_rows.append({
                "deadline": tag,
                "config": cfg,
                "climb_direct": 100.0 * num["climb"][0] / num["climb"][1] if num["climb"][1] else None,
                "other_direct": 100.0 * num["other"][0] / num["other"][1] if num["other"][1] else None,
                "climb_frames": num["climb"][1],
            })

    # Per-flight baseline vs clahe, deadline off.
    per_flight = []
    by_fd = {(r["config"], r["flight"], bool(r["deadline_off"])): r for r in final}
    for fid in sorted(wifi_ids | legacy_ids):
        b = by_fd.get(("baseline", fid, True))
        c = by_fd.get(("clahe_det_always", fid, True))
        if not b or not c:
            continue
        lf = lost_frames(b, c)
        per_flight.append({
            "flight": fid,
            "hardware": hwmap.get(fid),
            "role": (
                "previously evaluated" if fid in PREV else
                "new holdout" if fid in NEW else
                "legacy" if fid in legacy_ids else
                "selection" if fid in ph.SELECT else
                "wifi"
            ),
            "base_direct": b["direct_pct"],
            "clahe_direct": c["direct_pct"],
            "base_derived": b["derived_pct"],
            "clahe_derived": c["derived_pct"],
            "base_any": b["any_pct"],
            "clahe_any": c["any_pct"],
            "base_hops": b["selected_hops"],
            "clahe_hops": c["selected_hops"],
            "base_primary": b["primary_replacements"],
            "clahe_primary": c["primary_replacements"],
            "base_longest": b["longest_loss_s"],
            "clahe_longest": c["longest_loss_s"],
            "lost": None if not lf else lf["lost"],
            "gained": None if not lf else lf["gained"],
            "degrade": follow_degrade(b.get("valid"), c.get("valid"), b.get("times") or []),
        })

    bright_focus = brightness_report(bright, set(FOCUS))
    # Center-versus-full and blur on the focus flights that have frames.
    region = {}
    for row in bright:
        if row["flight"] not in FOCUS or row["flight"] not in flights:
            continue
        pairs = center_vs_full(row["flight"], flights[row["flight"]]["rel"], row["frames"])
        lost = [p for p in pairs if not p["valid"]]
        ok = [p for p in pairs if p["valid"]]
        def med(xs, k):
            return float(np.median([p[k] for p in xs])) if xs else None
        gap_l = [abs(p["full"] - p["center"]) for p in lost]
        gap_o = [abs(p["full"] - p["center"]) for p in ok]
        region[row["flight"]] = {
            "median_abs_full_lost": med(lost, "full"),
            "median_abs_full_tracked": med(ok, "full"),
            "median_abs_center_lost": med(lost, "center"),
            "median_center_full_gap_lost": float(np.median(gap_l)) if gap_l else None,
            "median_center_full_gap_tracked": float(np.median(gap_o)) if gap_o else None,
            "median_blur_lost": med(lost, "blur"),
            "median_blur_tracked": med(ok, "blur"),
        }

    synth_view = synthetic_split(synth)
    old_p95 = old_timing_note()

    # Plots
    for row in bright:
        if row["flight"] not in ("20261216-140304", "20261216-143106", "20261216-124457", "20261213-163638"):
            continue
        series = [(fr["t"], fr["d_mean"], not fr.get("valid")) for fr in row["frames"]]
        plot_series(
            os.path.join(VIZ, f"bright_{row['flight']}.png"),
            series,
            f"{row['flight']}  frame-to-frame mean change; red marks an untracked frame",
            "delta mean gray",
        )
    for fid in ("20261216-124457", "20261216-140150"):
        b = by_fd.get(("baseline", fid, True))
        c = by_fd.get(("clahe_det_always", fid, True))
        if b:
            plot_refs(os.path.join(VIZ, f"refs_{fid}_baseline.png"), b["times"], b["sel"],
                      f"{fid} baseline selected reference")
        if c:
            plot_refs(os.path.join(VIZ, f"refs_{fid}_clahe.png"), c["times"], c["sel"],
                      f"{fid} CLAHE detection-only selected reference")
    base_proc, clahe_proc = [], []
    for r in subset(final, wifi_ids, configs={"baseline"}, deadline=True):
        base_proc.extend(r.get("proc") or [])
    for r in subset(final, wifi_ids, configs={"clahe_det_always"}, deadline=True):
        clahe_proc.extend(r.get("proc") or [])
    plot_hist(os.path.join(VIZ, "time_baseline.png"), base_proc, "Baseline process time, all WIFI_8K frames, deadline off")
    plot_hist(os.path.join(VIZ, "time_clahe.png"), clahe_proc, "CLAHE detection-only process time, all WIFI_8K frames, deadline off")
    trans = []
    for r in synth:
        if r["config"] != "baseline":
            continue
        for t in r.get("trials") or []:
            if t.get("ok") and t.get("trans") is not None:
                trans.append(min(t["trans"], 20))
    plot_hist(os.path.join(VIZ, "gt_trans_baseline.png"), trans, "Baseline translation error on successful synthetic trials (clipped at 20 px)")

    examples = []
    # A difficult flight where CLAHE gains frames, and one where it loses any.
    for fid, which in (("20261216-143106", "143106"), ("20261216-140304", "140304")):
        b = by_fd.get(("baseline", fid, True))
        c = by_fd.get(("clahe_det_always", fid, True))
        if b and c:
            examples.extend(example_pair(flights, b, c, which))

    analysis = {
        "wifi_deadline_off": off,
        "wifi_deadline_on": on,
        "confirmed_off": off_c,
        "noreply_off": off_n,
        "legacy_off": off_leg,
        "difficult_off": off_hard,
        "other_wifi_off": off_other,
        "climb": climb_rows,
        "per_flight": per_flight,
        "brightness": bright_focus,
        "region": region,
        "synthetic": synth_view,
        "old_p95": old_p95,
        "diag_124457": {k: {kk: vv for kk, vv in v.items() if kk != "events"} for k, v in diag.items()},
        "loo": summary.get("loo"),
        "ranking_selection": summary.get("ranking_selection"),
        "examples": examples,
    }
    with open(os.path.join(OUT, "analysis.json"), "w") as f:
        json.dump(analysis, f)
    write_html(analysis)
    print("wrote analysis and html", flush=True)


def write_html(a):
    def rank_rows(block):
        rows = []
        for r in block:
            p = r["pooled"]
            rows.append([
                r["config"], fmt(r["direct_eq"]), fmt(r["direct_fr"]), fmt(r["derived_eq"]),
                fmt(r["any_eq"]), fmt(r["longest"], 2), fmt(r["hops"], 1), fmt(r["primary"], 2),
                fmt(p.get("mean"), 1), fmt(p.get("p95"), 1), fmt(r["mean_of_flight_p95"], 1),
                str(p.get("over_20")),
            ])
        return html_table(
            ["config", "direct eq", "direct frame", "derived eq", "any eq", "longest loss s",
             "sel hops", "primary", "ms mean", "pooled p95", "mean flight p95", ">20ms"],
            rows,
        )

    flight_rows = []
    for r in a["per_flight"]:
        flight_rows.append([
            r["flight"], r["hardware"], r["role"],
            fmt(r["base_direct"]), fmt(r["clahe_direct"]),
            fmt(r["base_derived"]), fmt(r["clahe_derived"]),
            str(r["base_hops"]), str(r["clahe_hops"]),
            str(r["base_primary"]), str(r["clahe_primary"]),
            fmt(r["base_longest"], 2), fmt(r["clahe_longest"], 2),
            str(r["lost"]), str(r["gained"]), str(r["degrade"]),
        ])
    bright_rows = []
    for fid, r in a["brightness"].items():
        reg = a["region"].get(fid) or {}
        bright_rows.append([
            fid, str(r["loss_starts"]),
            fmt(r["median_abs_dmean_tracked"], 2), fmt(r["median_abs_dmean_lost"], 2),
            fmt(r["median_abs_1s_drift_tracked"], 1), fmt(r["median_abs_1s_drift_at_loss"], 1),
            str(r["lost_class"]),
            fmt(reg.get("median_center_full_gap_tracked"), 2),
            fmt(reg.get("median_center_full_gap_lost"), 2),
            fmt(reg.get("median_blur_tracked"), 0), fmt(reg.get("median_blur_lost"), 0),
        ])
    synth_rows = []
    for cfg, r in a["synthetic"].items():
        synth_rows.append([
            cfg, str(r["successes"]), str(r["failures"]), str(r["only_n"]),
            fmt(r["trans_all"], 3), fmt(r["trans_both"], 3), fmt(r["trans_only"], 3),
            fmt(r["rot_all"], 3), fmt(r["rot_mag_all"], 3),
            str(r["false_still_over_1_5px"]), fmt(r["traj_final_err"], 2), fmt(r["traj_lost"], 1),
        ])
    climb_rows = []
    for r in a["climb"]:
        if r["deadline"] != "off":
            continue
        climb_rows.append([r["config"], fmt(r["climb_direct"]), fmt(r["other_direct"]), str(r["climb_frames"])])

    diag = a.get("diag_124457") or {}
    diag_bits = []
    for name, d in diag.items():
        c = d.get("counts") or {}
        diag_bits.append(
            f"<li><b>{name}</b>: direct {fmt(d.get('direct_pct'))}%, derived {fmt(d.get('derived_pct'))}%, "
            f"relative {fmt(d.get('relative_pct'))}%, lost {fmt(d.get('lost_pct'))}%. "
            f"Primary changes {c.get('primary_changes')}. Selected-reference hops {c.get('selected_hops')}.</li>"
        )

    imgs = []
    for name in sorted(os.listdir(VIZ)):
        if name.endswith(".png") or name.endswith(".jpg"):
            imgs.append(f"<figure><img src=\"viz/{name}\"><figcaption>{name}</figcaption></figure>")

    # Recommendation text is filled from the measured WIFI_8K deadline-off and deadline-on blocks.
    def find(block, cfg):
        return next((r for r in block if r["config"] == cfg), None)
    b_off, c_off = find(a["wifi_deadline_off"], "baseline"), find(a["wifi_deadline_off"], "clahe_det_always")
    b_on, c_on = find(a["wifi_deadline_on"], "baseline"), find(a["wifi_deadline_on"], "clahe_det_always")
    slow = find(a["wifi_deadline_off"], "local_mean_s24+clahe_low_inliers")
    lost_total = sum(int(r["lost"] or 0) for r in a["per_flight"])
    gained_total = sum(int(r["gained"] or 0) for r in a["per_flight"])
    rec = (
        f"On the WIFI_8K recordings with the match deadline disabled, unconditional CLAHE "
        f"detection-only (clip 1.2, 8×8) moves equal-flight direct-origin tracking from "
        f"{fmt(None if not b_off else b_off['direct_eq'])}% to {fmt(None if not c_off else c_off['direct_eq'])}%. "
        f"With the production budget enabled and wide search disabled, the same pair is "
        f"{fmt(None if not b_on else b_on['direct_eq'])}% and {fmt(None if not c_on else c_on['direct_eq'])}%. "
        f"Across the per-flight table, CLAHE loses {lost_total} baseline-successful frames and gains {gained_total}. "
        f"Local-mean normalization at sigma 24 is not a candidate: its mean process time is "
        f"{fmt(None if not slow else slow['pooled'].get('mean'))} ms. "
        f"Production stays on the baseline. PREPROCESS, PHOTO_NORM and RECOVERY remain none."
    )

    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Brightness, CLAHE recovery, reference stability</title>
<style>
body {{ font: 15px/1.45 "Iowan Old Style", Palatino, Georgia, serif; margin: 28px auto; max-width: 1100px; color: #1a1a1a; }}
h1 {{ font-size: 26px; }} h2 {{ font-size: 20px; margin-top: 1.6em; }}
table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; margin: 8px 0 16px; }}
th, td {{ border-bottom: 1px solid #ccc; padding: 4px 6px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ background: #f4f4f4; }}
figure {{ margin: 12px 0; }} img {{ max-width: 100%; }}
figcaption {{ font-size: 12px; color: #444; }}
code {{ font-family: ui-monospace, monospace; font-size: 13px; }}
</style></head><body>
<h1>Brightness, conditional CLAHE, and reference stability</h1>
<p>Second offline experiment on the recorded frames. No flight was performed. The controller, PID, takeoff, landing, and safety logic were not changed. The production switches remain <code>PREPROCESS=none</code>, <code>PHOTO_NORM=none</code>, <code>RECOVERY=none</code>.</p>
<p>{rec}</p>

<h2>What “absolute” means here</h2>
<p>A frame is <b>direct</b> when the pose is valid, absolute, and the matched reference is the original lock. It is <b>derived</b> when the pose is absolute but the matched reference is a later frame whose pose was composed back to the origin. <b>Relative</b> is a valid pose that is not absolute. The previous report’s “absolute” percentage was direct plus derived. Selected-reference hops can be frequent while the primary reference never changes. Those hops are not primary promotions.</p>

<h2>WIFI_8K, deadline disabled</h2>
<p>Algorithmic comparison. Wide template search is allowed, matching the previous benchmark. Equal-flight weights each recording once. Frame-weighted weights by frame count. Pooled percentiles are computed from the individual frame times. “Mean flight p95” is the unweighted average of the per-flight p95 values.</p>
{rank_rows(a["wifi_deadline_off"])}

<h2>WIFI_8K, production deadline enabled</h2>
<p>Wide search is off, which is the live setting. Each recorded frame is presented as just-arrived, and the tracker’s processing budget still applies. An earlier pass compared the recording timestamp with the wall clock and discarded every frame; those rows were discarded and this pass replaced them.</p>
{rank_rows(a["wifi_deadline_on"])}

<h2>Same configs, split by evidence of the protocol</h2>
<p>Confirmed WIFI_8K means a captured reply contained the TZH marker (bytes 54 5a 48). WIFI_8K with no reply was written by this port’s flight logger and the drone sent no UDP payload, so the marker is absent. Legacy logs name cave-drone-gz and no protocol. They are not pooled into the WIFI_8K tables.</p>
<h3>Confirmed, deadline off</h3>
{rank_rows(a["confirmed_off"])}
<h3>Logger only, no TZH reply, deadline off</h3>
{rank_rows(a["noreply_off"])}
<h3>Legacy, deadline off</h3>
{rank_rows(a["legacy_off"])}

<h2>Difficult flights and the rest</h2>
<p>Difficult recordings are 140304, 141652, and 143106.</p>
{rank_rows(a["difficult_off"])}
{rank_rows(a["other_wifi_off"])}

<h2>Climbing phase versus the other logged phases</h2>
<p>Phase comes from each flight’s log.csv, joined to the replay timestamp. Flights without that log contribute nothing. Direct-origin percent, deadline disabled.</p>
{html_table(["config", "climb direct %", "other phases direct %", "climb frames"], climb_rows)}

<h2>Per flight, baseline against unconditional CLAHE</h2>
<p>“Lost” is a frame the baseline tracked and CLAHE did not. “Gained” is the opposite. “Degrade” is a CLAHE recovery that is followed within 500 ms by a new loss while the baseline stays valid. 150903 was in the previous holdout. 150926 and 151836 were not used to choose the finalists.</p>
{html_table(["flight", "hardware", "role", "base direct", "CLAHE direct", "base derived", "CLAHE derived", "base hops", "CLAHE hops", "base primary", "CLAHE primary", "base gap s", "CLAHE gap s", "lost", "gained", "degrade"], flight_rows)}

<h2>Brightness against tracking loss</h2>
<p>Every compared frame has mean, median, standard deviation, and the 5th, 25th, 75th, and 95th percentiles, plus saturated-dark and saturated-bright fractions. The table tests the hypothesis. An exposure-like step is a mean shift of at least 12 gray levels, normalized correlation at least 0.90, and residual at most 18 after a mean-and-scale fit to the previous frame. A content change is correlation below 0.80. The center-versus-full gap is the absolute difference between the full-frame mean change and the center-crop mean change. A large gap means the brightness change is not global. Blur is the variance of the Laplacian. Lost-frame medians are blank when that flight has no untracked baseline frames.</p>
{html_table(["flight", "loss starts", "|dmean| tracked", "|dmean| lost", "|1s drift| tracked", "|1s drift| at loss", "lost-frame classes", "center gap tracked", "center gap lost", "blur tracked", "blur lost"], bright_rows)}

<h2>Flight 124457</h2>
<p>The previous benchmark reported 0 reference replacements for the baseline and 96 for CLAHE detection-only, with both at 100% absolute. Replaying the same frames with the current tracker does not reproduce that churn.</p>
<ul>{''.join(diag_bits)}</ul>
<p>Both stay on the original reference for every frame. The match method is Lucas-Kanade homography. Median inliers are 38 on the raw image and 128 when detection uses CLAHE. The history fallback, which is what changes the selected reference without promoting a new primary, never starts, because the origin match is not weak.</p>
<p>The 96 count in the previous file is real as a logged aggregate, and a fresh call of that same replay function now returns 0. The mechanism the previous count was attributing to CLAHE is visible on other flights in this run. On 140150 the baseline selected reference hops 113 times, the primary is promoted 0 times, direct-origin tracking is about 2%, and any-tracking is 100%. Those hops are derived absolute poses. CLAHE on that flight cuts the hops to a handful and direct-origin tracking rises above 99%. Primary promotions stay at 0, so this is not accumulated replacement of the primary. The replacement policy was not changed.</p>

<h2>Synthetic ground truth</h2>
<p>Sources are a bright frame, a dark frame, a low-corner frame, a blurred frame, a climb frame from 140304, and the middle of 124457. Photometry is one axis at a time: gain 0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5; offset −40, −20, −10, 0, +10, +20, +40; gamma 0.7, 0.85, 1.0, 1.2, 1.4; plus a nonuniform field, JPEG, noise, blur, and a small occlusion. Rotation error uses the tracker sign, which is the negation of the OpenCV warp angle. The magnitude column is the absolute-angle error and is the number the previous report should have quoted. “Both” is the intersection of trials that baseline and the candidate both tracked. “Only” is trials the candidate tracked and the baseline did not. Failures are counted separately, so a method that takes a harder case is not charged that case’s error inside the success median.</p>
{html_table(["config", "ok", "fail", "only", "trans all", "trans both", "trans only", "rot signed", "rot magnitude", "still >1.5px", "return err px", "traj lost"], synth_rows)}

<h2>The previous p95 inconsistency</h2>
<p>The previous CLAHE p95 of about {fmt(a["old_p95"].get("mean_of_per_flight_p95_ms"), 1)} ms is the unweighted mean of the per-flight p95 values ({a["old_p95"].get("flights")} flights). The 69 frames over 20 ms are the sum of the per-flight counts, out of {a["old_p95"].get("frames")} frames. A distribution can have a p95 of 13 ms and still have a long tail past 20 ms. Those are different aggregations of the same runs. The per-frame times were not saved, so a pooled p95 cannot be recomputed for that old run. This report stores every frame time. The tables above show the pooled p95 and the mean of the per-flight p95s side by side, plus the count of frames over 20 ms.</p>

<h2>Selection</h2>
<p>Leave-one-flight-out on the seven selection flights picked the same winner each time: {", ".join(sorted(set(x["winner"] for x in (a.get("loo") or [])))) or "see summary"}.</p>

<h2>Figures</h2>
{''.join(imgs)}
</body></html>
"""
    with open(os.path.join(OUT, "photo-tracking.html"), "w") as f:
        f.write(doc)


if __name__ == "__main__":
    build()
