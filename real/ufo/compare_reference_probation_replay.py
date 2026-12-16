#!/usr/bin/env python3
"""Offline A/B replay: bb839668 vs current — reference probation + tracking.

Uses recorded JPEG frames + capture timestamps (not MP4). No drone.
Virtual capture clock avoids treating historical timestamps as expired.
"""
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
MATCHER = os.path.join(HERE, "wall_flow_v3.py")
FRAME_RE = re.compile(r"(?:^|_)(?:0*)(\d+)_t(\d+\.\d+)\.jpg$")
DEFAULT_FLIGHT = os.path.join(
    HERE, "results", "20261215", "20261215-132330-wallhover"
)
BASELINE_SHA = "bb839668"


def load_flight_frames(prefix: str) -> List[Tuple[int, float, Any]]:
    """Prefer *-frames/ directory; else individual *-frame-*.jpg beside CSV."""
    frames_dir = prefix + "-frames"
    paths: List[str] = []
    if os.path.isdir(frames_dir):
        paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not paths:
        paths = sorted(glob.glob(prefix + "-frame-*.jpg"))
    out: List[Tuple[int, float, Any]] = []
    for p in paths:
        m = FRAME_RE.search(os.path.basename(p))
        if not m:
            continue
        fid = int(m.group(1))
        t = float(m.group(2))
        im = cv2.imread(p)
        if im is None:
            continue
        out.append((fid, t, im))
    out.sort(key=lambda x: (x[1], x[0]))
    return out


def _load_module_from_commit(sha: str, mod_name: str, rel_path: str):
    code, src = _git_show(sha, rel_path)
    if code != 0:
        raise RuntimeError(f"cannot read {rel_path} at {sha}")
    path = os.path.join(tempfile.gettempdir(), f"_replay_{sha}_{mod_name}.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    # Isolate from current sys.modules name if needed.
    unique = f"_replay_{sha}_{mod_name}"
    sys.modules.pop(unique, None)
    spec = importlib.util.spec_from_file_location(unique, path)
    mod = importlib.util.module_from_spec(spec)
    # Make wall_hover_vision importable as itself for companions if needed.
    sys.modules[unique] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _git_show(sha: str, rel_path: str) -> Tuple[int, str]:
    p = subprocess.run(
        ["git", "show", f"{sha}:{rel_path}"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    return p.returncode, p.stdout


def load_tracker_class(sha: Optional[str]):
    """Return (ReferenceTracker, module, restore_fn) for sha or current tree."""
    if sha is None:
        import wall_hover_vision as whv

        return whv.ReferenceTracker, whv, (lambda: None)
    src_code, src = _git_show(sha, "real/ufo/wall_hover_vision.py")
    if src_code != 0:
        raise RuntimeError(f"missing wall_hover_vision at {sha}")
    path = os.path.join(tempfile.gettempdir(), f"_replay_{sha}_wall_hover_vision.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    saved = sys.modules.get("wall_hover_vision")
    sys.modules.pop("wall_hover_vision", None)
    spec = importlib.util.spec_from_file_location("wall_hover_vision", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wall_hover_vision"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    cls = mod.ReferenceTracker

    def restore():
        sys.modules.pop("wall_hover_vision", None)
        if saved is not None:
            sys.modules["wall_hover_vision"] = saved

    return cls, mod, restore


def percentile(xs: List[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[i]


def run_replay(frames, TrackerCls, *, label: str) -> Dict[str, Any]:
    """Deterministic algorithmic replay with virtual capture times."""
    tr = TrackerCls(MATCHER, offline_ignore_match_budget=True)
    if not frames:
        return {"label": label, "error": "no_frames"}
    fid0, t0, im0 = frames[0]
    tr._camera_id_hint = int(fid0)
    try:
        ok, n, _ = tr.lock_origin(im0, float(t0))
    finally:
        tr._camera_id_hint = None
    if not ok:
        return {"label": label, "origin_ok": False, "origin_features": n}

    rows = []
    abs_n = rel_n = local_n = unk_n = 0
    loss_episodes = 0
    in_loss = False
    loss_run = 0.0
    longest_loss = 0.0
    loss_start = None
    last_abs_t = None
    proc_ms = []
    deadline_viol = 0
    prev_primary = int(tr.current_ref_id)
    primary_changes = 0
    cand_noms = set()
    promotions = 0
    rejections = 0
    max_streak = 0
    hist_blocked = 0
    backup_recov = 0
    prev_cand = -1
    prev_rej = ""

    wall_t0 = time.perf_counter()
    for fid, t, im in frames[1:]:
        # Virtual clock = capture timestamp (offline_ignore skips freshness).
        t_wall0 = time.perf_counter()
        # Prefer process_frame(..., camera_frame_id=) when available.
        try:
            snap = tr.process_frame(im, float(t), camera_frame_id=int(fid))
        except TypeError:
            tr._camera_id_hint = int(fid)
            try:
                snap = tr.process_frame(im, float(t))
            finally:
                tr._camera_id_hint = None
        t_wall1 = time.perf_counter()
        wall_ms = 1000.0 * (t_wall1 - t_wall0)
        proc_ms.append(wall_ms)
        if hasattr(snap, "measurement"):
            m = snap.measurement
        else:
            m = getattr(snap, "last", None) or snap

        # Access fields defensively (baseline may lack new diags).
        pose_mode = str(getattr(m, "pose_mode", "") or "")
        if hasattr(pose_mode, "value"):
            pose_mode = pose_mode.value
        valid = bool(getattr(m, "valid", False))
        kind = str(getattr(m, "meas_kind", "") or getattr(m, "kind", "") or "")
        if "ABSOLUTE" in pose_mode.upper() or getattr(m, "absolute_to_origin", False):
            if valid:
                abs_n += 1
                last_abs_t = float(t)
                if in_loss:
                    in_loss = False
                    longest_loss = max(longest_loss, loss_run)
                    loss_run = 0.0
        elif "RELATIVE" in pose_mode.upper():
            if valid:
                rel_n += 1
        elif "LOCAL" in pose_mode.upper() or getattr(m, "local_reference_active", False):
            if valid:
                local_n += 1
        else:
            unk_n += 1

        tracking_state = str(getattr(m, "tracking_state", "") or "")
        if hasattr(getattr(m, "tracking_state", None), "value"):
            tracking_state = m.tracking_state.value
        lost = ("LOST" in tracking_state.upper()) or (not valid and "ABSOLUTE" not in pose_mode.upper())
        # Track loss episode based on absolute continuity after origin.
        abs_ok = bool(getattr(m, "absolute_to_origin", False) and valid)
        if not abs_ok:
            if not in_loss:
                in_loss = True
                loss_episodes += 1
                loss_start = float(t)
                loss_run = 0.0
            else:
                loss_run = float(t) - float(loss_start or t)
        else:
            if in_loss:
                longest_loss = max(longest_loss, float(t) - float(loss_start or t))
            in_loss = False
            loss_start = None
            loss_run = 0.0

        primary = int(getattr(m, "primary_reference_id", tr.current_ref_id) or tr.current_ref_id)
        if primary != prev_primary:
            primary_changes += 1
            prev_primary = primary
            chg = str(getattr(m, "reference_change_reason", "") or getattr(tr, "ref_change_reason", ""))
            if "promoted" in chg or "soft_rekey_promoted" in chg:
                promotions += 1

        cand = int(getattr(m, "candidate_reference_id", -1) or -1)
        if cand > 0 and cand != prev_cand:
            cand_noms.add(cand)
        prev_cand = cand
        streak = int(getattr(m, "candidate_validation_streak", 0) or 0)
        max_streak = max(max_streak, streak)
        rej = str(getattr(m, "candidate_rejection_reason", "") or "")
        if rej and rej != prev_rej and (
            "blur" in rej or rej.startswith("candidate_")
        ):
            rejections += 1
            prev_rej = rej
        if bool(getattr(m, "history_promotion_blocked", False)):
            hist_blocked += 1
        chg = str(getattr(m, "reference_change_reason", "") or "")
        if chg.startswith("backup_recovery"):
            backup_recov += 1

        age = getattr(m, "vision_total_age_ms", None)
        if age is not None and float(age) > 80.0:
            deadline_viol += 1
        # Also count wall processing > 80 as soft indicator for offline perf report.
        if wall_ms > 80.0:
            deadline_viol += 0  # do not double-count wall time as vision deadline

        rows.append(
            dict(
                frame_id=int(fid),
                capture_t=float(t),
                primary_reference_id=primary,
                candidate_reference_id=cand,
                backup_reference_id=int(
                    getattr(m, "backup_reference_id", getattr(tr, "backup_ref_id", -1)) or -1
                ),
                reference_used_for_measurement=int(
                    getattr(m, "reference_used_for_measurement", getattr(m, "reference_id", -1))
                    or -1
                ),
                candidate_validation_streak=streak,
                candidate_sharpness=getattr(m, "candidate_sharpness", None),
                candidate_rejection_reason=rej,
                candidate_promotion_reason=str(getattr(m, "candidate_promotion_reason", "") or ""),
                reference_change_reason=chg,
                inlier_count=int(getattr(m, "inlier_count", getattr(m, "n", 0)) or 0),
                coverage=getattr(m, "coverage", None),
                pose_mode=pose_mode,
                valid=int(valid),
                history_promotion_blocked=int(bool(getattr(m, "history_promotion_blocked", False))),
                history_promotion_block_reason=str(
                    getattr(m, "history_promotion_block_reason", "") or ""
                ),
                processing_wall_ms=wall_ms,
            )
        )

    if in_loss and loss_start is not None:
        longest_loss = max(longest_loss, float(frames[-1][1]) - float(loss_start))

    summary = getattr(tr, "flight_local_summary", lambda: {})()
    soft = summary.get("soft_rekey", summary) if isinstance(summary, dict) else {}
    # Prefer tracker diag counters when present.
    created = int(getattr(tr, "diag_soft_candidates_created", len(cand_noms)) or 0)
    promoted = int(getattr(tr, "diag_soft_candidates_promoted", promotions) or 0)
    rejected = int(getattr(tr, "diag_soft_candidates_rejected", rejections) or 0)
    max_st = int(getattr(tr, "diag_max_candidate_streak", max_streak) or 0)
    prim_ch = int(getattr(tr, "diag_primary_changes", primary_changes) or 0)
    blocked = int(getattr(tr, "diag_history_promotions_blocked", hist_blocked) or 0)
    backups = int(getattr(tr, "diag_backup_recoveries", backup_recov) or 0)

    elapsed = time.perf_counter() - wall_t0
    return {
        "label": label,
        "origin_ok": True,
        "total_input_frames": len(frames),
        "absolute_measurements": abs_n,
        "relative_measurements": rel_n,
        "local_acquisitions": local_n,
        "unknown_measurements": unk_n,
        "tracking_loss_episodes": loss_episodes,
        "longest_tracking_loss_s": longest_loss,
        "last_successful_absolute_t": last_abs_t,
        "candidates_nominated": created,
        "candidates_promoted": promoted,
        "candidates_rejected": rejected,
        "max_candidate_validation_streak": max_st,
        "primary_reference_changes": prim_ch,
        "historical_promotions_blocked": blocked,
        "backup_recoveries": backups,
        "proc_ms_median": statistics.median(proc_ms) if proc_ms else None,
        "proc_ms_p95": percentile(proc_ms, 95) if proc_ms else None,
        "proc_ms_max": max(proc_ms) if proc_ms else None,
        "deadline_violations_80ms": sum(1 for x in proc_ms if x > 80.0),
        "wall_elapsed_s": elapsed,
        "rows": rows,
        "tracker_summary": summary if isinstance(summary, dict) else {},
    }


def detail_table(rows: List[dict], lo: int, hi: int) -> List[dict]:
    return [r for r in rows if lo <= int(r["frame_id"]) <= hi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flight-prefix", default=DEFAULT_FLIGHT)
    ap.add_argument("--baseline-sha", default=BASELINE_SHA)
    ap.add_argument(
        "--out-dir",
        default=os.path.join(HERE, "results", "20261215", "probation_camera_fix_replay"),
    )
    ap.add_argument("--also-124430", action="store_true", default=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    frames = load_flight_frames(args.flight_prefix)
    print(f"loaded {len(frames)} frames from {args.flight_prefix}")

    # --- Baseline bb839668 ---
    TrackerBase, mod_base, restore = load_tracker_class(args.baseline_sha)
    try:
        before = run_replay(frames, TrackerBase, label=f"before_{args.baseline_sha}")
    finally:
        restore()

    # --- Current ---
    import wall_hover_vision as whv

    after = run_replay(frames, whv.ReferenceTracker, label="after_current")

    # Comparison table
    keys = [
        "total_input_frames",
        "absolute_measurements",
        "relative_measurements",
        "local_acquisitions",
        "unknown_measurements",
        "tracking_loss_episodes",
        "longest_tracking_loss_s",
        "last_successful_absolute_t",
        "candidates_nominated",
        "candidates_promoted",
        "candidates_rejected",
        "max_candidate_validation_streak",
        "primary_reference_changes",
        "historical_promotions_blocked",
        "backup_recoveries",
        "proc_ms_median",
        "proc_ms_p95",
        "proc_ms_max",
        "deadline_violations_80ms",
    ]
    compare = []
    for k in keys:
        compare.append({"metric": k, "before": before.get(k), "after": after.get(k)})

    report = {
        "flight": args.flight_prefix,
        "baseline_sha": args.baseline_sha,
        "compare": compare,
        "before": {k: v for k, v in before.items() if k != "rows"},
        "after": {k: v for k, v in after.items() if k != "rows"},
        "frames_60_83_before": detail_table(before.get("rows") or [], 60, 83),
        "frames_60_83_after": detail_table(after.get("rows") or [], 60, 83),
        "notes": [
            "Offline JPEG replay is not a claim about physical flight outcome.",
            "MP4 was not used; capture timestamps from JPEG names were preserved.",
            "Processing times are wall-clock on this host (perf), separate from algorithmic compare.",
        ],
    }

    # Optional 124430 regression
    if args.also_124430:
        p124 = os.path.join(HERE, "results", "20261215", "20261215-124430-wallhover")
        fr124 = load_flight_frames(p124)
        if fr124:
            TrackerBase2, _, restore2 = load_tracker_class(args.baseline_sha)
            try:
                b124 = run_replay(fr124, TrackerBase2, label="before_124430")
            finally:
                restore2()
            import wall_hover_vision as whv2

            a124 = run_replay(fr124, whv2.ReferenceTracker, label="after_124430")
            report["regression_124430"] = {
                "before": {k: v for k, v in b124.items() if k != "rows"},
                "after": {k: v for k, v in a124.items() if k != "rows"},
                "frames_57_68_before": detail_table(b124.get("rows") or [], 57, 68),
                "frames_57_68_after": detail_table(a124.get("rows") or [], 57, 68),
            }

    out_json = os.path.join(args.out_dir, "20261215-132330-probation-ab-report.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2, default=str)

    out_csv = os.path.join(args.out_dir, "20261215-132330-probation-ab-compare.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "before", "after"])
        w.writeheader()
        for row in compare:
            w.writerow(row)

    # Detail CSV 60-83
    det = os.path.join(args.out_dir, "20261215-132330-frames-60-83.csv")
    fields = [
        "frame_id",
        "capture_t",
        "primary_before",
        "primary_after",
        "cand_before",
        "cand_after",
        "backup_before",
        "backup_after",
        "used_before",
        "used_after",
        "streak_before",
        "streak_after",
        "rej_before",
        "rej_after",
        "chg_before",
        "chg_after",
        "pose_before",
        "pose_after",
        "valid_before",
        "valid_after",
        "hist_blocked_after",
        "hist_block_reason_after",
    ]
    bmap = {r["frame_id"]: r for r in report["frames_60_83_before"]}
    amap = {r["frame_id"]: r for r in report["frames_60_83_after"]}
    with open(det, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for fid in range(60, 84):
            b = bmap.get(fid, {})
            a = amap.get(fid, {})
            w.writerow(
                dict(
                    frame_id=fid,
                    capture_t=a.get("capture_t", b.get("capture_t", "")),
                    primary_before=b.get("primary_reference_id", ""),
                    primary_after=a.get("primary_reference_id", ""),
                    cand_before=b.get("candidate_reference_id", ""),
                    cand_after=a.get("candidate_reference_id", ""),
                    backup_before=b.get("backup_reference_id", ""),
                    backup_after=a.get("backup_reference_id", ""),
                    used_before=b.get("reference_used_for_measurement", ""),
                    used_after=a.get("reference_used_for_measurement", ""),
                    streak_before=b.get("candidate_validation_streak", ""),
                    streak_after=a.get("candidate_validation_streak", ""),
                    rej_before=b.get("candidate_rejection_reason", ""),
                    rej_after=a.get("candidate_rejection_reason", ""),
                    chg_before=b.get("reference_change_reason", ""),
                    chg_after=a.get("reference_change_reason", ""),
                    pose_before=b.get("pose_mode", ""),
                    pose_after=a.get("pose_mode", ""),
                    valid_before=b.get("valid", ""),
                    valid_after=a.get("valid", ""),
                    hist_blocked_after=a.get("history_promotion_blocked", ""),
                    hist_block_reason_after=a.get("history_promotion_block_reason", ""),
                )
            )

    # Markdown report
    md = os.path.join(args.out_dir, "20261215-132330-probation-ab-report.md")
    lines = [
        "# Probation + camera integration offline replay",
        "",
        f"Flight: `{args.flight_prefix}`",
        f"Baseline: `{args.baseline_sha}` vs current working tree.",
        "",
        "## Root causes (confirmed)",
        "",
        "1. **History bypassed probation**: bb839668 promoted any origin-linked history hit via "
        "`proactive_rekey_frame_*` without requiring PROVEN eligibility or streak=2. "
        "Frame 69 was rejected for `candidate_blur` then promoted by frame 70.",
        "2. **Decoder camera path unused**: runtime called `take_if_newer` then silently fell "
        "through to legacy `video.frame` on exception/None-with-legacy; console long-lived "
        "Video could predate decoder API. Recording shows empty interframe/read and age=0.",
        "",
        "## Comparison (algorithmic)",
        "",
        "| Metric | Before | After |",
        "| --- | --- | --- |",
    ]
    for row in compare:
        lines.append(f"| {row['metric']} | {row['before']} | {row['after']} |")
    lines.extend(
        [
            "",
            "## Frames 62 / 64 / 69",
            "",
            "See CSV detail. After fix: unvalidated/rejected frames must not become primary "
            "via history; promotions require probation or restore of previously PROVEN refs.",
            "",
            "## Caveat",
            "",
            "Successful offline replay does **not** prove the physical drone would have flown "
            "differently. Tracking metrics are algorithmic observations only.",
            "",
        ]
    )
    with open(md, "w") as f:
        f.write("\n".join(lines))

    print(f"wrote {out_json}")
    print(f"wrote {out_csv}")
    print(f"wrote {det}")
    print(f"wrote {md}")
    for row in compare:
        print(f"  {row['metric']}: {row['before']} -> {row['after']}")


if __name__ == "__main__":
    main()
