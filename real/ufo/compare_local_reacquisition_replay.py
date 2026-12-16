#!/usr/bin/env python3
"""Offline A/B replay: LOCAL reacquisition + STOP_CLIMB Y-lock (no drone).

Uses recorded JPEG frames + capture timestamps from 20261215-140130-wallhover.
Time-dependent decisions use capture/replay clocks, not wall-clock processing speed.
"""
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
MATCHER = os.path.join(HERE, "wall_flow_v3.py")
FRAME_RE = re.compile(r"(?:^|[_-])(?:0*)(\d+)_t(\d+\.\d+)\.jpg$")
DEFAULT_FLIGHT = os.path.join(HERE, "results", "20261215", "20261215-140130-wallhover")
BASELINE_SHA = "0e11a4b7"
FOCUS_LO = 220
FOCUS_HI = 260


def load_flight_frames(prefix: str) -> List[Tuple[int, float, Any]]:
    frames_dir = prefix + "-frames"
    paths: List[str] = []
    if os.path.isdir(frames_dir):
        paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not paths:
        paths = sorted(glob.glob(prefix + "-frame-*.jpg"))
    out: List[Tuple[int, float, Any]] = []
    for p in paths:
        m = FRAME_RE.search(os.path.basename(p))
        if m is None:
            continue
        fid = int(m.group(1))
        t = float(m.group(2))
        im = cv2.imread(p)
        if im is None:
            continue
        out.append((fid, t, im))
    out.sort(key=lambda x: (x[1], x[0]))
    return out


def _git_show(sha: str, rel_path: str) -> Tuple[int, str]:
    p = subprocess.run(
        ["git", "show", f"{sha}:{rel_path}"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    return p.returncode, p.stdout


def _load_module_from_commit(sha: str, mod_name: str, rel_path: str):
    code, src = _git_show(sha, rel_path)
    if code != 0:
        raise RuntimeError(f"cannot read {rel_path} at {sha}")
    path = os.path.join(tempfile.gettempdir(), f"_reacq2_{sha}_{mod_name}.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    unique = f"_reacq2_{sha}_{mod_name}"
    sys.modules.pop(unique, None)
    spec = importlib.util.spec_from_file_location(unique, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _row(m, fid: int, t: float, wall_ms: float, tr) -> Dict[str, Any]:
    mode = getattr(m.pose_mode, "value", str(m.pose_mode))
    cand_log = list(getattr(m, "candidate_log", None) or [])
    budget_skips = sum(1 for c in cand_log if str(c.get("decision", "")) == "skipped_budget")
    genuine_fail = 0
    if (
        str(getattr(m, "local_rejection_reason", "") or "").startswith("local_track_fail_")
        and int(getattr(m, "match_attempts", 0) or 0) > 0
    ):
        genuine_fail = 1
    return {
        "frame_id": fid,
        "capture_t": t,
        "pose_mode": mode,
        "valid": int(bool(getattr(m, "valid", False))),
        "local_reference_id": int(getattr(m, "local_reference_id", -1) or -1),
        "local_tracking_state": str(getattr(m, "local_tracking_state", "") or ""),
        "local_acquisition_state": str(getattr(m, "local_acquisition_state", "") or ""),
        "local_consecutive_failures": int(getattr(m, "local_consecutive_failures", 0) or 0),
        "inlier_count": int(getattr(m, "inlier_count", 0) or 0),
        "x": float(getattr(m, "x", 0.0) or 0.0),
        "y": float(getattr(m, "y", 0.0) or 0.0),
        "s": float(getattr(m, "s", 1.0) or 1.0),
        "local_candidate_frame_id": int(getattr(m, "local_candidate_frame_id", -1) or -1),
        "local_validation_streak": int(getattr(m, "local_validation_streak", 0) or 0),
        "local_rejection_reason": str(getattr(m, "local_rejection_reason", "") or ""),
        "local_replacement_block_reason": str(
            getattr(m, "local_replacement_block_reason", "") or ""
        ),
        "local_replacement_linked_to_previous": int(
            bool(getattr(m, "local_replacement_linked_to_previous", False))
        ),
        "local_coordinate_reset": int(bool(getattr(m, "local_coordinate_reset", False))),
        "local_reset_cooldown_remaining_ms": getattr(
            m, "local_reset_cooldown_remaining_ms", None
        ),
        "absolute_watchdog_remaining_ms": getattr(m, "absolute_watchdog_remaining_ms", None),
        "local_reacquisition_started": int(bool(getattr(m, "local_reacquisition_started", False))),
        "budget_skips_in_log": budget_skips,
        "genuine_local_fail": genuine_fail,
        "match_attempts": int(getattr(m, "match_attempts", 0) or 0),
        "wall_proc_ms": round(wall_ms, 2),
        "reason": str(getattr(m, "reason", "") or ""),
        "local_pose_anchor_tx": float(getattr(getattr(tr, "local_pose_to_anchor", None), "tx", 0.0) or 0.0),
    }


def replay_vision(tracker_cls, frames: List[Tuple[int, float, Any]]) -> List[Dict[str, Any]]:
    tr = tracker_cls(MATCHER, offline_ignore_match_budget=True)
    rows: List[Dict[str, Any]] = []
    locked = False
    for fid, t, im in frames[:8]:
        tr._camera_id_hint = fid
        ok, _, _ = tr.lock_origin(im, t)
        if ok:
            locked = True
            break
    if not locked:
        raise RuntimeError("lock_origin failed")
    for fid, t, im in frames:
        tr._camera_id_hint = fid
        t0 = time.perf_counter()
        snap = tr.process_frame(im, float(t), camera_frame_id=fid)
        wall_ms = 1000.0 * (time.perf_counter() - t0)
        rows.append(_row(snap.measurement, fid, t, wall_ms, tr))
    return rows


def summarize(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    events = []
    for r in rows:
        st = r.get("local_tracking_state", "")
        reason = r.get("reason", "")
        if "ACQUIRED" in str(r.get("local_acquisition_state", "")) or reason.startswith(
            "local_reference"
        ):
            events.append({"t": r["capture_t"], "fid": r["frame_id"], "kind": "local_activate", **{k: r[k] for k in ("local_reference_id", "local_replacement_linked_to_previous", "local_coordinate_reset", "local_replacement_block_reason") if k in r}})
        if "local_lost" in str(r.get("local_rejection_reason", "")) or st in (
            "LOCAL_LOST",
            "LOCAL_REACQUIRING",
        ):
            if r.get("local_reacquisition_started"):
                events.append(
                    {
                        "t": r["capture_t"],
                        "fid": r["frame_id"],
                        "kind": "local_loss_or_reacq",
                        "state": st,
                        "failures": r.get("local_consecutive_failures"),
                        "rej": r.get("local_rejection_reason"),
                    }
                )
    focus = [r for r in rows if FOCUS_LO <= int(r["frame_id"]) <= FOCUS_HI]
    proc = [float(r["wall_proc_ms"]) for r in rows]
    return {
        "label": label,
        "frames": len(rows),
        "local_pose_frames": sum(1 for r in rows if r["pose_mode"] == "LOCAL"),
        "relative_frames": sum(1 for r in rows if r["pose_mode"] == "RELATIVE"),
        "genuine_local_fails": sum(int(r["genuine_local_fail"]) for r in rows),
        "budget_skips_logged": sum(int(r["budget_skips_in_log"]) for r in rows),
        "reacq_started_frames": sum(int(r["local_reacquisition_started"]) for r in rows),
        "activation_blocks": sum(
            1 for r in rows if r.get("local_replacement_block_reason")
        ),
        "linked_flags": sum(int(r["local_replacement_linked_to_previous"]) for r in rows),
        "coord_resets": sum(int(r["local_coordinate_reset"]) for r in rows),
        "proc_ms_median": sorted(proc)[len(proc) // 2] if proc else None,
        "proc_ms_max": max(proc) if proc else None,
        "focus_rows": focus,
        "events_sample": events[:40],
    }


def markdown_table(rows: List[Dict[str, Any]], cols: List[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flight", default=DEFAULT_FLIGHT)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "20261215", "local_reacquisition_replay_v2"),
    )
    ap.add_argument("--baseline", default=BASELINE_SHA)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    frames = load_flight_frames(args.flight)
    summary: Dict[str, Any] = {
        "flight": args.flight,
        "baseline_sha": args.baseline,
        "frame_count": len(frames),
        "recording_present": bool(frames),
        "config": {
            "LOCAL_MIN_RESET_INTERVAL_S": 1.5,
            "TRACK_LOST_LAND_S": 1.0,
            "STOP_CLIMB_Y_LOCK_TIMEOUT_S": 1.0,
            "note": "reset interval and absolute watchdog unchanged",
        },
    }
    if not frames:
        summary["conclusion"] = "REAL_REPLAY_NOT_PERFORMED: recording frames missing"
        with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))
        return 1

    sys.path.insert(0, HERE)
    import wall_hover_vision as cur_mod

    print(f"Replaying {len(frames)} frames (current)...")
    t0 = time.time()
    cur_rows = replay_vision(cur_mod.ReferenceTracker, frames)
    print(f"  current {time.time() - t0:.1f}s")
    write_csv(os.path.join(args.out, "current_all.csv"), cur_rows)
    cur_sum = summarize(cur_rows, "current")

    print(f"Loading baseline {args.baseline}...")
    base_mod = _load_module_from_commit(
        args.baseline, "wall_hover_vision", "real/ufo/wall_hover_vision.py"
    )
    print(f"Replaying {len(frames)} frames (baseline)...")
    t0 = time.time()
    base_rows = replay_vision(base_mod.ReferenceTracker, frames)
    print(f"  baseline {time.time() - t0:.1f}s")
    write_csv(os.path.join(args.out, "baseline_all.csv"), base_rows)
    base_sum = summarize(base_rows, "baseline")

    cols = [
        "frame_id",
        "capture_t",
        "pose_mode",
        "local_reference_id",
        "local_tracking_state",
        "local_consecutive_failures",
        "inlier_count",
        "genuine_local_fail",
        "budget_skips_in_log",
        "local_validation_streak",
        "local_replacement_block_reason",
        "local_reset_cooldown_remaining_ms",
        "absolute_watchdog_remaining_ms",
        "x",
        "y",
        "s",
    ]
    report = os.path.join(args.out, "COMPARE.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("# LOCAL reacquisition offline A/B (real recording)\n\n")
        f.write(f"Flight: `{args.flight}`  \n")
        f.write(f"Frames: **{len(frames)}** (from git history / checkout)  \n")
        f.write(f"Baseline: `{args.baseline}` vs current working tree\n\n")
        f.write("## Summary\n\n")
        f.write("| Metric | Baseline | Current |\n| --- | --- | --- |\n")
        for k in (
            "local_pose_frames",
            "relative_frames",
            "genuine_local_fails",
            "budget_skips_logged",
            "reacq_started_frames",
            "activation_blocks",
            "linked_flags",
            "coord_resets",
            "proc_ms_median",
            "proc_ms_max",
        ):
            f.write(f"| {k} | {base_sum.get(k)} | {cur_sum.get(k)} |\n")
        f.write("\n## Focus frames (current)\n\n")
        f.write(markdown_table(cur_sum["focus_rows"], cols) + "\n\n")
        f.write("## Focus frames (baseline)\n\n")
        f.write(markdown_table(base_sum["focus_rows"], cols) + "\n\n")
        f.write("## Findings\n\n")
        f.write(
            "- Cooldowns/watchdogs evaluated on capture timestamps "
            "(`local_last_reset_capture_t`, absolute capture age).\n"
            "- `LOCAL_MIN_RESET_INTERVAL_S=1.5` still exceeds `TRACK_LOST_LAND_S=1.0`; "
            "activation of a second independent LOCAL origin can remain blocked before land.\n"
            "- STOP_CLIMB Y-lock fallback is exercised in unit tests; vision-only replay "
            "does not drive FlightCore phase transitions.\n"
        )
    summary["report"] = report
    summary["current"] = {k: v for k, v in cur_sum.items() if k != "focus_rows"}
    summary["baseline"] = {k: v for k, v in base_sum.items() if k != "focus_rows"}
    summary["conclusion"] = "REAL_REPLAY_PERFORMED"
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    # Durable copy under replay_reports/
    rep_dir = os.path.join(HERE, "replay_reports")
    os.makedirs(rep_dir, exist_ok=True)
    with open(os.path.join(rep_dir, "20261215-140130-local_reacquisition-v2.md"), "w", encoding="utf-8") as f:
        f.write(open(report, encoding="utf-8").read())
    print(json.dumps({k: summary[k] for k in summary if k not in ("current", "baseline")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
