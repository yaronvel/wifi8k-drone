#!/usr/bin/env python3
"""Explain why the newest wall-hover flight stopped.

Reads flights/<latest>/log.csv plus console note files (and the live
console HTTP state when that flight is still open). Does not arm the
drone or send commands.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import urllib.request
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
FLIGHTS = os.path.join(HERE, "flights")
CONSOLE_LAST = os.path.join(HERE, "console_last.txt")
WALL_HOVER_LAST = os.path.join(HERE, "wall_hover_last.txt")
STATE_URL = "http://127.0.0.1:8765/state"

HOLD_RE = re.compile(r"safety LAND hold at t=([0-9.]+)s \((.+)\)")
END_RE = re.compile(r"wall_hover end: (.+?) \|")
EMERGENCY_RE = re.compile(r"safety EMERGENCY at t=([0-9.]+)s \((.+)\)")
FLIGHT_DIR_RE = re.compile(r"flights/(\d{8}-\d{6}-[^/\s]+)")
RUN_BOUNDARY_RE = re.compile(
    r"המראה:|console load_wall|wall_hover: matcher=|camera_interface=|preprocess="
)
# Notes that often follow LAND hold without repeating the flight path.
POST_FLIGHT_RE = re.compile(r"land hold:|מקש|נלחץ|עצור|wall_hover end:|safety ")


def newest_flight(root: str) -> str:
    names = [
        n
        for n in os.listdir(root)
        if os.path.isfile(os.path.join(root, n, "log.csv"))
    ]
    if not names:
        raise SystemExit(f"no flight with log.csv under {root}")
    return os.path.join(root, max(names))


def load_rows(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def fnum(row: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key) or default)
    except (TypeError, ValueError):
        return default


def console_state() -> dict | None:
    try:
        with urllib.request.urlopen(STATE_URL, timeout=2) as resp:
            return json.load(resp)
    except Exception:
        return None


def _read_lines(path: str) -> list[str]:
    if not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [ln.rstrip("\n") for ln in f]
    except OSError:
        return []


def notes_for(state: dict | None, flight_id: str) -> list[str]:
    if not state:
        return []
    lines = [str(x) for x in (state.get("log") or [])]
    idxs = [i for i, line in enumerate(lines) if flight_id in line]
    if not idxs:
        return []
    return lines[idxs[0] :]


def slice_notes_for_flight(lines: list[str], flight_id: str) -> list[str]:
    """Return the note-file slice that belongs to this flight id."""
    idxs = [i for i, line in enumerate(lines) if flight_id in line]
    if not idxs:
        return []
    start = idxs[0]
    for i in range(idxs[0], -1, -1):
        if RUN_BOUNDARY_RE.search(lines[i]):
            start = i
            break
        other = FLIGHT_DIR_RE.search(lines[i])
        if other and other.group(1) != flight_id:
            start = i + 1
            break
    else:
        start = max(0, idxs[0] - 40)

    end = idxs[-1]
    for i in range(idxs[-1] + 1, len(lines)):
        if RUN_BOUNDARY_RE.search(lines[i]):
            break
        other = FLIGHT_DIR_RE.search(lines[i])
        if other and other.group(1) != flight_id:
            break
        # Keep post-land key / hold notes; stop before the next run's preamble.
        if POST_FLIGHT_RE.search(lines[i]) or flight_id in lines[i]:
            end = i
            continue
        break
    return lines[start : end + 1]


def notes_from_files(flight_id: str) -> list[str]:
    """Merge console_last.txt + wall_hover_last.txt slices for this flight."""
    merged: list[str] = []
    seen: set[str] = set()
    for path in (CONSOLE_LAST, WALL_HOVER_LAST):
        for line in slice_notes_for_flight(_read_lines(path), flight_id):
            if line in seen:
                continue
            seen.add(line)
            merged.append(line)
    return merged


def reason_from_notes(lines: list[str]) -> tuple[str, str]:
    """Return (reason, status) from this flight's console notes."""
    reason = ""
    status = ""
    for line in lines:
        hold = HOLD_RE.search(line)
        if hold:
            reason = hold.group(2).strip()
            status = "land_hold"
            continue
        emergency = EMERGENCY_RE.search(line)
        if emergency:
            reason = emergency.group(2).strip()
            status = "emergency"
            continue
        end = END_RE.search(line)
        if end:
            reason = end.group(1).strip()
            status = "ended"
    return reason, status


def reason_from_csv(rows: list[dict]) -> str:
    for row in reversed(rows):
        text = (row.get("landing_trigger_reason") or "").strip()
        if text:
            return text
    return ""


def reason_from_journal(flight_id: str) -> str:
    path = os.path.join(FLIGHTS, "console_runs.json")
    if not os.path.isfile(path):
        return ""
    try:
        runs = json.load(open(path, encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    if not isinstance(runs, list):
        return ""
    for run in reversed(runs):
        if str(run.get("id") or "") == flight_id:
            return str(run.get("result") or "")
    return ""


def infer_reason_from_csv(rows: list[dict]) -> str:
    """Last-resort guess when notes/CSV/journal omit the stop reason."""
    if not rows:
        return ""
    last = rows[-1]
    # Absolute watchdog: trailing stretch with no usable absolute pose.
    abs_gap_s = 0.0
    t_end = fnum(last, "t")
    for row in reversed(rows):
        usable = row.get("absolute_to_origin") in ("1", "True") and row.get(
            "measurement_valid"
        ) in ("1", "True")
        if usable:
            abs_gap_s = t_end - fnum(row, "t")
            break
        abs_gap_s = t_end - fnum(row, "t")
    if abs_gap_s >= 0.95 and last.get("phase") not in ("idle", "done", ""):
        age = fnum(last, "measurement_age_ms") / 1000.0
        return (
            f"no usable absolute measurement for ~{abs_gap_s:.1f}s "
            f"(camera_age≈{age:.2f}s; inferred from CSV — land row missing)"
        )
    return ""


def track_counts(rows: list[dict]) -> Counter:
    key = "track_class" if rows and "track_class" in rows[0] else "pose_mode"
    return Counter((r.get(key) or "") for r in rows)


def explain(reason: str, rows: list[dict], status: str) -> str:
    if not rows:
        return "The flight log has no data rows."
    last = rows[-1]
    phase = last.get("phase") or ""
    ys = [abs(fnum(r, "y")) for r in rows]
    peak_y = max(ys) if ys else 0.0
    liftoff = last.get("liftoff_confirmed") in ("1", "True")
    climb = last.get("initial_climb_started") in ("1", "True")
    last_abs = None
    for row in rows:
        if row.get("absolute_to_origin") in ("1", "True") and row.get("measurement_valid") in (
            "1",
            "True",
        ):
            last_abs = row
    origin = next((r for r in rows if r.get("match_method") == "origin_lock"), rows[0])
    takeoff = [r for r in rows if r.get("phase") == "takeoff"]
    rel_takeoff = sum(
        1
        for r in takeoff
        if r.get("track_class") == "relative" or r.get("pose_mode") == "RELATIVE"
    )

    bits = []
    if "unconfirmed takeoff abort" in reason:
        bits.append(
            "The flight aborted during takeoff, before liftoff was confirmed and before the climb cue."
        )
        bits.append(
            f"Picture motion peaked at |y|={peak_y:.1f} px. The climb cue is 10 px, "
            f"so initial_climb_started stayed {int(climb)} and liftoff_confirmed stayed {int(liftoff)}."
        )
        bits.append(
            "Until that cue, relative, invalid, or degraded vision is treated as unreliable. "
            f"Of {len(takeoff)} takeoff rows, {rel_takeoff} were relative rather than absolute. "
            "After 0.35 s of that, the controller commands LAND."
        )
        bits.append(
            f"The origin lock had {origin.get('n_detected') or origin.get('n')} detected features. "
            "Later relative history matches still found corners, but those matches are not an absolute pose, "
            "so they do not clear this abort."
        )
    elif "no usable absolute measurement" in reason:
        gap = ""
        if last_abs is not None:
            gap = (
                f" The last absolute pose was at t={last_abs.get('t')} s "
                f"({last_abs.get('track_class') or last_abs.get('pose_mode')}, "
                f"{last_abs.get('inlier_count')} inliers)."
            )
        fresh = "camera_age=0.00" in reason or "camera_age=0.0" in reason or "camera_age≈0." in reason
        bits.append(
            "The absolute-tracking watchdog fired. A fresh camera frame is not enough; "
            "the pose has to be absolute to the origin."
            + gap
        )
        if fresh:
            bits.append(
                "The camera itself was current when the watchdog fired. This was a tracking loss, not a frozen image."
            )
        bits.append(
            f"The logged phase at the end of the CSV is {phase}, liftoff_confirmed={int(liftoff)}."
        )
    elif "reference loss during arming" in reason:
        bits.append(
            "Tracking was lost while still arming, before takeoff thrust. The controller lands immediately."
        )
        bits.append(
            f"Origin lock reported {origin.get('n_detected') or origin.get('n')} features; "
            f"last tick track={last.get('track_class') or last.get('pose_mode')} "
            f"method={last.get('match_method')}."
        )
    elif reason:
        bits.append(f"The recorded stop reason is: {reason}.")
        bits.append(
            f"Last logged phase is {phase}, liftoff_confirmed={int(liftoff)}, peak |y|={peak_y:.1f} px."
        )
    else:
        bits.append("No landing reason was written.")
        bits.append(
            f"The log ends at t={last.get('t')} s in {phase}, "
            f"track={last.get('track_class') or last.get('pose_mode')}, "
            f"liftoff_confirmed={int(liftoff)}, peak |y|={peak_y:.1f} px."
        )
    if status == "land_hold":
        bits.append(
            "The control loop is still in the landing hold: it keeps sending LAND until Stop is pressed, "
            "and it stops appending CSV rows after that decision. The black-box file therefore ends on the last pre-land tick "
            "unless the safety log row was flushed."
        )
    elif status == "ended":
        bits.append("The control loop has exited.")
    elif status == "emergency":
        bits.append("An emergency cut was commanded.")
    return " ".join(bits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flight", nargs="?", help="flight directory; default is the newest log.csv")
    args = parser.parse_args()
    flight = os.path.abspath(args.flight) if args.flight else newest_flight(FLIGHTS)
    flight_id = os.path.basename(flight)
    rows = load_rows(os.path.join(flight, "log.csv"))
    state = console_state()
    live_lines = notes_for(state, flight_id)
    file_lines = notes_from_files(flight_id)
    # Prefer live HTTP log when it has this flight; else persisted note files.
    # If live log is present but incomplete (cleared mid-hold), fall back to files.
    lines = live_lines or file_lines
    note_reason, status = reason_from_notes(lines)
    if not note_reason and file_lines:
        file_reason, file_status = reason_from_notes(file_lines)
        if file_reason:
            note_reason, status = file_reason, file_status
            lines = file_lines
    csv_reason = reason_from_csv(rows)
    journal = reason_from_journal(flight_id)
    inferred = "" if (note_reason or csv_reason or journal) else infer_reason_from_csv(rows)
    reason = note_reason or csv_reason or journal or inferred
    source = (
        "console notes"
        if note_reason
        else "log.csv"
        if csv_reason
        else "console_runs.json"
        if journal
        else "csv inference"
        if inferred
        else ""
    )
    current = ((state or {}).get("current") or {}).get("dir") or ""
    still_this = bool(state and state.get("running") and os.path.basename(current) == flight_id)
    if still_this and status != "ended":
        status = status or "land_hold"
    if status == "" and note_reason and "LAND hold" in " ".join(lines):
        status = "land_hold"

    last = rows[-1] if rows else {}
    counts = track_counts(rows)
    prep = last.get("preprocess") or ""
    print(f"flight: {flight_id}")
    print(f"rows: {len(rows)}  t: {rows[0].get('t') if rows else '?'} -> {last.get('t', '?')} s")
    print(f"preprocess: {prep or '(column absent)'}")
    print(f"phase: {last.get('phase', '')}  track: {dict(counts)}")
    if last:
        print(
            "last tick: "
            f"class={last.get('track_class') or last.get('pose_mode')} "
            f"state={last.get('tracking_state')} "
            f"method={last.get('match_method')} "
            f"detected={last.get('n_detected')} inliers={last.get('inlier_count')} "
            f"y={last.get('y')} age_ms={last.get('measurement_age_ms')} "
            f"ref={last.get('reference_id')} primary={last.get('primary_reference_id')}"
        )
    print(f"stop reason: {reason or '(none recorded)'}")
    if source:
        print(f"reason source: {source}")
    if status:
        print(f"loop: {status}")
    print()
    print(explain(reason, rows, status))
    if lines:
        print()
        print("console notes for this flight:")
        for line in lines:
            if any(
                s in line
                for s in (
                    "preprocess=",
                    "wall_hover:",
                    "safety ",
                    "wall_hover end",
                    "נחת",
                    "land hold",
                    "המראה",
                    "local reference",
                    "reference saved",
                    "מקש",
                    "עצור",
                )
            ):
                print(" ", line)


if __name__ == "__main__":
    main()
