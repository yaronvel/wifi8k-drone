"""Every decision of a flight, with the measured picture and the true reference picture.

Reference pictures are resolved from the reference's own camera frame id (and optional
capture timestamp), not from the first successful measurement that happened to use that
reference_id. Older recordings without camera_frame_id still fall back to filename
prefix matching on reference_id / frame_id.
"""
from __future__ import annotations

import bisect
import csv
import os
import re
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
NEEDED = ("frame_id", "reference_id", "measurement_age_ms")
_FRAME_RE = re.compile(r"^(\d+)_t([0-9.]+)\.jpg$")


def has_decisions(csv_path: str) -> bool:
    try:
        with open(csv_path, encoding="utf-8", errors="replace") as f:
            head = f.readline()
        return all(k in head for k in NEEDED)
    except OSError:
        return False


def runs(load_runs):
    """The flights that have the per-decision log, newest first."""
    out = []
    for r in reversed(load_runs()):
        if r.get("csv") and has_decisions(os.path.join(HERE, "results", *r["csv"].split("/"))):
            out.append(
                dict(
                    id=r["id"],
                    when=r.get("when"),
                    program=r.get("program"),
                    commit=r.get("commit"),
                    label=r.get("label"),
                    result=r.get("result"),
                    csv=r["csv"],
                )
            )
    return out


def _num(v, d=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def _parse_frame_files(files: List[str]):
    """-> (sorted names, times, id->name)."""
    by_id: Dict[int, str] = {}
    named = []
    for f in files:
        m = _FRAME_RE.match(f)
        if not m:
            continue
        fid = int(m.group(1))
        t = float(m.group(2))
        by_id[fid] = f
        named.append((t, f, fid))
    named.sort(key=lambda x: x[0])
    times = [x[0] for x in named]
    names = [x[1] for x in named]
    return names, times, by_id


def _nearest_by_time(names: List[str], times: List[float], t: float) -> Optional[str]:
    if not names:
        return None
    i = bisect.bisect_left(times, t)
    cand = [j for j in (i - 1, i) if 0 <= j < len(names)]
    j = min(cand, key=lambda k: abs(times[k] - t))
    return names[j]


def _resolve_ref_frame(
    *,
    rid: str,
    by_id: Dict[int, str],
    names: List[str],
    times: List[float],
    row: Dict[str, str],
) -> Optional[str]:
    """Resolve the actual reference image file for a reference_id."""
    # Prefer explicit camera frame id columns when present (new recordings).
    for key in (
        "primary_reference_id",
        "reference_used_for_measurement",
        "reference_id",
    ):
        v = row.get(key)
        if v is None or v == "" or v == rid:
            continue
    rid_n = _num(rid)
    if rid_n is not None:
        fid = int(rid_n)
        if fid in by_id:
            return by_id[fid]
    # Optional capture timestamp for the reference itself.
    ref_cap = _num(row.get("reference_capture_timestamp"))
    if ref_cap is not None and names:
        return _nearest_by_time(names, times, ref_cap)
    return None


def data(run) -> Dict[str, Any]:
    """-> {rows, frames_dir, refs, primary_refs, candidate_refs, backup_refs}."""
    day, name = run["csv"].split("/")[0], os.path.basename(run["csv"])[:-4]
    rows = list(
        csv.DictReader(
            open(os.path.join(HERE, "results", *run["csv"].split("/")), encoding="utf-8", errors="replace")
        )
    )
    fdir = os.path.join(HERE, "results", day, name + "-frames")
    files = sorted(os.listdir(fdir)) if os.path.isdir(fdir) else []
    names, times, by_id = _parse_frame_files(files)

    out = []
    refs: Dict[str, Optional[str]] = {}
    primary_refs: Dict[str, Optional[str]] = {}
    candidate_refs: Dict[str, Optional[str]] = {}
    backup_refs: Dict[str, Optional[str]] = {}
    # Legacy fallback map: first successful measurement frame per reference_id
    # (only used when the reference's own camera frame file is missing).
    legacy_first: Dict[str, Optional[str]] = {}

    for k, r in enumerate(rows):
        t, age = _num(r.get("t"), 0.0), _num(r.get("measurement_age_ms"), 0.0)
        cam_id = _num(r.get("camera_frame_id"))
        if cam_id is not None and int(cam_id) in by_id:
            fr = by_id[int(cam_id)]
            cap = times[names.index(fr)] if fr in names else (_num(r.get("camera_capture_timestamp")) or (t - (age or 0) / 1000.0))
        else:
            # Prefer decoder timestamp / recorded capture time over age back-calculation.
            cap = _num(r.get("camera_capture_timestamp"))
            if cap is None:
                cap = _num(r.get("frame_capture_time"))
            if cap is None:
                cap = (t or 0.0) - (age or 0.0) / 1000.0
            # Measured picture: by camera/process frame_id when available.
            fid = _num(r.get("frame_id"))
            if fid is not None and int(fid) in by_id:
                fr = by_id[int(fid)]
            else:
                fr = _nearest_by_time(names, times, float(cap or 0.0))

        rid = r.get("reference_id", "")
        if rid not in legacy_first and r.get("measurement_valid") in ("1", "True", "true"):
            legacy_first[rid] = fr

        if rid and rid not in refs:
            resolved = _resolve_ref_frame(
                rid=rid, by_id=by_id, names=names, times=times, row=r
            )
            refs[rid] = resolved if resolved is not None else legacy_first.get(rid)

        for col, store in (
            ("primary_reference_id", primary_refs),
            ("candidate_reference_id", candidate_refs),
            ("backup_reference_id", backup_refs),
        ):
            pid = r.get(col, "")
            if not pid or pid in ("", "-1"):
                continue
            if pid not in store:
                store[pid] = by_id.get(int(float(pid))) if _num(pid) is not None else None

        out.append(
            dict(
                i=k,
                t=r.get("t"),
                frame_id=r.get("frame_id"),
                camera_frame_id=r.get("camera_frame_id", r.get("frame_id")),
                age_ms=r.get("measurement_age_ms"),
                proc_ms=r.get("processing_duration_ms"),
                ref=rid,
                ref_age_ms=r.get("reference_age_ms"),
                ref_reason=r.get("reference_change_reason")
                or r.get("reason_for_reference_change"),
                state=r.get("tracking_state"),
                valid=r.get("measurement_valid"),
                method=r.get("match_method"),
                inliers=r.get("inlier_count"),
                phase=r.get("phase"),
                x=r.get("x"),
                y=r.get("y"),
                s=r.get("s"),
                roll=r.get("roll"),
                pitch=r.get("pitch"),
                thr=r.get("thr"),
                state_reason=r.get("reason_for_state_transition"),
                frame=fr,
                capture_t=round(float(cap or 0.0), 3),
                primary_ref=r.get("primary_reference_id", rid),
                candidate_ref=r.get("candidate_reference_id", ""),
                backup_ref=r.get("backup_reference_id", ""),
                reference_used=r.get("reference_used_for_measurement", rid),
            )
        )

    # Fill any still-missing refs from legacy first-success map (older CSVs).
    for rid, fr in legacy_first.items():
        if rid not in refs or refs[rid] is None:
            refs[rid] = fr

    return dict(
        id=run["id"],
        frames_dir=f"{day}/{name}-frames",
        rows=out,
        refs=refs,
        primary_refs=primary_refs,
        candidate_refs=candidate_refs,
        backup_refs=backup_refs,
    )
