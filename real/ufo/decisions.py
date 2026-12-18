"""Every decision of a flight, with the measured picture and the true reference picture.

Reference pictures are resolved from the reference's own camera frame id (and optional
capture timestamp), not from the first successful measurement that happened to use that
reference_id. Older recordings without camera_frame_id still fall back to filename
prefix matching on reference_id / frame_id.

CSV / frames resolve from packed results/<day>/… and from local flights/<id>/….
"""
from __future__ import annotations

import bisect
import csv
import os
import re
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
NEEDED = ("frame_id", "reference_id", "measurement_age_ms")
_FRAME_RE = re.compile(r"^(\d+)_t([0-9.]+)\.jpg$")


def resolve_csv(rel: str) -> Optional[str]:
    """Absolute path for a run's black-box CSV under results/ or flights/."""
    rel = (rel or "").replace("\\", "/").lstrip("/")
    if not rel or ".." in rel.split("/"):
        return None
    candidates = [os.path.join(HERE, "results", *rel.split("/"))]
    if rel.startswith("flights/"):
        candidates.append(os.path.join(HERE, *rel.split("/")))
    base = rel.rsplit("/", 1)[-1]
    if base.endswith(".csv") and base != "log.csv":
        stem = base[:-4]
        candidates.append(os.path.join(HERE, "flights", stem, "log.csv"))
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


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
        path = resolve_csv(r["csv"]) if r.get("csv") else None
        if path and has_decisions(path):
            out.append(
                dict(
                    id=r["id"],
                    when=r.get("when"),
                    program=r.get("program"),
                    commit=r.get("commit"),
                    label=r.get("label"),
                    result=r.get("result"),
                    csv=r["csv"],
                    video=r.get("video"),
                    frames=r.get("frames"),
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
    rid_n = _num(rid)
    if rid_n is not None:
        fid = int(rid_n)
        if fid in by_id:
            return by_id[fid]
    ref_cap = _num(row.get("reference_capture_timestamp"))
    if ref_cap is not None and names:
        return _nearest_by_time(names, times, ref_cap)
    return None


def _frames_dir_for(run: Dict[str, Any], csv_rel: str) -> Tuple[str, str]:
    """-> (absolute frames dir, /media-relative frames_dir). Empty if none."""
    rid = str(run.get("id") or "")
    candidates: List[Tuple[str, str]] = []
    if csv_rel and "/" in csv_rel and not csv_rel.startswith("flights/"):
        day = csv_rel.split("/")[0]
        name = os.path.basename(csv_rel)[:-4]
        candidates.append(
            (os.path.join(HERE, "results", day, name + "-frames"), f"{day}/{name}-frames")
        )
    if rid:
        candidates.append(
            (os.path.join(HERE, "flights", rid, "frames"), f"flights/{rid}/frames")
        )
        day = rid[:8] if len(rid) >= 8 and rid[:8].isdigit() else ""
        if day:
            candidates.append(
                (os.path.join(HERE, "results", day, rid + "-frames"), f"{day}/{rid}-frames")
            )
    for abs_d, rel in candidates:
        if not os.path.isdir(abs_d):
            continue
        try:
            if any(n.lower().endswith((".jpg", ".jpeg")) for n in os.listdir(abs_d)):
                return abs_d, rel
        except OSError:
            continue
    return "", ""


# Arming stick offsets (absolute 0, 255, 128). Rows before the first other throttle
# are the motor-arm gesture, not the flight.
_ARMING_THR = {0, 127, -128}


def omit_until_flight_thr(rows: List[dict]) -> List[dict]:
    """Drop the leading rows whose thr is still an arming value (0, 127, or -128)."""
    for i, r in enumerate(rows):
        thr = _num(r.get("thr") if isinstance(r, dict) else None)
        if thr is None:
            continue
        if int(round(thr)) not in _ARMING_THR:
            return rows[i:]
    return rows


def data(run) -> Dict[str, Any]:
    """-> {rows, frames_dir, refs, primary_refs, candidate_refs, backup_refs}."""
    csv_rel = run["csv"]
    csv_path = resolve_csv(csv_rel)
    if not csv_path:
        raise FileNotFoundError(csv_rel)
    rows = omit_until_flight_thr(
        list(csv.DictReader(open(csv_path, encoding="utf-8", errors="replace")))
    )
    fdir_abs, frames_dir = _frames_dir_for(run, csv_rel)
    files = sorted(os.listdir(fdir_abs)) if fdir_abs else []
    names, times, by_id = _parse_frame_files(files)

    out = []
    refs: Dict[str, Optional[str]] = {}
    primary_refs: Dict[str, Optional[str]] = {}
    candidate_refs: Dict[str, Optional[str]] = {}
    backup_refs: Dict[str, Optional[str]] = {}
    legacy_first: Dict[str, Optional[str]] = {}

    for k, r in enumerate(rows):
        t, age = _num(r.get("t"), 0.0), _num(r.get("measurement_age_ms"), 0.0)
        cam_id = _num(r.get("camera_frame_id"))
        if cam_id is not None and int(cam_id) in by_id:
            fr = by_id[int(cam_id)]
            cap = times[names.index(fr)] if fr in names else (
                _num(r.get("camera_capture_timestamp")) or (t - (age or 0) / 1000.0)
            )
        else:
            cap = _num(r.get("camera_capture_timestamp"))
            if cap is None:
                cap = _num(r.get("frame_capture_time"))
            if cap is None:
                cap = (t or 0.0) - (age or 0.0) / 1000.0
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
                reference_id=rid,
                measurement_age_ms=r.get("measurement_age_ms"),
                processing_duration_ms=r.get("processing_duration_ms"),
                measurement_valid=r.get("measurement_valid"),
                tracking_state=r.get("tracking_state"),
                match_method=r.get("match_method"),
                inlier_count=r.get("inlier_count"),
                n_detected=r.get("n_detected"),
                track_class=r.get("track_class"),
                preprocess=r.get("preprocess"),
                landing_trigger_reason=r.get("landing_trigger_reason"),
                reason_for_reference_change=r.get("reference_change_reason")
                or r.get("reason_for_reference_change"),
                reference_age_ms=r.get("reference_age_ms"),
                pose_mode=r.get("pose_mode"),
                time_since_absolute_ms=r.get("time_since_absolute_ms"),
                time_since_usable_visual_ms=r.get("time_since_usable_visual_ms"),
                liftoff_confirmed=r.get("liftoff_confirmed"),
                yaw=r.get("yaw"),
                ref_age_ms=r.get("reference_age_ms") or r.get("selected_reference_age_ms"),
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
                # Prefer requested_* (post thr<0 roll boost) when present.
                roll=r.get("requested_roll") if r.get("requested_roll") not in (None, "") else r.get("roll"),
                pitch=r.get("requested_pitch") if r.get("requested_pitch") not in (None, "") else r.get("pitch"),
                thr=r.get("requested_throttle") if r.get("requested_throttle") not in (None, "") else r.get("thr"),
                requested_roll=r.get("requested_roll"),
                requested_pitch=r.get("requested_pitch"),
                requested_throttle=r.get("requested_throttle"),
                thr_alt=r.get("thr_alt"),
                thr_alt_raw=r.get("thr_alt_raw"),
                thr_att=r.get("thr_att"),
                alt_cut_eligible=r.get("alt_cut_eligible"),
                alt_cut_allow=r.get("alt_cut_allow"),
                state_reason=r.get("reason_for_state_transition"),
                frame=fr,
                capture_t=round(float(cap or 0.0), 3),
                cap=round(float(cap or 0.0), 3),
                primary_ref=r.get("primary_reference_id", rid),
                candidate_ref=r.get("candidate_reference_id", ""),
                backup_ref=r.get("backup_reference_id", ""),
                reference_used=r.get("reference_used_for_measurement", rid),
                ecc_eligible_cells=r.get("ecc_eligible_cells"),
                ecc_supporting_cells=r.get("ecc_supporting_cells"),
                ecc_required_cells=r.get("ecc_required_cells"),
                ecc_support_ratio=r.get("ecc_support_ratio"),
                ecc_flat_cells=r.get("ecc_flat_cells"),
                ecc_oob_cells=r.get("ecc_oob_cells"),
                ecc_disagreeing_cells=r.get("ecc_disagreeing_cells"),
                ecc_supporting_rows=r.get("ecc_supporting_rows"),
                ecc_supporting_columns=r.get("ecc_supporting_columns"),
                ecc_cc=r.get("ecc_cc"),
                ecc_dx=r.get("ecc_dx"),
                ecc_dy=r.get("ecc_dy"),
                ecc_reject_reason=r.get("ecc_reject_reason"),
                reference_sharpness=r.get("reference_sharpness"),
                candidate_sharpness=r.get("candidate_sharpness"),
                reference_quality_tier=r.get("reference_quality_tier"),
                reference_acceptance_or_rejection_reason=r.get(
                    "reference_acceptance_or_rejection_reason"
                ),
            )
        )
        # Pass through joint / gradient diagnostic columns for the decisions viewer.
        row_out = out[-1]
        for k, v in r.items():
            if (
                k.startswith("joint_")
                or k.startswith("gradient_")
                or k.startswith("edge_normal_")
                or k == "scale_source"
            ):
                row_out[k] = v

    for rid, fr in legacy_first.items():
        if rid not in refs or refs[rid] is None:
            refs[rid] = fr

    return dict(
        id=run["id"],
        frames_dir=frames_dir,
        rows=out,
        refs=refs,
        primary_refs=primary_refs,
        candidate_refs=candidate_refs,
        backup_refs=backup_refs,
    )
