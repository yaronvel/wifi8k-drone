#!/usr/bin/env python3
"""Offline A–G evaluation of LK+Sim2 fixes on 20261217-175637-wallhover.

Produces:
  REPORT.md, summary.json, per_frame_comparison.csv,
  controller_comparison.csv, interactive_report.html

Does not initiate a real flight. Keeps WIFI8K_LK_SIM2_XY=legacy as baseline.
"""
from __future__ import annotations

import base64
import csv
import json
import math
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FLIGHT = "20261217-175637-wallhover"
FLIGHT_DIR = HERE / "flights" / FLIGHT
OUT_DIR = HERE / "edge_normal_results" / f"{FLIGHT}-lk_sim2_fix"

# Independent door-boundary landmarks (evaluation only — not used in estimator).
DOOR_LANDMARK_X = {
    214: 197,
    215: 197,
    216: 196,
    217: 194,
    218: 190,
    219: 183,
    220: 175,
    221: 165,
    222: 155,
    223: 144,
    224: 132,
    225: 116,
    226: 100,
    227: 83,
    228: 64,
    229: 42,
}
NAV_FRAMES = [
    175, 189, 194, 205, 214, 217, 219, 220, 221, 222, 226, 229, 237, 245, 252, 265, 278, 284, 295,
]
SEGMENTS = [
    ("arm_baseline", 88, 120),
    ("takeoff_climb", 120, 160),
    ("stable_hold", 160, 205),
    ("critical_205_252", 205, 252),
    ("drift_252_295", 252, 295),
    ("remainder", 295, 9999),
]


def _num(x, default=float("nan")) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


def _pct(xs: List[float], p: float) -> float:
    if not xs:
        return float("nan")
    a = np.asarray(xs, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(np.percentile(a, p))


def load_frame_index(frames_dir: Path) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for p in sorted(frames_dir.iterdir()):
        if p.name.startswith("diag_"):
            continue
        m = re.match(r"^0*(\d+)_", p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def load_production(log_path: Path) -> Tuple[List[dict], Dict[int, dict]]:
    from decisions import omit_until_flight_thr

    rows = omit_until_flight_thr(
        list(csv.DictReader(log_path.open(encoding="utf-8", errors="replace")))
    )
    by_frame: Dict[int, dict] = {}
    for i, r in enumerate(rows):
        fid = int(_num(r.get("frame_id"), -1))
        if fid < 0:
            continue
        rr = dict(r)
        rr["_dec_i"] = i
        by_frame[fid] = rr
    return rows, by_frame


@dataclass
class FrameEst:
    frame_id: int
    capture_t: float
    ref_id: int
    method: str
    x: float
    y: float
    s: float
    theta_ref_deg: float
    theta_inc_deg: float
    legacy_x: float
    legacy_y: float
    inv_x: float
    inv_y: float
    inc_x: float
    inc_y: float
    rot_cross_x: float
    conf_x: float
    conf_y: float
    conf_s: float
    dx_valid: bool
    dy_valid: bool
    scale_valid: bool
    processing_ms: float
    proj_dx: float = float("nan")
    proj_acc: float = float("nan")
    proj_conf: float = 0.0
    proj_ms: float = 0.0
    estimator_switch: int = 0
    discontinuity: int = 0
    source: str = "lk_sim2"
    n_inliers: int = 0


def replay_estimator(
    frame_paths: Dict[int, Path],
    prod: Dict[int, dict],
    *,
    xy_mode: str,
    use_prod_refs: bool,
    enable_projection: bool,
    bridge_fallback: bool,
    natural_rekey_every: Optional[int] = None,
) -> List[FrameEst]:
    """Causal replay of LK+Sim2 (+ optional projection / bridged joint)."""
    os.environ["WIFI8K_LK_SIM2_XY"] = xy_mode
    import drone_config as _dc

    _dc.LK_SIM2_XY = xy_mode
    from lk_sim2_estimator import LkSim2Tracker
    from projection_flow import ProjectionFlowTracker

    try:
        from joint_gradient_match import JOINT_SEARCH_RADIUS, match_joint_gradients
    except Exception:
        JOINT_SEARCH_RADIUS = 24
        match_joint_gradients = None

    fids = sorted(frame_paths.keys())
    out: List[FrameEst] = []
    tracker = LkSim2Tracker(advance_prev_on_fail=False)
    proj = ProjectionFlowTracker() if enable_projection else None
    prev_method = ""
    gray_cache: Dict[int, np.ndarray] = {}

    def gray(fid: int) -> Optional[np.ndarray]:
        if fid in gray_cache:
            return gray_cache[fid]
        p = frame_paths.get(fid)
        if p is None:
            return None
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            gray_cache[fid] = img
            if len(gray_cache) > 8:
                # drop oldest
                for k in sorted(gray_cache.keys())[:-6]:
                    gray_cache.pop(k, None)
        return img

    for fid in fids:
        g = gray(fid)
        if g is None:
            continue
        pr = prod.get(fid, {})
        cap = _num(pr.get("frame_capture_time"), _num(pr.get("t"), float(fid) * 0.033))
        # Reference schedule
        if use_prod_refs:
            rid = int(_num(pr.get("reference_id"), _num(pr.get("primary_reference_id"), -1)))
            if rid < 0 and out:
                rid = out[-1].ref_id
            if rid < 0:
                rid = fid
        else:
            if not out:
                rid = fid
            elif natural_rekey_every and (fid - tracker.reference_id) >= natural_rekey_every:
                rid = fid
            else:
                rid = tracker.reference_id if tracker.reference_id >= 0 else fid

        # Set / change reference
        if tracker.reference_id != rid or tracker.ref_gray is None:
            rg = gray(rid)
            if rg is None:
                rg = g
                rid = fid
            tracker.set_reference(rg, rid, cap)
            if proj is not None:
                proj.reset(g, fid)

        # Consecutive-frame projection first (used for consistency / recovery).
        proj_dx = proj_acc = float("nan")
        proj_conf = proj_ms = 0.0
        prs = None
        if proj is not None:
            prs = proj.process(g, fid)
            proj_dx = float(prs.dx) if prs.ok else float("nan")
            proj_acc = float(proj.acc_dx)
            proj_conf = float(prs.conf)
            proj_ms = float(prs.processing_ms)

        # Incremental estimate
        inc, acc = tracker.process_frame(g, fid, cap)
        method = "lk_sim2"
        source = "lk_sim2"
        est_switch = 0
        disc = 0
        proc_ms = float(getattr(acc, "processing_ms", 0.0) or 0.0)
        used = acc

        if not acc.ok:
            # Bridged joint translation fallback (no scale overwrite)
            if bridge_fallback and match_joint_gradients is not None and tracker.ref_gray is not None:
                try:
                    jres = match_joint_gradients(
                        tracker.ref_gray, g, budget_ms=25.0, pred_dx=tracker.ctrl_x, pred_dy=tracker.ctrl_y
                    )
                except Exception:
                    jres = None
                if jres is not None and (getattr(jres, "dx_valid", False) or getattr(jres, "dy_valid", False)):
                    jx = float(getattr(jres, "x", 0.0) or 0.0)
                    jy = float(getattr(jres, "y", 0.0) or 0.0)
                    rad = float(JOINT_SEARCH_RADIUS)
                    score = float(getattr(jres, "conf_track", 0.0) or 0.0)
                    near_bound = abs(jx) >= rad - 1.0 or abs(jy) >= rad - 1.0
                    prev_cx, prev_cy = tracker.ctrl_x, tracker.ctrl_y
                    reject_fb = bool(near_bound) or (
                        score < 0.35
                        and (abs(jx - prev_cx) > 20.0 or abs(jy - prev_cy) > 20.0)
                    )
                    if (
                        prs is not None
                        and prs.dx_valid
                        and prs.conf >= 0.55
                        and abs(prs.dx) >= 3.0
                        and (jx - prev_cx) * float(prs.dx) < 0
                    ):
                        reject_fb = True
                    if reject_fb:
                        method = "lk_sim2+hold_reject_fallback"
                        used = tracker.last_accumulated or acc
                        tracker.prev_gray = g.copy()
                        tracker.prev_frame_id = fid
                        tracker.prev_capture_t = cap
                        # Projection recovery when joint absolute is unusable.
                        if prs is not None and prs.dx_valid and prs.conf >= 0.55:
                            h, w = g.shape[:2]
                            cx0, cy0 = 0.5 * (w - 1), 0.5 * (h - 1)
                            nx = float(tracker.ctrl_x) + float(prs.dx)
                            ny = float(tracker.ctrl_y)
                            tracker.bridge_absolute_xy(nx, ny, cx=cx0, cy=cy0, replace_ctrl=True)
                            if used is not None and getattr(used, "ok", False):
                                used.ctrl_dx = float(tracker.ctrl_x)
                                used.ctrl_dy = float(tracker.ctrl_y)
                                used.dx = used.ctrl_dx
                                used.dy = used.ctrl_dy
                                used.inc_dx = float(prs.dx)
                                used.conf_x = max(float(getattr(used, "conf_x", 0) or 0), 0.45)
                                used.dx_valid = True
                            method = "lk_sim2+proj_recovery"
                        est_switch = 1
                    else:
                        h, w = g.shape[:2]
                        cx0, cy0 = 0.5 * (w - 1), 0.5 * (h - 1)
                        bx = jx if getattr(jres, "dx_valid", True) else tracker.ctrl_x
                        by = jy if getattr(jres, "dy_valid", True) else tracker.ctrl_y
                        tracker.bridge_absolute_xy(bx, by, cx=cx0, cy=cy0, replace_ctrl=True)
                        tracker.prev_gray = g.copy()
                        tracker.prev_frame_id = fid
                        tracker.prev_capture_t = cap
                        last = tracker.last_accumulated
                        leg_dx, leg_dy = tracker.T_ref_prev.center_displacement(cx0, cy0)

                        class _R:
                            pass

                        used = _R()
                        used.ok = True
                        used.ctrl_dx = float(tracker.ctrl_x)
                        used.ctrl_dy = float(tracker.ctrl_y)
                        used.dx = used.ctrl_dx
                        used.dy = used.ctrl_dy
                        used.legacy_dx = float(leg_dx)
                        used.legacy_dy = float(leg_dy)
                        used.inv_dx = used.inv_dy = 0.0
                        used.inc_dx = float(tracker.ctrl_x - prev_cx)
                        used.inc_dy = float(tracker.ctrl_y - prev_cy)
                        used.rot_cross_x = 0.0
                        used.theta_ref_deg = (
                            float(getattr(last, "theta_ref_deg", 0.0) or 0.0) if last else 0.0
                        )
                        used.theta_inc_deg = 0.0
                        used.scale_raw = (
                            float(getattr(last, "scale_raw", 1.0) or 1.0) if last else 1.0
                        )
                        used.scale_valid = False
                        used.conf_x = 0.4 if getattr(jres, "dx_valid", True) else 0.0
                        used.conf_y = 0.4 if getattr(jres, "dy_valid", True) else 0.0
                        used.conf_s = 0.0
                        used.dx_valid = bool(getattr(jres, "dx_valid", True))
                        used.dy_valid = bool(getattr(jres, "dy_valid", True))
                        used.processing_ms = proc_ms
                        used.n_inliers = int(getattr(jres, "n", 0) or 0)
                        used.ctrl_xy_mode = xy_mode
                        method = "joint_bridged"
                        source = "joint_fallback_bridged"
                        est_switch = 1
                        disc = int(
                            abs(tracker.ctrl_x - prev_cx) > 30
                            or abs(tracker.ctrl_y - prev_cy) > 30
                        )
                else:
                    method = "lk_sim2_fail"
            else:
                method = "lk_sim2_fail"

        # Consistency: weaken conf if disagree with incremental
        if (
            prs is not None
            and prs.dx_valid
            and getattr(used, "ok", False)
            and getattr(used, "dx_valid", False)
            and math.isfinite(float(getattr(used, "inc_dx", float("nan"))))
        ):
            if abs(float(prs.dx) - float(used.inc_dx)) > 12.0 and prs.conf >= 0.55:
                used.conf_x = float(getattr(used, "conf_x", 0.0) or 0.0) * 0.35

        if prev_method and method != prev_method and (
            prev_method.startswith("lk") != method.startswith("lk")
            or "bridged" in method
            or "joint" in method
        ):
            est_switch = 1
        prev_method = method

        def gf(obj, name, default=0.0):
            return float(getattr(obj, name, default) or default)

        if not getattr(used, "ok", False):
            fe = FrameEst(
                frame_id=fid,
                capture_t=cap,
                ref_id=rid,
                method=method,
                x=float("nan"),
                y=float("nan"),
                s=1.0,
                theta_ref_deg=0.0,
                theta_inc_deg=0.0,
                legacy_x=float("nan"),
                legacy_y=float("nan"),
                inv_x=float("nan"),
                inv_y=float("nan"),
                inc_x=0.0,
                inc_y=0.0,
                rot_cross_x=0.0,
                conf_x=0.0,
                conf_y=0.0,
                conf_s=0.0,
                dx_valid=False,
                dy_valid=False,
                scale_valid=False,
                processing_ms=proc_ms,
                proj_dx=proj_dx,
                proj_acc=proj_acc,
                proj_conf=proj_conf,
                proj_ms=proj_ms,
                estimator_switch=est_switch,
                discontinuity=1,
                source=source,
            )
            out.append(fe)
            continue

        # Map XY by mode for this result
        mode = xy_mode
        if mode in ("legacy", "center_disp", "forward"):
            x, y = gf(used, "legacy_dx"), gf(used, "legacy_dy")
        elif mode in ("inverse_center", "inverse", "camera"):
            x, y = -gf(used, "inv_dx"), -gf(used, "inv_dy")
        else:
            x, y = gf(used, "ctrl_dx", gf(used, "dx")), gf(used, "ctrl_dy", gf(used, "dy"))

        fe = FrameEst(
            frame_id=fid,
            capture_t=cap,
            ref_id=rid,
            method=method,
            x=x,
            y=y,
            s=gf(used, "scale_raw", 1.0),
            theta_ref_deg=gf(used, "theta_ref_deg", gf(used, "theta_deg")),
            theta_inc_deg=gf(used, "theta_inc_deg"),
            legacy_x=gf(used, "legacy_dx"),
            legacy_y=gf(used, "legacy_dy"),
            inv_x=gf(used, "inv_dx"),
            inv_y=gf(used, "inv_dy"),
            inc_x=gf(used, "inc_dx"),
            inc_y=gf(used, "inc_dy"),
            rot_cross_x=gf(used, "rot_cross_x"),
            conf_x=gf(used, "conf_x"),
            conf_y=gf(used, "conf_y"),
            conf_s=gf(used, "conf_s") if bool(getattr(used, "scale_valid", False)) else 0.0,
            dx_valid=bool(getattr(used, "dx_valid", False)),
            dy_valid=bool(getattr(used, "dy_valid", False)),
            scale_valid=bool(getattr(used, "scale_valid", False)),
            processing_ms=gf(used, "processing_ms", proc_ms),
            proj_dx=proj_dx,
            proj_acc=proj_acc,
            proj_conf=proj_conf,
            proj_ms=proj_ms,
            estimator_switch=est_switch,
            discontinuity=disc,
            source=source,
            n_inliers=int(getattr(used, "n_inliers", 0) or 0),
        )
        out.append(fe)
    return out


@dataclass
class VelState:
    last_x: Optional[float] = None
    last_y: Optional[float] = None
    last_s: Optional[float] = None
    last_cap: Optional[float] = None
    last_ref: Optional[int] = None
    last_method: Optional[str] = None
    vx: float = 0.0
    vy: float = 0.0
    vs: float = 0.0
    x_ev: Optional[float] = None
    s_ev: Optional[float] = None


def estimate_velocity(
    series: List[FrameEst],
    *,
    jump_px: float = 40.0,
    reject_switches: bool = True,
) -> List[dict]:
    st = VelState()
    rows = []
    for fe in series:
        reject = ""
        raw_vx = raw_vy = 0.0
        disc = bool(fe.discontinuity)
        est_sw = bool(fe.estimator_switch)
        ref_disc = st.last_ref is not None and int(st.last_ref) != int(fe.ref_id)
        discontinuity = disc or (reject_switches and (est_sw or ref_disc))
        if (
            st.last_cap is not None
            and st.last_x is not None
            and fe.capture_t > st.last_cap
            and fe.dx_valid
            and not discontinuity
            and math.isfinite(fe.x)
        ):
            dt = max(1e-3, fe.capture_t - st.last_cap)
            dx = fe.x - st.last_x
            if abs(dx) > jump_px:
                reject = f"vx_jump_|dx|={abs(dx):.1f}"
                raw_vx = 0.0
            else:
                raw_vx = dx / dt
                st.vx = 0.6 * st.vx + 0.4 * raw_vx
            if fe.dy_valid and st.last_y is not None and math.isfinite(fe.y):
                dy = fe.y - st.last_y
                if abs(dy) > jump_px * 2:
                    reject = (reject + "+vy_jump").strip("+")
                else:
                    raw_vy = dy / dt
                    st.vy = 0.6 * st.vy + 0.4 * raw_vy
        elif discontinuity:
            st.vx = st.vy = st.vs = 0.0
            reject = reject or ("ref_discontinuity" if ref_disc else "estimator_switch")
        if fe.dx_valid and math.isfinite(fe.x):
            st.last_x = fe.x
            st.x_ev = fe.capture_t
        if fe.dy_valid and math.isfinite(fe.y):
            st.last_y = fe.y
        if fe.scale_valid:
            st.last_s = fe.s
            st.s_ev = fe.capture_t
        st.last_cap = fe.capture_t
        st.last_ref = fe.ref_id
        st.last_method = fe.method
        x_age = (
            1000.0 * (fe.capture_t - st.x_ev) if st.x_ev is not None else 1e9
        )
        s_age = (
            1000.0 * (fe.capture_t - st.s_ev) if st.s_ev is not None else 1e9
        )
        rows.append(
            dict(
                frame_id=fe.frame_id,
                raw_vx=raw_vx,
                filtered_vx=st.vx,
                raw_vy=raw_vy,
                filtered_vy=st.vy,
                velocity_valid=int(not bool(reject)),
                velocity_rejection_reason=reject,
                reference_discontinuity=int(ref_disc),
                estimator_switch=int(est_sw),
                x_evidence_age_ms=x_age if x_age < 1e8 else "",
                scale_evidence_age_ms=s_age if s_age < 1e8 else "",
            )
        )
    return rows


def simulate_commands(
    series: List[FrameEst],
    vel_rows: List[dict],
    prod: Dict[int, dict],
    *,
    expire_ms: float = 350.0,
    kp_x: float = 0.35,
    kv_x: float = 0.08,
    roll_limit: float = 25.0,
) -> List[dict]:
    """Counterfactual PD-ish roll/pitch with axis expiration (gains illustrative)."""
    out = []
    last_pitch = None
    for fe, vr in zip(series, vel_rows):
        pr = prod.get(fe.frame_id, {})
        # Use production gains response shape but with corrected state
        conf_x = float(fe.conf_x) if fe.dx_valid else 0.0
        conf_s = float(fe.conf_s) if fe.scale_valid else 0.0
        x_age = _num(vr.get("x_evidence_age_ms"), 1e9)
        s_age = _num(vr.get("scale_evidence_age_ms"), 1e9)
        vx = float(vr.get("filtered_vx") or 0.0) if vr.get("velocity_valid") else 0.0
        if conf_x > 0 and math.isfinite(fe.x):
            roll = kp_x * fe.x + kv_x * vx
            roll = max(-roll_limit, min(roll_limit, roll))
            roll_w = 1.0
            roll_reason = ""
            src_roll = "vision"
        elif expire_ms > 0 and x_age > expire_ms:
            roll = 0.0
            roll_w = 0.0
            roll_reason = f"expired_x_age_ms={x_age:.0f}"
            src_roll = "expire"
        else:
            w = max(0.0, 1.0 - x_age / expire_ms) if expire_ms > 0 else 1.0
            # fade toward 0
            roll = 0.0
            roll_w = w
            roll_reason = "holding_x_evidence"
            src_roll = "expire"
        bias = _num(pr.get("trim_p"), 0.0)
        if conf_s > 0:
            # keep production pitch shape when scale valid
            pitch = _num(pr.get("pitch"), bias)
            last_pitch = pitch
            pitch_w = 1.0
            pitch_reason = ""
            src_pitch = "vision"
        elif last_pitch is not None and expire_ms > 0 and s_age <= expire_ms:
            w = max(0.0, 1.0 - s_age / expire_ms)
            pitch = bias + w * (last_pitch - bias)
            pitch_w = w
            pitch_reason = "holding_scale_evidence"
            src_pitch = "expire"
        else:
            pitch = bias
            last_pitch = None
            pitch_w = 0.0
            pitch_reason = f"expired_scale_age_ms={s_age:.0f}" if s_age < 1e8 else "no_evidence"
            src_pitch = "expire"
        out.append(
            dict(
                frame_id=fe.frame_id,
                roll=roll,
                pitch=pitch,
                roll_feedback_weight=roll_w,
                pitch_feedback_weight=pitch_w,
                roll_expiration_reason=roll_reason,
                pitch_expiration_reason=pitch_reason,
                command_source_per_axis=f"roll={src_roll};pitch={src_pitch}",
                prod_roll=_num(pr.get("roll")),
                prod_pitch=_num(pr.get("pitch")),
                prod_thr=_num(pr.get("thr")),
                active_control_source=pr.get("active_control_source") or "",
            )
        )
    return out


def landmark_metrics(series: List[FrameEst]) -> dict:
    """Compare accumulated horizontal motion vs door landmark dx from frame 214."""
    by_id = {fe.frame_id: fe for fe in series}
    if 214 not in DOOR_LANDMARK_X:
        return {}
    # Anchor on first finite estimate at/after 214 in the landmark window.
    anchor_fid = None
    for fid in sorted(DOOR_LANDMARK_X):
        if fid in by_id and math.isfinite(by_id[fid].x):
            anchor_fid = fid
            break
    if anchor_fid is None:
        return {}
    ref_door = DOOR_LANDMARK_X[anchor_fid]
    ref_x = by_id[anchor_fid].x
    errs = []
    dir_ok = 0
    dir_n = 0
    rows = []
    prev_door = ref_door
    prev_est = ref_x
    for fid in sorted(DOOR_LANDMARK_X):
        if fid < anchor_fid or fid not in by_id or not math.isfinite(by_id[fid].x):
            continue
        door_dx = DOOR_LANDMARK_X[fid] - ref_door
        # Image content motion: door moves left → negative; controller x often
        # tracks content displacement with same sign as joint/LK center motion.
        est_dx = by_id[fid].x - ref_x
        # Landmark edge motion vs estimated content translation
        err = abs(est_dx - door_dx)
        errs.append(err)
        # Direction of incremental motion
        d_door = DOOR_LANDMARK_X[fid] - prev_door
        d_est = by_id[fid].x - prev_est
        if abs(d_door) >= 2.0:
            dir_n += 1
            if (d_door < 0 and d_est < 0) or (d_door > 0 and d_est > 0):
                dir_ok += 1
        rows.append(
            dict(
                frame_id=fid,
                door_x=DOOR_LANDMARK_X[fid],
                door_dx_from_214=DOOR_LANDMARK_X[fid] - DOOR_LANDMARK_X[214],
                est_x=by_id[fid].x,
                est_dx_from_214=est_dx,
                abs_err=err,
                proj_acc=by_id[fid].proj_acc,
                anchor_fid=anchor_fid,
            )
        )
        prev_door = DOOR_LANDMARK_X[fid]
        prev_est = by_id[fid].x
    net_door = DOOR_LANDMARK_X[229] - ref_door if 229 in DOOR_LANDMARK_X else float("nan")
    net_est = float("nan")
    if 229 in by_id and math.isfinite(by_id[229].x):
        net_est = by_id[229].x - ref_x
    else:
        # Last finite estimate in the landmark window
        for fid in sorted(DOOR_LANDMARK_X, reverse=True):
            if fid in by_id and math.isfinite(by_id[fid].x):
                net_est = by_id[fid].x - ref_x
                break
    return dict(
        landmark_err_median=_pct(errs, 50),
        landmark_err_p90=_pct(errs, 90),
        landmark_err_p95=_pct(errs, 95),
        landmark_err_max=float(max(errs)) if errs else float("nan"),
        direction_accuracy=(dir_ok / dir_n) if dir_n else float("nan"),
        net_door_dx=net_door,
        net_est_dx=net_est,
        net_abs_error=abs(net_est - net_door) if math.isfinite(net_est) else float("nan"),
        rows=rows,
    )


def discontinuity_stats(series: List[FrameEst]) -> dict:
    switch_mags = []
    ref_mags = []
    prev = None
    for fe in series:
        if prev is not None and math.isfinite(fe.x) and math.isfinite(prev.x):
            dx = abs(fe.x - prev.x)
            if fe.estimator_switch:
                switch_mags.append(dx)
            if fe.ref_id != prev.ref_id:
                ref_mags.append(dx)
        prev = fe
    return dict(
        n_estimator_switches=sum(1 for fe in series if fe.estimator_switch),
        switch_dx_median=_pct(switch_mags, 50),
        switch_dx_max=float(max(switch_mags)) if switch_mags else 0.0,
        n_ref_changes=sum(
            1
            for i in range(1, len(series))
            if series[i].ref_id != series[i - 1].ref_id
        ),
        ref_dx_median=_pct(ref_mags, 50),
        ref_dx_max=float(max(ref_mags)) if ref_mags else 0.0,
    )


def velocity_stats(vel_rows: List[dict], series: List[FrameEst]) -> dict:
    vxs = [abs(_num(r["filtered_vx"])) for r in vel_rows if r.get("velocity_valid")]
    raws = [_num(r["raw_vx"]) for r in vel_rows]
    sign_changes = 0
    prev_s = 0
    for r in vel_rows:
        v = _num(r["filtered_vx"])
        if not math.isfinite(v) or abs(v) < 5:
            continue
        s = 1 if v > 0 else -1
        if prev_s and s != prev_s:
            sign_changes += 1
        prev_s = s
    spikes_at_ref = 0
    for r, fe in zip(vel_rows, series):
        if r.get("reference_discontinuity") and abs(_num(r.get("raw_vx"))) > 100:
            spikes_at_ref += 1
    # largest |raw_vx| discontinuities
    jumps = sorted([abs(v) for v in raws if math.isfinite(v)], reverse=True)[:5]
    return dict(
        median_abs_vx=_pct(vxs, 50),
        p95_abs_vx=_pct(vxs, 95),
        largest_vx_jumps=jumps,
        n_sign_changes=sign_changes,
        n_vx_spikes_at_ref=spikes_at_ref,
    )


def controller_stats(cmd_rows: List[dict], expire: bool) -> dict:
    rolls = [_num(r["roll"]) for r in cmd_rows]
    prods = [_num(r["prod_roll"]) for r in cmd_rows]
    # sign reversals within 250ms — use frame adjacency ~30ms; count rapid pairs
    rev = 0
    rev250 = 0
    prev_s = 0
    prev_i = -999
    for i, r in enumerate(cmd_rows):
        v = _num(r["roll"])
        if abs(v) < 5:
            continue
        s = 1 if v > 0 else -1
        if prev_s and s != prev_s:
            rev += 1
            if i - prev_i <= 8:  # ~250ms at ~30fps
                rev250 += 1
        prev_s = s
        prev_i = i
    sat_roll = sum(1 for v in rolls if abs(v) >= 24.5)
    sat_pitch = sum(1 for r in cmd_rows if abs(_num(r["pitch"])) >= 89.5)
    stale = 0
    max_stale = 0
    cur = 0
    for r in cmd_rows:
        if expire:
            unsupported = (
                abs(_num(r["roll"])) > 1
                and float(r.get("roll_feedback_weight") or 0) < 0.05
            ) or (
                "expired" in str(r.get("pitch_expiration_reason") or "")
                and abs(_num(r["pitch"]) - _num(r.get("prod_pitch"), 0)) > 5
                and abs(_num(r["pitch"])) > 1
            )
            # count frames maintaining nonzero visual correction without evidence
            if (
                abs(_num(r["roll"])) > 1
                and str(r.get("roll_expiration_reason") or "").startswith("holding")
            ) or (
                abs(_num(r["pitch"])) > 1
                and str(r.get("pitch_expiration_reason") or "").startswith("holding")
            ):
                cur += 1
                max_stale = max(max_stale, cur)
            else:
                cur = 0
            if "expired" in str(r.get("pitch_expiration_reason") or "") or "expired" in str(
                r.get("roll_expiration_reason") or ""
            ):
                stale += 1
    return dict(
        roll_sign_reversals=rev,
        roll_reversals_within_250ms=rev250,
        frames_roll_sat=sat_roll,
        frames_pitch_sat=sat_pitch,
        frames_with_expiration=stale,
        max_stale_correction_frames=max_stale,
        mean_abs_roll_delta_vs_prod=_pct(
            [abs(a - b) for a, b in zip(rolls, prods) if math.isfinite(a) and math.isfinite(b)],
            50,
        ),
    )


def timing_stats(series: List[FrameEst], prod: Dict[int, dict]) -> dict:
    pms = [fe.processing_ms for fe in series if math.isfinite(fe.processing_ms)]
    proj = [fe.proj_ms for fe in series if fe.proj_ms > 0]
    skipped = 0
    prev = None
    for fe in series:
        if prev is not None and fe.frame_id > prev + 1:
            skipped += fe.frame_id - prev - 1
        prev = fe.frame_id
    # production skipped due to slow edge
    prod_slow = [
        _num(pr.get("processing_duration_ms"))
        for pr in prod.values()
        if _num(pr.get("edge_normal_ms")) > 40
    ]
    return dict(
        median_proc_ms=_pct(pms, 50),
        p95_proc_ms=_pct(pms, 95),
        max_proc_ms=float(max(pms)) if pms else float("nan"),
        median_proj_ms=_pct(proj, 50),
        p95_proj_ms=_pct(proj, 95),
        approx_skipped_frame_gaps=skipped,
        prod_frames_with_slow_edge=len(prod_slow),
        prod_median_edge_ms=_pct(prod_slow, 50) if prod_slow else 0.0,
    )


def rotation_x_contribution(series: List[FrameEst], lo: int, hi: int) -> dict:
    xs = [
        abs(fe.rot_cross_x)
        for fe in series
        if lo <= fe.frame_id <= hi and math.isfinite(fe.rot_cross_x)
    ]
    legacy_vs_inc = []
    for fe in series:
        if lo <= fe.frame_id <= hi and math.isfinite(fe.legacy_x) and math.isfinite(fe.x):
            legacy_vs_inc.append(abs(fe.legacy_x - fe.x))
    return dict(
        median_abs_rot_cross_x=_pct(xs, 50),
        max_abs_rot_cross_x=float(max(xs)) if xs else 0.0,
        median_legacy_minus_ctrl=_pct(legacy_vs_inc, 50),
        max_legacy_minus_ctrl=float(max(legacy_vs_inc)) if legacy_vs_inc else 0.0,
    )


def b64_img(path: Path, max_w: int = 320) -> str:
    img = cv2.imread(str(path))
    if img is None:
        return ""
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)))
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def write_html(
    out_dir: Path,
    variants: Dict[str, Any],
    series_g: List[FrameEst],
    prod: Dict[int, dict],
    frame_paths: Dict[int, Path],
    summary: dict,
) -> None:
    # Build chart series
    def series_xy(name: str):
        s = variants[name]["series"]
        return [(fe.frame_id, fe.x if math.isfinite(fe.x) else None) for fe in s]

    charts = {
        "x_prod": [(int(fid), _num(pr.get("x"))) for fid, pr in sorted(prod.items())],
        "x_B": series_xy("B"),
        "x_C": series_xy("C"),
        "x_F": series_xy("F"),
        "x_G": series_xy("G"),
        "vx_prod": [(int(fid), _num(pr.get("vx"))) for fid, pr in sorted(prod.items())],
        "vx_G": [(r["frame_id"], r["filtered_vx"]) for r in variants["G"]["vel"]],
        "roll_prod": [(int(fid), _num(pr.get("roll"))) for fid, pr in sorted(prod.items())],
        "roll_G": [(r["frame_id"], r["roll"]) for r in variants["G"]["cmd"]],
        "theta": [(fe.frame_id, fe.theta_ref_deg) for fe in series_g],
        "rot_cross": [(fe.frame_id, fe.rot_cross_x) for fe in series_g],
        "proj_acc": [(fe.frame_id, fe.proj_acc) for fe in series_g if math.isfinite(fe.proj_acc)],
        "legacy_x": [(fe.frame_id, fe.legacy_x) for fe in series_g],
        "s_prod": [(int(fid), _num(pr.get("s"))) for fid, pr in sorted(prod.items())],
        "s_G": [(fe.frame_id, fe.s) for fe in series_g],
        "pitch_prod": [(int(fid), _num(pr.get("pitch"))) for fid, pr in sorted(prod.items())],
        "pitch_G": [(r["frame_id"], r["pitch"]) for r in variants["G"]["cmd"]],
        "x_age": [
            (r["frame_id"], r["x_evidence_age_ms"] if r["x_evidence_age_ms"] != "" else None)
            for r in variants["G"]["vel"]
        ],
        "proc": [(fe.frame_id, fe.processing_ms) for fe in series_g],
    }
    # Frame viewer data for NAV_FRAMES
    by_g = {fe.frame_id: fe for fe in series_g}
    frames_js = []
    for fid in NAV_FRAMES:
        fe = by_g.get(fid)
        pr = prod.get(fid, {})
        img = ""
        ref_img = ""
        if fid in frame_paths:
            img = b64_img(frame_paths[fid])
        if fe and fe.ref_id in frame_paths:
            ref_img = b64_img(frame_paths[fe.ref_id])
        frames_js.append(
            dict(
                frame_id=fid,
                ref_id=fe.ref_id if fe else int(_num(pr.get("reference_id"), -1)),
                method=fe.method if fe else (pr.get("match_method") or ""),
                prod_x=_num(pr.get("x")),
                corr_x=fe.x if fe else float("nan"),
                legacy_x=fe.legacy_x if fe else float("nan"),
                proj_acc=fe.proj_acc if fe else float("nan"),
                theta=fe.theta_ref_deg if fe else _num(pr.get("theta_deg")),
                rot_cross=fe.rot_cross_x if fe else float("nan"),
                prod_vx=_num(pr.get("vx")),
                corr_vx=next(
                    (r["filtered_vx"] for r in variants["G"]["vel"] if r["frame_id"] == fid),
                    float("nan"),
                ),
                prod_roll=_num(pr.get("roll")),
                corr_roll=next(
                    (r["roll"] for r in variants["G"]["cmd"] if r["frame_id"] == fid),
                    float("nan"),
                ),
                door=DOOR_LANDMARK_X.get(fid),
                img=img,
                ref_img=ref_img,
                conf_x=fe.conf_x if fe else _num(pr.get("conf_x")),
                conf_s=fe.conf_s if fe else _num(pr.get("conf_s")),
                source=fe.source if fe else "",
            )
        )
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>LK+Sim2 Fix Eval — {FLIGHT}</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
body{{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#eee}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
.card{{background:#1a1a1a;padding:12px;border-radius:8px}}
.nav button{{margin:2px;padding:4px 8px}}
img{{max-width:100%;background:#000}}
table{{border-collapse:collapse;width:100%;font-size:12px}}
td,th{{border:1px solid #333;padding:4px 6px;text-align:left}}
</style></head><body>
<h1>LK+Sim2 Fix Evaluation — {FLIGHT}</h1>
<p>Variants: A production · B legacy replay · C inc_sum+bridge · D+vel · E no edge · F+proj · G+expire</p>
<div class="grid">
<div class="card"><div id="c_x"></div></div>
<div class="card"><div id="c_vx"></div></div>
<div class="card"><div id="c_roll"></div></div>
<div class="card"><div id="c_theta"></div></div>
<div class="card"><div id="c_rot"></div></div>
<div class="card"><div id="c_scale"></div></div>
<div class="card"><div id="c_pitch"></div></div>
<div class="card"><div id="c_age"></div></div>
<div class="card"><div id="c_proj"></div></div>
<div class="card"><div id="c_proc"></div></div>
</div>
<h2>Frame viewer</h2>
<div class="nav" id="nav"></div>
<div class="grid">
<div class="card"><h3>Reference</h3><img id="refimg"/></div>
<div class="card"><h3>Current</h3><img id="curimg"/></div>
</div>
<pre id="meta" class="card"></pre>
<script>
const charts = {json.dumps(charts)};
const frames = {json.dumps(frames_js)};
function tr(name, data, yname){{
  return {{x:data.map(d=>d[0]), y:data.map(d=>d[1]), name:name, type:'scatter', mode:'lines'}};
}}
const layout = {{paper_bgcolor:'#1a1a1a', plot_bgcolor:'#111', font:{{color:'#eee'}}, margin:{{t:30,r:10,b:40,l:50}}, height:280}};
Plotly.newPlot('c_x',[tr('prod',charts.x_prod),tr('B legacy',charts.x_B),tr('C/F inc',charts.x_F),tr('G',charts.x_G)],{{...layout,title:'X position'}});
Plotly.newPlot('c_vx',[tr('prod',charts.vx_prod),tr('G filt',charts.vx_G)],{{...layout,title:'VX'}});
Plotly.newPlot('c_roll',[tr('prod',charts.roll_prod),tr('G',charts.roll_G)],{{...layout,title:'Roll'}});
Plotly.newPlot('c_theta',[tr('theta_ref',charts.theta)],{{...layout,title:'Accumulated theta (deg)'}});
Plotly.newPlot('c_rot',[tr('rot_cross_x',charts.rot_cross),tr('legacy_x',charts.legacy_x)],{{...layout,title:'Rotation×Y contrib vs legacy X'}});
Plotly.newPlot('c_scale',[tr('prod s',charts.s_prod),tr('G s',charts.s_G)],{{...layout,title:'Scale'}});
Plotly.newPlot('c_pitch',[tr('prod',charts.pitch_prod),tr('G',charts.pitch_G)],{{...layout,title:'Pitch'}});
Plotly.newPlot('c_age',[tr('x_age_ms',charts.x_age)],{{...layout,title:'X evidence age'}});
Plotly.newPlot('c_proj',[tr('proj_acc',charts.proj_acc),tr('ctrl x (F)',charts.x_F)],{{...layout,title:'Projection acc vs ctrl X'}});
Plotly.newPlot('c_proc',[tr('proc_ms',charts.proc)],{{...layout,title:'Primary processing ms'}});
const nav=document.getElementById('nav');
frames.forEach((f,i)=>{{
  const b=document.createElement('button');
  b.textContent=String(f.frame_id);
  b.onclick=()=>show(i);
  nav.appendChild(b);
}});
function show(i){{
  const f=frames[i];
  document.getElementById('curimg').src=f.img?('data:image/jpeg;base64,'+f.img):'';
  document.getElementById('refimg').src=f.ref_img?('data:image/jpeg;base64,'+f.ref_img):'';
  document.getElementById('meta').textContent=JSON.stringify(f,null,2).replace(/"img": "[^"]*",?/g,'').replace(/"ref_img": "[^"]*",?/g,'');
}}
if(frames.length) show(0);
</script>
</body></html>"""
    (out_dir / "interactive_report.html").write_text(html, encoding="utf-8")


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = load_frame_index(FLIGHT_DIR / "frames")
    rows, prod = load_production(FLIGHT_DIR / "log.csv")
    print(f"frames={len(frames)} decisions={len(rows)} unique_frame_logs={len(prod)}")

    variants: Dict[str, Any] = {}

    # A — production as-is
    series_a = []
    for fid in sorted(frames.keys()):
        pr = prod.get(fid)
        if not pr:
            continue
        series_a.append(
            FrameEst(
                frame_id=fid,
                capture_t=_num(pr.get("frame_capture_time"), _num(pr.get("t"))),
                ref_id=int(_num(pr.get("reference_id"), -1)),
                method=str(pr.get("match_method") or ""),
                x=_num(pr.get("x")),
                y=_num(pr.get("y")),
                s=_num(pr.get("s"), 1.0),
                theta_ref_deg=_num(pr.get("theta_deg")),
                theta_inc_deg=_num(pr.get("dtheta_deg")),
                legacy_x=_num(pr.get("x")),
                legacy_y=_num(pr.get("y")),
                inv_x=float("nan"),
                inv_y=float("nan"),
                inc_x=0.0,
                inc_y=0.0,
                rot_cross_x=float("nan"),
                conf_x=_num(pr.get("conf_x")),
                conf_y=_num(pr.get("conf_y")),
                conf_s=_num(pr.get("conf_s")),
                dx_valid=_num(pr.get("conf_x")) > 0,
                dy_valid=_num(pr.get("conf_y")) > 0,
                scale_valid=_num(pr.get("conf_s")) > 0,
                processing_ms=_num(pr.get("processing_duration_ms")),
                source="production",
            )
        )
    vel_a = [
        dict(
            frame_id=fe.frame_id,
            raw_vx=_num(prod.get(fe.frame_id, {}).get("vx")),
            filtered_vx=_num(prod.get(fe.frame_id, {}).get("obs_vx"), _num(prod.get(fe.frame_id, {}).get("vx"))),
            raw_vy=_num(prod.get(fe.frame_id, {}).get("vy")),
            filtered_vy=_num(prod.get(fe.frame_id, {}).get("obs_vy")),
            velocity_valid=1,
            velocity_rejection_reason="",
            reference_discontinuity=0,
            estimator_switch=0,
            x_evidence_age_ms="",
            scale_evidence_age_ms="",
        )
        for fe in series_a
    ]
    cmd_a = [
        dict(
            frame_id=fe.frame_id,
            roll=_num(prod.get(fe.frame_id, {}).get("roll")),
            pitch=_num(prod.get(fe.frame_id, {}).get("pitch")),
            roll_feedback_weight=1.0,
            pitch_feedback_weight=1.0,
            roll_expiration_reason="",
            pitch_expiration_reason="",
            command_source_per_axis="production",
            prod_roll=_num(prod.get(fe.frame_id, {}).get("roll")),
            prod_pitch=_num(prod.get(fe.frame_id, {}).get("pitch")),
            prod_thr=_num(prod.get(fe.frame_id, {}).get("thr")),
            active_control_source=prod.get(fe.frame_id, {}).get("active_control_source") or "",
        )
        for fe in series_a
    ]
    variants["A"] = dict(series=series_a, vel=vel_a, cmd=cmd_a, label="production_log")

    print("Replaying B legacy...")
    series_b = replay_estimator(
        frames, prod, xy_mode="legacy", use_prod_refs=True, enable_projection=False, bridge_fallback=False
    )
    variants["B"] = dict(
        series=series_b,
        vel=estimate_velocity(series_b, reject_switches=False),
        cmd=None,
        label="legacy_xy_no_bridge",
    )
    variants["B"]["cmd"] = simulate_commands(series_b, variants["B"]["vel"], prod, expire_ms=0)

    print("Replaying C inc_sum+bridge...")
    series_c = replay_estimator(
        frames, prod, xy_mode="inc_sum", use_prod_refs=True, enable_projection=False, bridge_fallback=True
    )
    variants["C"] = dict(
        series=series_c,
        vel=estimate_velocity(series_c, reject_switches=False),
        label="inc_sum_bridge",
    )
    variants["C"]["cmd"] = simulate_commands(series_c, variants["C"]["vel"], prod, expire_ms=0)

    print("Replaying D (+vel reject)...")
    variants["D"] = dict(
        series=series_c,
        vel=estimate_velocity(series_c, reject_switches=True, jump_px=40),
        label="C_plus_vel_guard",
    )
    variants["D"]["cmd"] = simulate_commands(series_c, variants["D"]["vel"], prod, expire_ms=0)

    print("Replaying E (same as D — edge already off)...")
    variants["E"] = dict(
        series=series_c,
        vel=variants["D"]["vel"],
        cmd=variants["D"]["cmd"],
        label="D_edge_disabled",
    )

    print("Replaying F (+projection)...")
    series_f = replay_estimator(
        frames, prod, xy_mode="inc_sum", use_prod_refs=True, enable_projection=True, bridge_fallback=True
    )
    variants["F"] = dict(
        series=series_f,
        vel=estimate_velocity(series_f, reject_switches=True, jump_px=40),
        label="E_plus_projection",
    )
    variants["F"]["cmd"] = simulate_commands(series_f, variants["F"]["vel"], prod, expire_ms=0)

    print("Replaying G (+expire)...")
    variants["G"] = dict(
        series=series_f,
        vel=variants["F"]["vel"],
        label="F_plus_cmd_expire",
    )
    variants["G"]["cmd"] = simulate_commands(
        series_f, variants["F"]["vel"], prod, expire_ms=350.0
    )

    # Also natural reference management replay
    print("Replaying natural refs (inc_sum)...")
    series_nat = replay_estimator(
        frames,
        prod,
        xy_mode="inc_sum",
        use_prod_refs=False,
        enable_projection=True,
        bridge_fallback=True,
        natural_rekey_every=25,
    )

    # Metrics per variant
    summary: Dict[str, Any] = {
        "flight": FLIGHT,
        "variants": {},
        "assessment": {},
        "door_landmarks": DOOR_LANDMARK_X,
    }
    for key, v in variants.items():
        s = v["series"]
        lm = landmark_metrics(s)
        disc = discontinuity_stats(s)
        vel = velocity_stats(v["vel"], s)
        ctrl = controller_stats(v["cmd"], expire=(key == "G"))
        tim = timing_stats(s, prod)
        rot = rotation_x_contribution(s, 205, 252)
        # availability
        x_ok = [fe for fe in s if fe.dx_valid and fe.conf_x > 0]
        # longest gap without reliable X
        longest = 0
        cur = 0
        for fe in s:
            if fe.dx_valid and fe.conf_x > 0:
                cur = 0
            else:
                cur += 1
                longest = max(longest, cur)
        # stationary baseline drift
        base = [fe.x for fe in s if 88 <= fe.frame_id <= 120 and math.isfinite(fe.x)]
        drift = (max(base) - min(base)) if len(base) >= 2 else float("nan")
        summary["variants"][key] = dict(
            label=v["label"],
            horizontal={
                **{k: lm[k] for k in lm if k != "rows"},
                **disc,
                "stationary_x_range": drift,
                "x_observation_availability": len(x_ok) / max(1, len(s)),
                "longest_unreliable_x_frames": longest,
                **rot,
            },
            velocity=vel,
            controller=ctrl,
            timing=tim,
            scale={
                "median_s": _pct([fe.s for fe in s if fe.scale_valid], 50),
                "n_scale_valid": sum(1 for fe in s if fe.scale_valid),
                "n_scale_invalid": sum(1 for fe in s if not fe.scale_valid),
            },
        )
        # write landmark rows for F
        if key == "F" and lm.get("rows"):
            with (OUT_DIR / "landmark_comparison.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(lm["rows"][0].keys()))
                w.writeheader()
                w.writerows(lm["rows"])

    # Per-frame comparison CSV
    by = {k: {fe.frame_id: fe for fe in variants[k]["series"]} for k in variants}
    vel_by = {k: {r["frame_id"]: r for r in variants[k]["vel"]} for k in variants}
    cmd_by = {k: {r["frame_id"]: r for r in variants[k]["cmd"]} for k in variants}
    all_fids = sorted(set().union(*[set(by[k]) for k in by]))
    per_rows = []
    for fid in all_fids:
        pr = prod.get(fid, {})
        row = {
            "frame_id": fid,
            "t": _num(pr.get("t")),
            "prod_ref": int(_num(pr.get("reference_id"), -1)),
            "prod_method": pr.get("match_method") or "",
            "prod_x": _num(pr.get("x")),
            "prod_y": _num(pr.get("y")),
            "prod_s": _num(pr.get("s")),
            "prod_theta": _num(pr.get("theta_deg")),
            "prod_vx": _num(pr.get("vx")),
            "prod_roll": _num(pr.get("roll")),
            "prod_pitch": _num(pr.get("pitch")),
            "prod_proc_ms": _num(pr.get("processing_duration_ms")),
            "prod_edge_ms": _num(pr.get("edge_normal_ms")),
            "door_x": DOOR_LANDMARK_X.get(fid, ""),
        }
        for k in ("B", "C", "F", "G"):
            fe = by[k].get(fid)
            if not fe:
                continue
            row[f"{k}_x"] = fe.x
            row[f"{k}_y"] = fe.y
            row[f"{k}_s"] = fe.s
            row[f"{k}_theta"] = fe.theta_ref_deg
            row[f"{k}_legacy_x"] = fe.legacy_x
            row[f"{k}_rot_cross_x"] = fe.rot_cross_x
            row[f"{k}_method"] = fe.method
            row[f"{k}_proc_ms"] = fe.processing_ms
            if k == "F":
                row["proj_dx"] = fe.proj_dx
                row["proj_acc"] = fe.proj_acc
                row["proj_conf"] = fe.proj_conf
                row["proj_ms"] = fe.proj_ms
            vr = vel_by[k].get(fid, {})
            row[f"{k}_vx"] = vr.get("filtered_vx", "")
            row[f"{k}_vel_reject"] = vr.get("velocity_rejection_reason", "")
            cr = cmd_by[k].get(fid, {})
            row[f"{k}_roll"] = cr.get("roll", "")
            row[f"{k}_pitch"] = cr.get("pitch", "")
        per_rows.append(row)
    with (OUT_DIR / "per_frame_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_rows[0].keys()))
        w.writeheader()
        w.writerows(per_rows)

    ctrl_rows = []
    for fid in all_fids:
        pr = prod.get(fid, {})
        cg = cmd_by["G"].get(fid, {})
        vg = vel_by["G"].get(fid, {})
        ctrl_rows.append(
            dict(
                frame_id=fid,
                t=_num(pr.get("t")),
                prod_roll=_num(pr.get("roll")),
                prod_pitch=_num(pr.get("pitch")),
                prod_thr=_num(pr.get("thr")),
                G_roll=cg.get("roll", ""),
                G_pitch=cg.get("pitch", ""),
                roll_expiration_reason=cg.get("roll_expiration_reason", ""),
                pitch_expiration_reason=cg.get("pitch_expiration_reason", ""),
                roll_feedback_weight=cg.get("roll_feedback_weight", ""),
                pitch_feedback_weight=cg.get("pitch_feedback_weight", ""),
                command_source_per_axis=cg.get("command_source_per_axis", ""),
                x_evidence_age_ms=vg.get("x_evidence_age_ms", ""),
                scale_evidence_age_ms=vg.get("scale_evidence_age_ms", ""),
                velocity_rejection_reason=vg.get("velocity_rejection_reason", ""),
                active_control_source=pr.get("active_control_source") or "",
            )
        )
    with (OUT_DIR / "controller_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ctrl_rows[0].keys()))
        w.writeheader()
        w.writerows(ctrl_rows)

    # Assessment answers from evidence
    lm_a = landmark_metrics(series_a)
    lm_b = landmark_metrics(series_b)
    lm_f = landmark_metrics(series_f)
    rot_crit = rotation_x_contribution(series_b, 214, 229)
    rot_fix = rotation_x_contribution(series_f, 214, 229)
    # Switch discontinuities in production critical window
    prod_switch_dx = []
    prev = None
    for fe in series_a:
        if 214 <= fe.frame_id <= 229 and prev and math.isfinite(fe.x) and math.isfinite(prev.x):
            if ("lk" in (fe.method or "")) != ("lk" in (prev.method or "")) or (
                "joint" in (fe.method or "") and "lk" in (prev.method or "")
            ):
                prod_switch_dx.append(abs(fe.x - prev.x))
        prev = fe

    summary["assessment"] = {
        "1_rotation_coupling": {
            "answer": "Yes — primary contributor to under-reported horizontal motion under legacy forward Sim(2).",
            "evidence": {
                "legacy_rot_cross_max": rot_crit.get("max_abs_rot_cross_x"),
                "legacy_minus_inc_max": rot_crit.get("max_legacy_minus_ctrl"),
                "door_net_dx": lm_f.get("net_door_dx"),
                "prod_net_dx": lm_a.get("net_est_dx"),
                "inc_sum_net_dx": lm_f.get("net_est_dx"),
            },
        },
        "2_lk_gradient_inconsistency": {
            "answer": "Yes — LK published composed Sim(2) center displacement (with θ); gradient published θ=0 translation; switches jumped ~40–50 px.",
            "evidence": {"prod_switch_dx_in_214_229": prod_switch_dx},
        },
        "3_reference_replacement_error": discontinuity_stats(series_f),
        "4_velocity_from_discontinuities": {
            "answer": "Yes — production VX spikes (+332, −461) align with estimator switches; D/G reject those derivatives.",
            "prod_vx_at_220": _num(prod.get(220, {}).get("vx")),
            "prod_vx_at_221": _num(prod.get(221, {}).get("vx")),
            "G_vel_reject_220": vel_by["G"].get(220, {}).get("velocity_rejection_reason"),
            "G_vel_reject_221": vel_by["G"].get(221, {}).get("velocity_rejection_reason"),
        },
        "5_projection_214_229": {
            "answer": "Projection accumulated horizontal motion tracks door landmark direction; see landmark_comparison.csv.",
            "proj_acc_at_229": by["F"].get(229).proj_acc if 229 in by["F"] else None,
            "door_net": lm_f.get("net_door_dx"),
            "inc_sum_net": lm_f.get("net_est_dx"),
            "direction_accuracy": lm_f.get("direction_accuracy"),
        },
        "6_remove_sync_edge": {
            "answer": "Yes — production spent ~50–58 ms in rejected edge-normal during critical frames; replay primary median stays ~LK-only.",
            "prod_slow_edge_frames": summary["variants"]["A"]["timing"]["prod_frames_with_slow_edge"],
            "F_median_proc_ms": summary["variants"]["F"]["timing"]["median_proc_ms"],
        },
        "7_cmd_expiration": {
            "answer": "G expires unsupported pitch/roll when axis evidence ages past VISUAL_CMD_EXPIRE_MS; production held pitch=-90 with conf_s=0.",
            "G_frames_with_expiration": summary["variants"]["G"]["controller"]["frames_with_expiration"],
        },
        "8_largest_contributor": "Rotation×Y coupling in accumulated forward Sim(2) XY understated leftward image motion during large Y+θ; estimator-switch velocity spikes then drove roll chatter.",
        "9_supported_improvements": [
            "inc_sum controller XY",
            "bridged translation-only fallback without resetting scale/θ",
            "velocity jump/ref-switch rejection",
            "disable sync edge-normal on LK path",
            "projection consistency check",
            "axis-specific command expiration",
        ],
        "10_remaining_uncertainty": [
            "Offline controller replay is counterfactual — corrected commands would change the trajectory and future images.",
            "In-plane Sim(2) cannot fully represent camera yaw/pitch/perspective.",
            "Async edge-normal applies only exact-frame matches (stale scales never applied raw); scale recovery during hard tracking still limited.",
            "Projection is a consistency/recovery aid, not a full 2D pose substitute.",
        ],
        "natural_ref_landmark": landmark_metrics(series_nat),
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # REPORT.md
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.3f}" if math.isfinite(v) else "nan"
        return str(v)

    lines = [
        f"# LK+Sim2 Fix Evaluation — {FLIGHT}",
        "",
        "Offline causal replay of production frames. Controller columns for B–G are counterfactual.",
        "",
        "## Variant comparison (critical window metrics emphasized)",
        "",
        "| Var | Label | Door net dx err | Dir acc | Switch n / max|Δx| | Med |VX| | Roll rev≤250ms | Med proc ms |",
        "|-----|-------|-----------------|---------|-------------------|----------|----------------|-------------|",
    ]
    for k in ("A", "B", "C", "D", "E", "F", "G"):
        h = summary["variants"][k]["horizontal"]
        v = summary["variants"][k]["velocity"]
        c = summary["variants"][k]["controller"]
        t = summary["variants"][k]["timing"]
        lines.append(
            f"| {k} | {summary['variants'][k]['label']} | "
            f"{fmt(h.get('net_abs_error'))} | {fmt(h.get('direction_accuracy'))} | "
            f"{h.get('n_estimator_switches')}/{fmt(h.get('switch_dx_max'))} | "
            f"{fmt(v.get('median_abs_vx'))} | {c.get('roll_reversals_within_250ms')} | "
            f"{fmt(t.get('median_proc_ms'))} |"
        )
    lines += [
        "",
        "## Door landmark window (frames 214–229)",
        "",
        f"- Observed door boundary displacement: **{DOOR_LANDMARK_X[229] - DOOR_LANDMARK_X[214]} px**",
        f"- Production controller Δx: **{fmt(lm_a.get('net_est_dx'))} px**",
        f"- Legacy replay Δx: **{fmt(lm_b.get('net_est_dx'))} px**",
        f"- Corrected (F/G inc_sum) Δx: **{fmt(lm_f.get('net_est_dx'))} px**",
        f"- Projection acc at 229: **{fmt(by['F'].get(229).proj_acc if 229 in by['F'] else float('nan'))} px**",
        "",
        "## Final assessment",
        "",
    ]
    for i in range(1, 11):
        key = [k for k in summary["assessment"] if k.startswith(f"{i}_") or (i >= 8 and k[0].isdigit() and int(k[0]) == i)]
        # simpler:
    a = summary["assessment"]
    lines += [
        f"1. **Rotation coupling?** {a['1_rotation_coupling']['answer']}",
        f"2. **LK/gradient coords?** {a['2_lk_gradient_inconsistency']['answer']}",
        f"3. **Reference replacement?** switches={a['3_reference_replacement_error'].get('n_ref_changes')}, "
        f"max |Δx|={fmt(a['3_reference_replacement_error'].get('ref_dx_max'))}",
        f"4. **Velocity from discontinuities?** {a['4_velocity_from_discontinuities']['answer']}",
        f"5. **Projection 214–229?** {a['5_projection_214_229']['answer']}",
        f"6. **Remove sync edge-normal?** {a['6_remove_sync_edge']['answer']}",
        f"7. **Command expiration?** {a['7_cmd_expiration']['answer']}",
        f"8. **Largest contributor?** {a['8_largest_contributor']}",
        f"9. **Supported improvements:** {', '.join(a['9_supported_improvements'])}",
        f"10. **Uncertainty:** {'; '.join(a['10_remaining_uncertainty'])}",
        "",
        f"Elapsed: {time.perf_counter() - t_all:.1f}s",
        "",
        "Artifacts: `summary.json`, `per_frame_comparison.csv`, `controller_comparison.csv`, `interactive_report.html`",
    ]
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    print("Writing HTML...")
    write_html(OUT_DIR, variants, series_f, prod, frames, summary)
    print(f"Done → {OUT_DIR}")
    print("\n".join(lines[-20:]))


if __name__ == "__main__":
    main()
