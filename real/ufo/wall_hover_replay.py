"""Offline replay for wall_hover — perception audit + deterministic FlightCore.

  python wall_hover_replay.py --mode both --start-mode auto --processing-model fixed
  python wall_hover_replay.py --mode deterministic --flight 153420 --start-mode post-arm
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2

from wall_hover_core import (
    ARM_TOTAL_S,
    CONTROL_PERIOD_S,
    ExternalEvents,
    FlightConfig,
    FlightCore,
    Phase,
    make_flight_config,
)
from wall_hover_vision import (
    OriginalHardRekeyTracker,
    PoseMode,
    ReferenceTracker,
    TrackingState,
)
import wall_hover

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MATCHER = os.path.join(HERE, "wall_flow_v3.py")
RESULTS = os.path.join(HERE, "results", "20261214")
DEFAULT_FLIGHTS = ["101247", "130440", "133103", "133138", "153420", "180637"]
FRAME_RE = re.compile(r"_t(\d+\.\d+)\.jpg$")

# Historical console flights start after arming (recording clock begins at flight start).
HISTORICAL_POST_ARM = frozenset(DEFAULT_FLIGHTS)


def na(x):
    return "N/A" if x is None else x


def load_frames(flight_id: str) -> List[Tuple[float, str, Any]]:
    folder = os.path.join(RESULTS, f"20261214-{flight_id}-wallhover-frames")
    paths = sorted(glob.glob(os.path.join(folder, "*.jpg")))
    out = []
    for p in paths:
        m = FRAME_RE.search(os.path.basename(p))
        if not m:
            continue
        t = float(m.group(1))
        im = cv2.imread(p)
        if im is None:
            continue
        out.append((t, p, im))
    return out


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def percentile(xs: List[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[i]


def _stats(xs: List[float]) -> Dict[str, float]:
    if not xs:
        return dict(med=float("nan"), p95=float("nan"), mx=float("nan"))
    return dict(med=statistics.median(xs), p95=percentile(xs, 95), mx=max(xs))


# ---------------------------------------------------------------------------
# Vision worker queue model (P1.1 / P1.3)
# ---------------------------------------------------------------------------

@dataclass
class SimFrame:
    fid: int
    capture_t: float
    payload: Any


@dataclass
class SimCompleted:
    fid: int
    capture_t: float
    ready_t: float
    snap: Any
    proc_s: float


@dataclass
class VisionSimWorker:
    """Models: busy processing one frame; latest waiting frame; completed mailbox.

    processing tuple: (frame, start_t, ready_t, optional_precomputed_snap)
    Each in-flight frame carries its own ready_t — mutating default proc_s never
    retimes a previously scheduled completion.
    """

    proc_s: float = 0.04
    processing: Optional[Tuple[SimFrame, float, float, Any]] = None
    waiting: Optional[SimFrame] = None
    mailbox: Optional[SimCompleted] = None
    latest_completed: Optional[SimCompleted] = None
    last_consumed_fid: int = -1
    frames_received: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    measurements_completed: int = 0
    measurements_consumed: int = 0
    measurements_superseded: int = 0
    dropped_fids: List[int] = field(default_factory=list)
    processed_fids: List[int] = field(default_factory=list)
    consumed_fids: List[int] = field(default_factory=list)
    process_fn: Optional[Any] = None  # (fid, capture_t, payload) -> snap
    # Optional: (fid, capture_t, payload, now) -> (snap, proc_s). Used by measured model.
    eager_process_fn: Optional[Any] = None
    # Optional: fid -> proc_s for recorded model (missing keys raise).
    recorded_proc_s: Optional[Dict[int, float]] = None

    def _proc_for(self, fid: int) -> float:
        if self.recorded_proc_s is not None:
            if fid not in self.recorded_proc_s:
                raise KeyError(f"recorded processing trace missing frame id {fid}")
            return float(self.recorded_proc_s[fid])
        return float(self.proc_s)

    def _start_processing(self, fr: SimFrame, now: float) -> None:
        snap = None
        if self.eager_process_fn is not None:
            snap, proc = self.eager_process_fn(fr.fid, fr.capture_t, fr.payload, now)
            ready = now + max(1e-6, float(proc))
        else:
            proc = self._proc_for(fr.fid)
            ready = now + max(1e-6, float(proc))
        self.processing = (fr, now, ready, snap)

    def on_frame(self, fid: int, capture_t: float, now: float, frame_payload: Any) -> None:
        self.frames_received += 1
        fr = SimFrame(fid=fid, capture_t=capture_t, payload=frame_payload)
        if self.processing is None:
            self._start_processing(fr, now)
        else:
            if self.waiting is not None:
                self.frames_dropped += 1
                self.dropped_fids.append(self.waiting.fid)
            self.waiting = fr

    def _finish(self, now: float) -> None:
        if self.processing is None:
            return
        fr, start, ready, pre_snap = self.processing
        if now + 1e-12 < ready:
            return
        snap = pre_snap
        if snap is None and self.process_fn is not None:
            snap = self.process_fn(fr.fid, fr.capture_t, fr.payload)
        proc = ready - start
        done = SimCompleted(fid=fr.fid, capture_t=fr.capture_t, ready_t=ready, snap=snap, proc_s=proc)
        self.frames_processed += 1
        self.processed_fids.append(fr.fid)
        self.measurements_completed += 1
        if self.mailbox is not None and self.mailbox.fid != self.last_consumed_fid:
            self.measurements_superseded += 1
        self.mailbox = done
        self.latest_completed = done
        self.processing = None
        if self.waiting is not None:
            nxt = self.waiting
            self.waiting = None
            self._start_processing(nxt, now)

    def poll_completed(self, now: float) -> Optional[SimCompleted]:
        guard = 0
        while self.processing is not None and guard < 8:
            _fr, _start, ready, _snap = self.processing
            if now + 1e-12 < ready:
                break
            self._finish(now)
            guard += 1
        return self.mailbox

    def mailbox_peek(self) -> Optional[SimCompleted]:
        return self.mailbox

    def consume_new(self) -> Optional[SimCompleted]:
        if self.mailbox is None:
            return None
        if self.mailbox.fid == self.last_consumed_fid:
            return None
        self.last_consumed_fid = self.mailbox.fid
        self.measurements_consumed += 1
        self.consumed_fids.append(self.mailbox.fid)
        return self.mailbox

    def accounting_ok(self) -> bool:
        leftover = (1 if self.processing else 0) + (1 if self.waiting else 0)
        return self.frames_received == self.frames_processed + self.frames_dropped + leftover


def run_perception(frames, matcher, *, offline_deterministic: bool = True) -> Dict:
    tr = ReferenceTracker(matcher, offline_ignore_match_budget=offline_deterministic)
    if len(frames) < 2:
        return {}
    t0, _, im0 = frames[0]
    ok, n, _ = tr.lock_origin(im0, 0.0)
    if not ok:
        return dict(origin_ok=False, origin_features=n, raw_valid_pct=0.0, absolute_pct=0.0)

    valid = abs_n = rel_n = total = 0
    proc = []
    first_abs_loss_t = None
    continuous_abs_s = 0.0
    abs_run_start = 0.0
    in_abs = True
    first_abs_relocalize_t = None
    longest_rel_only = 0.0
    rel_run = 0.0
    longest_lost = 0.0
    lost_run = 0.0
    prev_t = t0
    longest_abs_run = 0.0

    for t, _p, im in frames[1:]:
        total += 1
        dt = max(0.0, t - prev_t)
        prev_t = t
        snap = tr.process_frame(im, t - t0)
        mm = snap.measurement
        proc.append(mm.processing_duration_ms)
        if mm.valid and mm.pose_mode == PoseMode.ABSOLUTE and mm.absolute_to_origin:
            valid += 1
            abs_n += 1
            if not in_abs:
                # Relocalization = absolute after a prior loss (not the initial lock streak)
                if first_abs_loss_t is not None and first_abs_relocalize_t is None:
                    first_abs_relocalize_t = t - t0
                in_abs = True
                abs_run_start = t - t0
            longest_abs_run = max(longest_abs_run, (t - t0) - abs_run_start)
            continuous_abs_s = longest_abs_run
            rel_run = lost_run = 0.0
        elif mm.valid and mm.pose_mode == PoseMode.RELATIVE:
            valid += 1
            rel_n += 1
            if in_abs:
                if first_abs_loss_t is None:
                    first_abs_loss_t = t - t0
                    continuous_abs_s = max(continuous_abs_s, t - t0)
                in_abs = False
            rel_run += dt
            longest_rel_only = max(longest_rel_only, rel_run)
            lost_run = 0.0
        else:
            if in_abs:
                if first_abs_loss_t is None:
                    first_abs_loss_t = t - t0
                    continuous_abs_s = max(continuous_abs_s, t - t0)
                in_abs = False
            lost_run += dt
            longest_lost = max(longest_lost, lost_run)

    if in_abs:
        continuous_abs_s = max(continuous_abs_s, frames[-1][0] - t0)

    return dict(
        mode="perception",
        frames=len(frames),
        origin_ok=True,
        origin_features=n,
        raw_valid_pct=pct(valid, max(1, total)),
        absolute_pct=pct(abs_n, max(1, total)),
        relative_pct=pct(rel_n, max(1, total)),
        fresh_usable_abs_pct=pct(abs_n, max(1, total)),
        proc=_stats(proc),
        first_abs_loss_s=na(first_abs_loss_t),
        continuous_abs_from_init_s=continuous_abs_s,
        longest_abs_interval_s=continuous_abs_s,
        first_abs_relocalize_s=na(first_abs_relocalize_t),
        longest_relative_only_s=longest_rel_only,
        longest_tracking_loss_s=longest_lost,
        soft_rekeys=tr.soft_rekeys,
        recovered_absolute=tr.recovered_matches,
        hover_declarations="N/A",
        false_hover_declarations="N/A",
        origin_geometrically_observable_after_loss="unlikely" if (first_abs_loss_t is not None and first_abs_relocalize_t is None) else "unknown",
        recovery_blocked_by_budget="N/A (no redesign; see soft_rekeys/recovered_absolute)",
        note=(
            "absolute breaks early when origin leaves view; relative≠absolute; "
            "no absolute recovery observed after first loss on these recordings"
            if first_abs_relocalize_t is None and first_abs_loss_t is not None
            else "absolute localization diagnostic"
        ),
    )


def run_perception_original(frames, matcher) -> Dict:
    tr = OriginalHardRekeyTracker(matcher)
    if not frames:
        return {}
    tr.lock(frames[0][2])
    synth = 0
    for _t, _p, im in frames[1:]:
        m = tr.update(im)
        if m.get("synthetic"):
            synth += 1
    return dict(
        mode="perception_original",
        raw_valid_pct=pct(tr.valid_count, max(1, tr.total)),
        hard_resets=tr.hard_resets,
        synthetic_ok_frames=synth,
        proc=_stats(tr.process_ms),
        hover_declarations="N/A",
        false_hover_declarations="N/A",
    )


def resolve_start_mode(flight_id: str, start_mode: str) -> Tuple[str, str]:
    if start_mode == "full":
        return "full", "explicit full timeline"
    if start_mode == "post-arm":
        return "post-arm", "explicit post-arm init"
    # auto
    if flight_id in HISTORICAL_POST_ARM:
        return "post-arm", "historical recording starts after arming (console flight clock)"
    return "full", "unknown recording; default full"


def load_recorded_proc_trace(path: str) -> Dict[int, float]:
    """Load {frame_id: proc_seconds} or list of {id, proc_ms|proc_s} entries."""
    import json

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out: Dict[int, float] = {}
    if isinstance(raw, dict) and "frames" in raw:
        raw = raw["frames"]
    if isinstance(raw, dict):
        for k, v in raw.items():
            out[int(k)] = float(v) if float(v) < 10 else float(v) / 1000.0
        return out
    if isinstance(raw, list):
        for i, item in enumerate(raw):
            if isinstance(item, (int, float)):
                out[i] = float(item) if float(item) < 10 else float(item) / 1000.0
            else:
                fid = int(item.get("id", item.get("fid", i)))
                if "proc_s" in item:
                    out[fid] = float(item["proc_s"])
                elif "proc_ms" in item:
                    out[fid] = float(item["proc_ms"]) / 1000.0
                else:
                    raise ValueError(f"trace entry missing proc_s/proc_ms: {item}")
        return out
    raise ValueError(f"unsupported recorded trace format in {path}")


def run_deterministic_controller(
    frames,
    matcher,
    *,
    flight_id: str = "",
    start_mode: str = "auto",
    processing_model: str = "fixed",
    fixed_proc_s: float = 0.04,
    recorded_trace_path: Optional[str] = None,
    event_trace: bool = False,
    offline_deterministic: bool = True,
) -> Dict:
    if len(frames) < 2:
        return {}
    if fixed_proc_s <= 0:
        raise ValueError(f"fixed_proc_s must be > 0, got {fixed_proc_s}")

    mode, mode_why = resolve_start_mode(flight_id, start_mode)
    ctrl = wall_hover.WallHoverControl(pitch_bias=0, trim=(0, 0, 0))
    cfg = make_flight_config(
        want_fly=True,
        hold_secs=30.0,
        persist_trim=False,
        debug_roll_zero=False,
    )
    core = FlightCore(ctrl, cfg, fence_fn=wall_hover.fence)
    tracker = ReferenceTracker(matcher, offline_ignore_match_budget=offline_deterministic)

    t0_rec = frames[0][0]
    V0 = 0.0
    v_t = V0
    core.begin(v_t)

    ages_at_consumption: List[float] = []
    ages_cached: List[float] = []
    proc: List[float] = []
    phase_time = {p.value: 0.0 for p in Phase}
    last_phase = core.state.phase
    last_phase_t = v_t
    control_ticks = 0
    max_ctrl_compute_s = 0.0
    mock_tx: List[Dict[str, Any]] = []
    land_initiation_t = None
    trace: List[str] = []
    frames_arrived_since_ctrl: List[float] = []  # capture times

    def process_fn(fid, capture_t, payload):
        snap = tracker.process_frame(payload, capture_t)
        proc.append(snap.measurement.processing_duration_ms)
        return snap

    recorded_map = None
    effective_proc = fixed_proc_s
    if processing_model == "fixed":
        worker = VisionSimWorker(proc_s=fixed_proc_s, process_fn=process_fn)
    elif processing_model == "recorded":
        if not recorded_trace_path:
            raise ValueError("processing-model=recorded requires --recorded-trace PATH")
        recorded_map = load_recorded_proc_trace(recorded_trace_path)
        worker = VisionSimWorker(proc_s=fixed_proc_s, process_fn=process_fn, recorded_proc_s=recorded_map)
        effective_proc = "per-frame-trace"
    elif processing_model == "measured":
        def eager(fid, capture_t, payload, now, _tr=tracker, _proc=proc):
            t1 = time.monotonic()
            snap = _tr.process_frame(payload, capture_t)
            dt = max(0.001, time.monotonic() - t1)
            _proc.append(1000.0 * dt)
            return snap, dt

        worker = VisionSimWorker(proc_s=fixed_proc_s, eager_process_fn=eager)
        effective_proc = "hardware-measured"
    else:
        raise ValueError(f"unknown processing_model {processing_model}")

    frame_i = 0
    ok, n, m0 = tracker.lock_origin(frames[0][2], V0)
    if not ok:
        return dict(termination="origin lock failed", start_mode=mode)

    latest_snap = tracker._snap(m0)
    if mode == "full":
        ev = ExternalEvents(
            new_frame=True,
            frame_capture_t=V0,
            origin_lock_result=(True, n),
            latest_snap=latest_snap,
            worker_ok=True,
        )
        core.tick(V0, ev)
        frame_i = 1
        if event_trace:
            trace.append(f"t={V0:.3f} origin_lock features={n} phase={core.state.phase.value}")
    else:
        core.init_post_arm_for_replay(V0, origin_capture_t=V0)
        frame_i = 1
        if event_trace:
            trace.append(f"t={V0:.3f} POST-ARM init (skip arming) features={n}")

    next_ctrl = V0 + CONTROL_PERIOD_S
    end_v = V0 + (frames[-1][0] - t0_rec) + 2.0

    while v_t <= end_v and core.state.reason is None:
        while frame_i < len(frames) and (frames[frame_i][0] - t0_rec) <= (v_t - V0) + 1e-9:
            cap = V0 + (frames[frame_i][0] - t0_rec)
            worker.on_frame(fid=frame_i, capture_t=cap, now=v_t, frame_payload=frames[frame_i][2])
            frames_arrived_since_ctrl.append(cap)
            if event_trace and flight_id == "153420":
                trace.append(f"t={v_t:.3f} frame_arrive id={frame_i} cap={cap:.3f}")
            frame_i += 1

        worker.poll_completed(v_t)
        if event_trace and flight_id == "153420" and worker.mailbox is not None:
            if not hasattr(worker, "_traced_ready"):
                worker._traced_ready = set()
            if worker.mailbox.fid not in worker._traced_ready and worker.mailbox.ready_t <= v_t + 1e-9:
                worker._traced_ready.add(worker.mailbox.fid)
                trace.append(f"t={v_t:.3f} meas_ready fid={worker.mailbox.fid}")

        if worker.latest_completed is not None:
            latest_snap = worker.latest_completed.snap

        if v_t + 1e-12 >= next_ctrl:
            t_wall0 = time.monotonic()
            control_ticks += 1
            if core.state.phase != last_phase:
                phase_time[last_phase.value] = phase_time.get(last_phase.value, 0) + (v_t - last_phase_t)
                last_phase = core.state.phase
                last_phase_t = v_t

            new_snap = None
            consumed = worker.consume_new()
            if consumed is not None:
                new_snap = consumed.snap
                ages_at_consumption.append(1000.0 * max(0.0, v_t - consumed.capture_t))
                if event_trace and flight_id == "153420":
                    trace.append(
                        f"t={v_t:.3f} meas_consumed fid={consumed.fid} phase={core.state.phase.value}"
                    )

            new_frame = bool(frames_arrived_since_ctrl)
            frame_cap = frames_arrived_since_ctrl[-1] if frames_arrived_since_ctrl else None
            frames_arrived_since_ctrl.clear()

            ev = ExternalEvents(
                new_snap=new_snap,
                latest_snap=latest_snap,
                worker_ok=True,
                new_frame=new_frame,
                frame_capture_t=frame_cap,
            )
            d = core.tick(v_t, ev)
            if latest_snap is not None:
                ages_cached.append(1000.0 * max(0.0, v_t - latest_snap.measurement.capture_t))
            # Mock independent UDP transmission sample
            mock_tx.append(
                dict(t=v_t, roll=d.req_roll, pitch=d.req_pitch, thr=d.req_thr, safety=d.safety.value)
            )
            if d.safety.value == "land" and land_initiation_t is None:
                land_initiation_t = v_t - V0
            max_ctrl_compute_s = max(max_ctrl_compute_s, time.monotonic() - t_wall0)
            next_ctrl += CONTROL_PERIOD_S
            if event_trace and flight_id == "153420" and (control_ticks <= 5 or d.note or d.reason):
                trace.append(
                    f"t={v_t:.3f} ctrl tick={control_ticks} phase={d.phase.value} "
                    f"kind={d.meas_kind.value} thr={d.req_thr} reason={d.reason}"
                )
            if d.reason:
                break

        candidates = [next_ctrl]
        if frame_i < len(frames):
            candidates.append(V0 + (frames[frame_i][0] - t0_rec))
        if worker.processing is not None:
            _fr, _start, ready, _snap = worker.processing
            candidates.append(ready)
        future = [c for c in candidates if c > v_t + 1e-12]
        v_t = min(future) if future else v_t + CONTROL_PERIOD_S

    phase_time[last_phase.value] = phase_time.get(last_phase.value, 0) + (v_t - last_phase_t)
    st = core.state
    out = dict(
        mode="deterministic",
        start_mode=mode,
        start_mode_reason=mode_why,
        processing_model=processing_model,
        effective_proc_s=effective_proc if isinstance(effective_proc, str) else float(effective_proc),
        fixed_proc_s=float(fixed_proc_s),
        offline_deterministic=bool(offline_deterministic),
        frames=len(frames),
        control_ticks=control_ticks,
        frames_received=worker.frames_received,
        frames_processed=worker.frames_processed,
        frames_dropped=worker.frames_dropped,
        measurements_completed=worker.measurements_completed,
        measurements_consumed=worker.measurements_consumed,
        measurements_superseded=worker.measurements_superseded,
        processed_fids=list(worker.processed_fids),
        dropped_fids=list(worker.dropped_fids),
        consumed_fids=list(worker.consumed_fids),
        accounting_ok=worker.accounting_ok(),
        proc=_stats(proc),
        meas_age_at_consumption=_stats(ages_at_consumption),
        meas_age_cached=_stats(ages_cached),
        max_controller_compute_s=max_ctrl_compute_s,
        t_ref=na(st.t_ref),
        t_arm_done=na(st.t_arm_done),
        t_post_arm_ok=na(st.t_post_arm_ok),
        t_climb=na(st.t_climb),
        t_lift_evidence=na(st.t_lift_evidence),
        t_alt_lock=na(st.t_alt_lock),
        t_hover=na(st.t_hover),
        t_track_loss=na(st.t_track_loss),
        t_safe_abort=na(st.t_safe_abort),
        t_land_decision=na(st.t_land_decision),
        t_mock_land_initiation=na(land_initiation_t),
        termination=st.reason or "end_of_recording",
        phase_times_s=phase_time,
        hover_declarations=1 if st.confirmed_hover else 0,
        false_hover_declarations="N/A",
        physical_hover_confirmation="N/A",
        lifted=int(st.lifted),
        soft_rekeys=int(tracker.soft_rekeys),
        recovered_absolute=int(tracker.recovered_matches),
        config_overrides="hold_secs=30 only",
        mock_tx_samples=len(mock_tx),
    )
    if event_trace:
        out["event_trace"] = trace
    return out


def _print(label, row):
    if not row:
        print(f"  {label}: (empty)")
        return
    proc = row.get("proc") or {}
    print(
        f"  {label}: start={row.get('start_mode', '')} valid={row.get('raw_valid_pct', float('nan'))} "
        f"abs={row.get('absolute_pct', 'n/a')} "
        f"first_abs_loss={row.get('first_abs_loss_s', row.get('t_track_loss', 'n/a'))} "
        f"term={row.get('termination', '')} "
        f"arm={row.get('t_arm_done', 'n/a')} climb={row.get('t_climb', 'n/a')} "
        f"proc_p95={proc.get('p95', float('nan')):.1f}ms"
    )


def _flatten(prefix, d, out=None):
    out = out or {}
    for k, v in d.items():
        if k == "event_trace":
            continue
        key = f"{prefix}_{k}" if prefix else k
        if isinstance(v, dict) and set(v.keys()) <= {"med", "p95", "mx"}:
            for sk, sv in v.items():
                out[f"{key}_{sk}"] = sv
        elif isinstance(v, dict):
            _flatten(key, v, out)
        else:
            out[key] = v
    return out


def compare_flight(
    fid,
    matcher,
    mode,
    start_mode,
    processing_model,
    *,
    fixed_proc_s: float = 0.04,
    recorded_trace_path: Optional[str] = None,
):
    frames = load_frames(fid)
    print(f"\n=== flight {fid}: {len(frames)} frames (mode={mode}) ===")
    if len(frames) < 2:
        return {}
    out = {}
    if mode in ("perception", "both", "compare"):
        o = run_perception_original(frames, matcher)
        m = run_perception(frames, matcher)
        _print("PERCEPTION_ORIG", o)
        _print("PERCEPTION_MOD", m)
        out["perception_original"] = o
        out["perception_modified"] = m
    if mode in ("deterministic", "both"):
        d = run_deterministic_controller(
            frames,
            matcher,
            flight_id=fid,
            start_mode=start_mode,
            processing_model=processing_model,
            fixed_proc_s=fixed_proc_s,
            recorded_trace_path=recorded_trace_path,
            event_trace=(fid == "153420"),
        )
        _print("DETERMINISTIC", d)
        out["deterministic"] = d
        if d.get("event_trace"):
            print("  --- event trace (153420) ---")
            for line in d["event_trace"][:60]:
                print("   ", line)
            if len(d["event_trace"]) > 60:
                print(f"    ... ({len(d['event_trace'])} lines total)")
    return out


def run_wallclock(
    flight_id: str,
    matcher: str,
    *,
    max_wall_s: float = 12.0,
    start_mode: str = "auto",
) -> Dict:
    """Production VisionWorker + FlightCore with mocked drone; frames at recorded cadence.

    Shares start-mode semantics with deterministic replay via init_post_arm_for_replay.
    Camera timeline is not accelerated. Vision timing is hardware-dependent.
    """
    import threading
    from wall_hover_vision import VisionWorker

    frames = load_frames(flight_id)
    if len(frames) < 2:
        return {}
    mode, mode_why = resolve_start_mode(flight_id, start_mode)

    class _Lock:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class MockDrone:
        def __init__(self):
            self.lock = _Lock()
            self.sticks = dict(roll=128, pitch=128, thr=128, yaw=128)
            self.active = False
            self.armed = False
            self.emergencies = 0
            self.lands = 0
            self.tx_log = []

        def emergency(self):
            self.emergencies += 1
            with self.lock:
                self.sticks.update(roll=128, pitch=128, thr=0, yaw=128)

        def land(self):
            self.lands += 1

        def note_stick_request(self):
            self.tx_log.append(dict(self.sticks))

    drone = MockDrone()
    safety_log: List[str] = []
    land_t = None
    t0_rec = frames[0][0]
    span = frames[-1][0] - t0_rec
    wall_limit = min(max_wall_s, span + 2.0)

    cfg = make_flight_config(want_fly=True, hold_secs=30.0, persist_trim=False, debug_roll_zero=False)
    ctrl = wall_hover.WallHoverControl(pitch_bias=0, trim=(0, 0, 0))
    core = FlightCore(ctrl, cfg, fence_fn=wall_hover.fence)
    tracker = ReferenceTracker(matcher)  # production budgets
    vision = VisionWorker(tracker)
    vision.start()

    wall0 = time.monotonic()
    core.begin(wall0)
    ok, n, _ = tracker.lock_origin(frames[0][2], wall0)
    if not ok:
        vision.stop(0.05)
        return dict(termination="origin lock failed", start_mode=mode, start_mode_reason=mode_why)

    if mode == "post-arm":
        core.init_post_arm_for_replay(wall0, origin_capture_t=wall0)
        print(f"  wallclock: POST-ARM init ({mode_why})")
    else:
        d0 = core.tick(
            wall0,
            ExternalEvents(
                new_frame=True,
                frame_capture_t=wall0,
                origin_lock_result=(True, n),
                worker_ok=True,
            ),
        )
        print(f"  wallclock: full start phase={d0.phase.value} ({mode_why})")

    frame_i = 1
    next_ctrl = wall0 + CONTROL_PERIOD_S
    stop_reason = None
    arrived_caps: List[float] = []

    while time.monotonic() - wall0 < wall_limit and core.state.reason is None:
        now = time.monotonic()
        while frame_i < len(frames):
            target = wall0 + (frames[frame_i][0] - t0_rec)
            if now + 1e-3 < target:
                break
            # Receipt time is the only available production timestamp (not exposure).
            vision.submit(frames[frame_i][2], now)
            arrived_caps.append(now)
            frame_i += 1

        if now < next_ctrl:
            time.sleep(min(0.002, next_ctrl - now))
            continue

        new_snap = vision.take_new()
        latest = vision.latest()
        new_frame = bool(arrived_caps)
        frame_cap = arrived_caps[-1] if arrived_caps else None
        arrived_caps.clear()
        d = core.tick(
            now,
            ExternalEvents(
                new_snap=new_snap,
                latest_snap=latest,
                worker_ok=vision.worker_ok(),
                new_frame=new_frame,
                frame_capture_t=frame_cap,
            ),
        )
        with drone.lock:
            r, p, th, y = d.stick_bytes
            drone.sticks.update(roll=r, pitch=p, thr=th, yaw=y)
        drone.note_stick_request()
        if d.safety.value != "none":
            safety_log.append(d.safety.value)
            land_t = now - wall0
            if d.safety.value == "emergency":
                drone.emergency()
            else:
                drone.land()
            stop_reason = d.reason
            break
        next_ctrl = now + CONTROL_PERIOD_S

    vision.stop(0.05)
    elapsed = time.monotonic() - wall0
    st = core.state
    return dict(
        mode="wallclock",
        flight=flight_id,
        start_mode=mode,
        start_mode_reason=mode_why,
        termination=stop_reason or st.reason or "time is up",
        wall_s=elapsed,
        emergencies=drone.emergencies,
        lands=drone.lands,
        safety_callbacks=list(safety_log),
        tx_samples=len(drone.tx_log),
        t_land_decision=na(st.t_land_decision),
        t_mock_land_initiation=na(land_t),
        t_climb=na(st.t_climb),
        note=(
            "hardware-dependent VisionWorker; camera timeline not accelerated; "
            "frame receipt time used as capture_t (no sensor exposure clock)"
        ),
    )


def run_sensitivity(
    flights: List[str],
    matcher: str,
    proc_ms_list: List[float],
    csv_out: str,
    *,
    start_mode: str = "auto",
) -> List[Dict]:
    """P2: full-recording perception once per flight + deterministic controller per latency."""
    import subprocess

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=HERE, text=True
        ).strip()
    except Exception:
        commit = "unknown"

    rows = []
    for fid in flights:
        frames = load_frames(fid)
        if len(frames) < 2:
            continue
        perc = run_perception(frames, matcher)
        for proc_ms in proc_ms_list:
            fixed_s = float(proc_ms) / 1000.0
            d = run_deterministic_controller(
                frames,
                matcher,
                flight_id=fid,
                start_mode=start_mode,
                processing_model="fixed",
                fixed_proc_s=fixed_s,
            )
            row = dict(
                flight=fid,
                controller_commit=commit,
                replay_start_mode=d.get("start_mode"),
                processing_model="fixed",
                effective_proc_ms=proc_ms,
                frames_received=d.get("frames_received"),
                frames_processed=d.get("frames_processed"),
                frames_dropped=d.get("frames_dropped"),
                measurements_completed=d.get("measurements_completed"),
                measurements_consumed=d.get("measurements_consumed"),
                measurements_superseded=d.get("measurements_superseded"),
                # Full-recording perception (not truncated by early controller exit)
                full_raw_match_pct=perc.get("raw_valid_pct"),
                full_absolute_pct=perc.get("absolute_pct"),
                full_relative_pct=perc.get("relative_pct"),
                full_fresh_usable_abs_pct=perc.get("fresh_usable_abs_pct"),
                full_first_abs_loss_s=perc.get("first_abs_loss_s"),
                full_first_abs_relocalize_s=perc.get("first_abs_relocalize_s"),
                full_longest_abs_interval_s=perc.get("longest_abs_interval_s"),
                full_longest_relative_only_s=perc.get("longest_relative_only_s"),
                full_longest_tracking_loss_s=perc.get("longest_tracking_loss_s"),
                meas_age_consumption_med=(d.get("meas_age_at_consumption") or {}).get("med"),
                meas_age_consumption_p95=(d.get("meas_age_at_consumption") or {}).get("p95"),
                meas_age_cached_med=(d.get("meas_age_cached") or {}).get("med"),
                meas_age_cached_p95=(d.get("meas_age_cached") or {}).get("p95"),
                t_climb=d.get("t_climb"),
                t_lift_evidence=d.get("t_lift_evidence"),
                t_alt_lock=d.get("t_alt_lock"),
                t_hover=d.get("t_hover"),
                physical_hover_confirmation=d.get("physical_hover_confirmation"),
                t_track_loss=d.get("t_track_loss"),
                t_land_decision=d.get("t_land_decision"),
                t_mock_land_initiation=d.get("t_mock_land_initiation"),
                termination=d.get("termination"),
            )
            rows.append(row)
            print(
                f"  sens {fid} proc={proc_ms:.0f}ms term={row['termination']} "
                f"drop={row['frames_dropped']} abs_full={row['full_absolute_pct']}"
            )

    os.makedirs(os.path.dirname(csv_out) or ".", exist_ok=True)
    if rows:
        keys = sorted({k for r in rows for k in r})
        with open(csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {csv_out}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matcher", default=DEFAULT_MATCHER)
    ap.add_argument("--flight", action="append", dest="flights")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument(
        "--mode",
        default="both",
        choices=("perception", "deterministic", "both", "compare", "wallclock", "sensitivity"),
    )
    ap.add_argument("--start-mode", default="auto", choices=("full", "post-arm", "auto"))
    ap.add_argument("--processing-model", default="fixed", choices=("fixed", "recorded", "measured"))
    ap.add_argument("--fixed-proc-ms", type=float, default=40.0)
    ap.add_argument("--recorded-trace", default=None, help="JSON processing-duration trace for --processing-model recorded")
    ap.add_argument("--csv-out", default=os.path.join(RESULTS, "wall_hover_replay_compare.csv"))
    ap.add_argument("--wallclock-max-s", type=float, default=12.0)
    args = ap.parse_args()
    if args.fixed_proc_ms <= 0:
        raise SystemExit("--fixed-proc-ms must be > 0")
    fixed_proc_s = args.fixed_proc_ms / 1000.0
    flights = args.flights or DEFAULT_FLIGHTS

    if args.mode == "sensitivity":
        run_sensitivity(
            flights,
            args.matcher,
            [5, 10, 20, 40, 80, 120],
            args.csv_out if "sensitivity" in args.csv_out or args.csv_out.endswith(".csv")
            else os.path.join(RESULTS, "wall_hover_latency_sensitivity.csv"),
            start_mode=args.start_mode,
        )
        return

    if args.mode == "wallclock":
        for fid in flights:
            print(f"\n=== wallclock flight {fid} ===")
            row = run_wallclock(
                fid, args.matcher, max_wall_s=args.wallclock_max_s, start_mode=args.start_mode
            )
            print(
                f"  start={row.get('start_mode')} term={row.get('termination')} "
                f"wall_s={row.get('wall_s'):.2f} safety={row.get('safety_callbacks')}"
            )
        return

    mode = "perception" if args.mode == "compare" else args.mode
    rows = []
    for fid in flights:
        blocks = compare_flight(
            fid,
            args.matcher,
            mode,
            args.start_mode,
            args.processing_model,
            fixed_proc_s=fixed_proc_s,
            recorded_trace_path=args.recorded_trace,
        )
        if not blocks:
            continue
        row = dict(flight=fid, fixed_proc_ms=args.fixed_proc_ms)
        for name, block in blocks.items():
            row.update(_flatten(name, block))
        rows.append(row)

    if rows:
        os.makedirs(os.path.dirname(args.csv_out) or ".", exist_ok=True)
        keys = sorted({k for r in rows for k in r})
        with open(args.csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {args.csv_out}")
    print(
        "\nConsole on origin/main still lands after run_loop unless this branch's console "
        "(on_safety_action) is used. Integrate console.py to main separately for callback semantics."
    )
    print("Unmeasured metrics are N/A. Recorded video is not a physics simulator.")


if __name__ == "__main__":
    main()
