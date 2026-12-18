"""I/O runtime for wall_hover: camera, vision worker, sticks, safety-before-cleanup.

Deterministic decisions live in wall_hover_core.FlightCore.
"""
from __future__ import annotations

import csv
import inspect
import json
import os
import queue
import threading
import time
import traceback
from typing import Any, Callable, Optional, Tuple

import cv2

from wall_hover_core import (
    is_abort_reason,
    ARM_TOTAL_S,
    CONTROL_PERIOD_S,
    ExternalEvents,
    FlightConfig,
    FlightCore,
    Phase,
    SafetyAction,
)
from wall_hover_vision import VisionWorker, ReferenceTracker


# Re-export for tests / replay
from wall_hover_core import (  # noqa: F401
    ARM_STEPS,
    HOVER_CONFIRM_STREAK,
    MEASUREMENT_STALE_MS,
    POST_ARM_VALIDATE_S,
    REF_ACQUIRE_TIMEOUT_S,
    TRACK_LOST_LAND_S,
)


def inspect_camera_interface(video) -> dict:
    """Detect whether the live video object exposes decoder-side snapshots."""
    cls = type(video)
    mod = inspect.getmodule(cls)
    mod_file = getattr(mod, "__file__", None) if mod is not None else None
    has_take = callable(getattr(video, "take_if_newer", None))
    has_stats = callable(getattr(video, "camera_stats", None))
    has_decoded = hasattr(video, "frames_decoded")
    mode = "DECODER_SNAPSHOT" if (has_take and has_stats) else "LEGACY_FALLBACK"
    return {
        "camera_interface_mode": mode,
        "video_class": f"{cls.__module__}.{cls.__qualname__}",
        "video_module_file": mod_file,
        "has_take_if_newer": has_take,
        "has_camera_stats": has_stats,
        "has_frames_decoded": has_decoded,
    }


def reload_ufo_fly_driver(note_fn=None) -> Any:
    """Reload ufo_fly from disk when the long-lived console holds a stale module.

    The web console imports ufo_fly once at process start. Selecting a newer Git
    commit reloads wall_hover* companions but leaves sys.modules['ufo_fly'] alone,
    so Video/Drone class bodies can predate take_if_newer / camera_stats.

    Prefer restarting the console process after pulling driver changes. This
    reload is a pre-flight safety net only — never call mid-flight, and never
    recreate the active Drone UDP link here.
    """
    import importlib

    import ufo_fly

    has_take = hasattr(ufo_fly.Video, "take_if_newer")
    has_stats = hasattr(ufo_fly.Video, "camera_stats")
    if has_take and has_stats:
        return ufo_fly
    if note_fn:
        note_fn(
            "camera_interface: stale ufo_fly.Video in sys.modules "
            f"(take_if_newer={has_take} camera_stats={has_stats}) — "
            "reloading ufo_fly from disk (console restart still recommended "
            "after ufo_fly.py updates)"
        )
    ufo_fly = importlib.reload(ufo_fly)
    return ufo_fly


def ensure_camera_decoder_interface(video, note_fn) -> Tuple[Any, dict]:
    """Prefer decoder snapshot API. Recreate Video pre-flight if console holds a legacy instance.

    Does not open a second RTSP while the production Video already has take_if_newer.
    Mid-flight recreation is never done here (call only at run start).
    Does not recreate or disconnect the Drone.
    """
    info = inspect_camera_interface(video)
    if info["camera_interface_mode"] == "DECODER_SNAPSHOT":
        note_fn(
            f"camera_interface=DECODER_SNAPSHOT class={info['video_class']} "
            f"file={info['video_module_file']}"
        )
        return video, info
    # Stale console: reload ufo_fly from disk, then recreate Video only.
    try:
        ufo_fly = reload_ufo_fly_driver(note_fn)
        if hasattr(ufo_fly.Video, "take_if_newer") and hasattr(ufo_fly.Video, "camera_stats"):
            note_fn(
                "camera_interface: live Video lacks decoder snapshot API — "
                "recreating ufo_fly.Video pre-flight (stops legacy reader; "
                "Drone link unchanged)"
            )
            old = video
            if hasattr(old, "stop") and hasattr(old.stop, "set"):
                try:
                    old.stop.set()
                except Exception:
                    pass
            video = ufo_fly.Video()
            info = inspect_camera_interface(video)
            info["upgraded_from_legacy"] = True
            info["ufo_fly_reloaded"] = True
            note_fn(
                f"camera_interface={info['camera_interface_mode']} class={info['video_class']} "
                f"file={info['video_module_file']}"
            )
            return video, info
        note_fn(
            "camera_interface: ufo_fly.Video still lacks decoder API after reload — "
            "restart the console process (python console.py / the flight-console "
            "terminal) so the updated real/ufo/ufo_fly.py is imported fresh"
        )
    except Exception as e:
        info["upgrade_error"] = repr(e)
        note_fn(f"camera_interface upgrade failed: {e!r}")
    note_fn(
        f"camera_interface=LEGACY_FALLBACK class={info['video_class']} "
        f"(decoder timestamps unavailable)"
    )
    return video, info


class AsyncRecorder:
    """JPEG + video writer off the control thread."""

    def __init__(self, frames_dir: str, video_path: str):
        self.frames_dir = frames_dir
        self._q: queue.Queue = queue.Queue(maxsize=8)
        self._stop = threading.Event()
        self._dropped = 0
        try:
            self._vw = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
            if not self._vw.isOpened():
                self._vw = None
        except Exception:
            self._vw = None
        self._thread = threading.Thread(target=self._loop, daemon=True, name="wall_hover_rec")
        self.frame_i = 0

    def start(self) -> None:
        os.makedirs(self.frames_dir, exist_ok=True)
        self._thread.start()

    def stop(self, join_timeout: float = 0.05) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=join_timeout)
        try:
            self._vw.release()
        except Exception:
            pass

    def submit(self, frame, t_rel: float, *, frame_id: Optional[int] = None) -> None:
        if frame_id is None:
            self.frame_i += 1
            idx = self.frame_i
        else:
            idx = int(frame_id)
            self.frame_i = max(self.frame_i, idx)
        item = ("frame", idx, t_rel, frame.copy())
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            self._dropped += 1
            try:
                self._q.put_nowait(item)
            except queue.Full:
                self._dropped += 1

    def submit_diag(self, name: str, frame) -> None:
        """Queue a diagnostic image (non-blocking; drops if queue full)."""
        item = ("diag", name, frame.copy())
        try:
            self._q.put_nowait(item)
        except queue.Full:
            self._dropped += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                if item[0] == "diag":
                    _, name, fr = item
                    small = fr if fr.shape[1] <= 320 else cv2.resize(fr, (320, int(fr.shape[0] * 320 / fr.shape[1])))
                    path = os.path.join(self.frames_dir, f"diag_{name}.jpg")
                    cv2.imwrite(path, small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    continue
                _, idx, t_rel, fr = item
                small = fr if fr.shape[1] == 320 and fr.shape[0] == 240 else cv2.resize(fr, (320, 240))
                path = os.path.join(self.frames_dir, f"{idx:05d}_t{t_rel:07.2f}.jpg")
                cv2.imwrite(path, small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if self._vw is not None:
                    self._vw.write(small)
            except Exception:
                self._dropped += 1


def run_control_loop(
    *,
    drone,
    video,
    secs: float,
    ctrl,
    matcher_path: str,
    msvcrt,
    fly: bool,
    persist_trim: bool,
    out: str,
    note,
    save_reference_frame,
    push_flight_artifacts_to_git,
    arm_motors,  # unused: arming is non-blocking via FlightCore + ARM_STEPS
    save_trim,
    fence,
    CLIMB_THR,
    CLIMB_GIVE_UP,
    Y_CLIMB_PX,
    LIFT_PX,
    STOP_CLIMB_AFTER_S,
    STOP_CLIMB_THR,
    FLOAT_THR,
    VY_LOCK_THRESH_PX_S,
    VY_LOCK_STREAK,
    ALT_LOCK_GIVE_UP_S,
    CLOSE_START,
    CLOSE_STEP,
    CLOSE_STEP_S,
    CLOSE_MAX_EXTRA,
    CLOSE_SETTLE_DS,
    CLOSE_VS_RELIEF,
    TAKEOFF_ROLL_GAIN,
    TAKEOFF_PITCH_GAIN,
    TAKEOFF_ROLL_LIMIT,
    CLOSE_ROLL_LIMIT,
    TAKEOFF_CLOSE_STEP,
    DEBUG_ROLL_ZERO,
    on_safety_action: Optional[Callable[[str], None]] = None,
    clock=None,
    CLOSE_RELEASE_VS_START=-0.03,
    CLOSE_RELEASE_VS_FAST=-0.20,
    CLOSE_RELEASE_RATE_SLOW=150.0,
    CLOSE_RELEASE_RATE_FAST=800.0,
    CLOSE_RESUME_VS=0.05,
    save_local_reference_frame=None,
):
    """Run flight. `arm_motors` kept for API compat; production arming uses ARM_STEPS in-core.

    on_safety_action(reason): called immediately when LAND/EMERGENCY is decided,
    before recorder/worker/git cleanup.
    clock: optional object with monotonic() for deterministic tests/replay.
    """
    del arm_motors  # non-blocking ARM_STEPS replaces blocking arm_motors in the loop
    mono = clock.monotonic if clock is not None else time.monotonic
    sleep = (getattr(clock, "sleep", None) or time.sleep)

    # Pre-flight: ensure decoder snapshot API (console may hold a long-lived legacy Video).
    video, cam_iface = ensure_camera_decoder_interface(video, note)
    camera_interface_mode = str(cam_iface.get("camera_interface_mode") or "LEGACY_FALLBACK")
    camera_interface_error_count = 0
    decoder_api_present = bool(cam_iface.get("has_take_if_newer"))
    note(
        f"camera_driver class={cam_iface.get('video_class')} "
        f"module_file={cam_iface.get('video_module_file')} "
        f"take_if_newer={cam_iface.get('has_take_if_newer')} "
        f"camera_stats={cam_iface.get('has_camera_stats')} "
        f"mode={camera_interface_mode}"
    )

    frames_dir = os.path.join(out, "frames")
    log_path = os.path.join(out, "log.csv")
    log_fp = open(log_path, "w", newline="")
    log = csv.writer(log_fp)
    log.writerow(
        (
            "t phase ok x y s n rekeys "
            "vx vy vs ignore_y armed hover_thr close_extra "
            "roll pitch thr trim_r trim_p trim_t roll_push "
            "frame_id measurement_id frame_capture_time "
            "processing_duration_ms measurement_age_ms control_loop_dt_ms "
            "tracking_state measurement_valid pose_mode meas_kind "
            "reference_id match_method inlier_count "
            "requested_roll requested_pitch requested_throttle "
            "last_transmitted_roll last_transmitted_pitch last_transmitted_throttle "
            "command_transmission_timestamp tx_seq tx_ok "
            "absolute_to_origin hover_confirm_streak confirmed_hover "
            "obs_vx obs_vy alt_lock_meas_streak vertical_reversal_detected "
            "altitude_lock_candidate altitude_lock_rejection_reason y_baseline alt_locked "
            "stop_climb_elapsed_s y_lock_reason y_lock_target y_lock_timeout_pending "
            "y_lock_timeout_source y_lock_timeout_meas_age_ms y_lock_timeout_frame_id "
            "roll_limit_mode roll_limit_value roll_saturated roll_before_limit "
            "initial_climb_started liftoff_confirmed "
            "thr_phase_base thr_alt thr_att thr_final "
            "vs_filt s_pred pitch_from_s pitch_from_vs "
            "relative_damping_active attitude_suppress_reason "
            "close_relieved close_release_rate close_release_reason "
            "close_extra_before_release pitch_before_close_extra pitch_after_close_extra "
            "local_reference_id local_reference_active local_reference_age_ms "
            "local_candidate_score local_validation_streak local_rejection_reason "
            "local_reset_count time_since_absolute_ms time_since_usable_visual_ms "
            "degraded_hover_active degraded_hover_duration_ms active_control_source "
            "degraded_hover_entry_reason degraded_hover_exit_reason "
            "reliable_visual_age_ms relative_only_duration_ms "
            "accumulated_relative_displacement accumulated_tracking_uncertainty "
            "landing_trigger_reason "
            "absolute_recovery_attempts absolute_recovery_success "
            "local_x local_y local_scale "
            "local_acquisition_attempted local_acquisition_state "
            "local_candidate_count local_candidate_frame_id local_candidate_age_ms "
            "local_candidate_sharpness local_candidate_feature_count "
            "local_candidate_spatial_coverage "
            "local_validation_inliers local_validation_inlier_ratio "
            "local_validation_reprojection_error local_validation_rotation "
            "local_validation_translation local_validation_scale "
            "local_validation_required "
            "local_rejection_value local_rejection_threshold "
            "frame_processing_budget_ms absolute_matching_duration_ms "
            "absolute_relocalization_duration_ms "
            "local_candidate_selection_duration_ms local_validation_duration_ms "
            "budget_remaining_before_local_ms budget_remaining_after_local_ms "
            "local_skipped_due_to_budget local_acquisition_attempt_count "
            "theta_deg dtheta_deg spatial_coverage reprojection_error "
            "chain_depth chain_uncertainty suppress_reasons budget_exhausted "
            "ping_ms ping_age_ms reply_age_s last_reply_hex reply_count "
            "ping_timeout_count consecutive_ping_timeouts "
            "local_budget_allocated_ms local_budget_used_ms "
            "absolute_budget_allocated_ms absolute_budget_used_ms "
            "recovery_scheduling_mode absolute_skipped_due_to_budget "
            "absolute_matching_attempted absolute_matching_failed absolute_matching_skipped "
            "wide_matching_skip_reason budget_remaining_at_skip_ms "
            "frame_budget_overrun_ms local_processed_before_absolute "
            "slowest_matching_operation slowest_matching_operation_ms "
            "control_loop_execution_ms vision_submit_ms vision_snapshot_read_ms "
            "control_decision_ms command_application_ms diagnostic_collection_ms "
            "recording_enqueue_ms control_deadline_missed control_deadline_overrun_ms "
            "diagnostic_images_dropped diagnostic_events_dropped "
            "local_recovery_episode_id local_loss_start_time "
            "local_candidate_quality_score local_candidate_recency_weight "
            "local_candidate_final_score local_eligible_candidate_count "
            "local_expired_candidate_count local_failed_candidate_count "
            "local_candidate_from_current_episode local_pending_age_ms "
            "local_validation_attempted local_immediate_validation "
            "local_tracking_state local_reference_generation local_consecutive_failures "
            "local_last_success_age_ms local_loss_reason local_loss_frame_id "
            "local_reacquisition_started local_reacquisition_attempt_count "
            "local_reacquisition_success_count local_reacquisition_duration_ms "
            "local_previous_reference_id local_replacement_reference_id "
            "local_replacement_linked_to_previous local_replacement_validation_streak "
            "local_replacement_block_reason local_reset_cooldown_remaining_ms "
            "absolute_watchdog_remaining_ms "
            "camera_frame_id camera_capture_timestamp camera_buffer_size "
            "camera_frames_received camera_frames_processed camera_frames_skipped "
            "vision_queue_age_ms vision_total_age_ms vision_deadline_exceeded "
            "vision_deadline_exceeded_count stale_result_discarded stale_result_discarded_count "
            "wide_matching_attempted wide_matching_skipped wide_matching_duration_ms "
            "background_recovery_active background_recovery_result_age_ms "
            "background_recovery_result_discarded "
            "immediate_local_recovery_triggered immediate_local_recovery_reason "
            "buffered_reference_candidates_available buffered_validation_frames_used "
            "selected_reference_age_ms "
            "primary_reference_id primary_reference_status backup_reference_id "
            "candidate_reference_id "
            "candidate_age_ms candidate_sharpness candidate_feature_count "
            "candidate_validation_streak candidate_validation_inliers "
            "candidate_validation_coverage candidate_rejection_reason "
            "candidate_promotion_reason candidate_transform_consistency_error "
            "reference_used_for_measurement measurement_reference_status "
            "history_match_used history_promotion_attempted history_promotion_blocked "
            "history_promotion_block_reason reference_change_reason "
            "promotion_validation_count "
            "camera_decode_timestamp camera_interframe_ms camera_read_duration_ms "
            "camera_publish_age_ms camera_fps_rolling camera_frames_decoded "
            "camera_frames_consumed camera_frames_overwritten camera_frames_skipped "
            "vision_input_age_ms camera_interface_mode camera_interface_error_count"
        ).split()
    )

    udp_path = os.path.join(out, "udp-replies.csv")
    udp_fp = open(udp_path, "w", newline="")
    udp_log = csv.writer(udp_fp)
    udp_log.writerow(
        ["t_s", "hex", "length", "gap_s", "changed", "reply_index"]
    )
    udp_reply_index = 0

    # Wi-Fi ping must run async on the console / wall-hover path (~1 Hz).
    if hasattr(drone, "ensure_ping_monitor"):
        try:
            drone.ensure_ping_monitor()
        except Exception as e:
            note(f"ensure_ping_monitor failed: {e!r}")
    if hasattr(drone, "reset_link_stats"):
        try:
            drone.reset_link_stats()
        except Exception as e:
            note(f"reset_link_stats failed: {e!r}")

    recorder = AsyncRecorder(frames_dir, os.path.join(out, "video.mp4"))
    recorder.start()

    tracker = ReferenceTracker(matcher_path)
    vision = VisionWorker(tracker)
    vision.start()

    cfg = FlightConfig(
        climb_thr=CLIMB_THR,
        climb_give_up=CLIMB_GIVE_UP,
        y_climb_px=Y_CLIMB_PX,
        lift_px=LIFT_PX,
        stop_climb_after_s=STOP_CLIMB_AFTER_S,
        stop_climb_thr=STOP_CLIMB_THR,
        float_thr=FLOAT_THR,
        vy_lock_thresh=VY_LOCK_THRESH_PX_S,
        vy_lock_streak=VY_LOCK_STREAK,
        alt_lock_give_up_s=ALT_LOCK_GIVE_UP_S,
        close_start=CLOSE_START,
        close_step=CLOSE_STEP,
        close_step_s=CLOSE_STEP_S,
        close_max_extra=CLOSE_MAX_EXTRA,
        close_settle_ds=CLOSE_SETTLE_DS,
        close_vs_relief=CLOSE_VS_RELIEF,
        close_release_vs_start=CLOSE_RELEASE_VS_START,
        close_release_vs_fast=CLOSE_RELEASE_VS_FAST,
        close_release_rate_slow=CLOSE_RELEASE_RATE_SLOW,
        close_release_rate_fast=CLOSE_RELEASE_RATE_FAST,
        close_resume_vs=CLOSE_RESUME_VS,
        takeoff_roll_gain=TAKEOFF_ROLL_GAIN,
        takeoff_pitch_gain=TAKEOFF_PITCH_GAIN,
        takeoff_roll_limit=TAKEOFF_ROLL_LIMIT,
        close_roll_limit=CLOSE_ROLL_LIMIT,
        takeoff_close_step=TAKEOFF_CLOSE_STEP,
        debug_roll_zero=DEBUG_ROLL_ZERO,
        att_thr_boost_max=float(getattr(ctrl, "att_thr_boost", 18.0)),
        hold_secs=float(secs),
        want_fly=bool(fly),
        persist_trim=bool(persist_trim),
    )
    core = FlightCore(ctrl, cfg, fence_fn=fence)
    t_start = mono()
    core.begin(t_start)

    note(
        f"wall_hover: matcher={os.path.basename(matcher_path)} trim={ctrl.trim.tolist()} "
        f"pitch_bias={ctrl.pitch_bias:+.0f} persist_trim={int(persist_trim)} | "
        f"non-blocking ARM ({ARM_TOTAL_S:.2f}s) + POST_ARM validate; "
        f"control@{1.0/CONTROL_PERIOD_S:.0f}Hz core=FlightCore"
    )

    last_frame = None
    last_camera_frame_id = 0
    last_cam_meta = {
        "camera_decode_timestamp": None,
        "camera_interframe_ms": None,
        "camera_read_duration_ms": None,
        "camera_publish_age_ms": None,
        "camera_fps_rolling": None,
        "camera_frames_decoded": 0,
        "camera_frames_consumed": 0,
        "camera_frames_overwritten": 0,
        "camera_frames_skipped": 0,
        "vision_input_age_ms": None,
        "camera_interface_mode": camera_interface_mode,
        "camera_interface_error_count": 0,
    }
    cam_phase_stats = {
        "all": [],
        "before_takeoff": [],
        "after_takeoff": [],
        "tracking_loss": [],
    }
    safety_initiated = False
    safety_t = None
    prev_tick = t_start
    next_tick = t_start
    local_ref_save_index = 0
    pending_new_frame = False
    pending_capture_t = None
    pending_origin_lock_result = None
    pending_new_snap = None
    pending_key = None
    ingest_record_ms = 0.0
    ingest_submit_ms = 0.0
    flight_events: list = []
    control_intervals_ms: list = []
    max_vision_snapshot_read_ms = 0.0
    max_diagnostic_collection_ms = 0.0

    def _initiate_safety(decision):
        nonlocal safety_initiated, safety_t
        if safety_initiated:
            return
        abort = decision.safety == SafetyAction.LAND and is_abort_reason(decision.reason)
        if decision.safety == SafetyAction.EMERGENCY or abort:
            if fly:
                drone.emergency()
            safety_initiated = True
            safety_t = mono()
            kind = "ABORT motors cut" if abort else "EMERGENCY"
            note(f"safety {kind} at t={safety_t - t_start:.3f}s ({decision.reason})")
            if on_safety_action:
                on_safety_action("emergency")
        elif decision.safety == SafetyAction.LAND:
            safety_t = mono()
            if on_safety_action:
                safety_initiated = True
                note(f"safety LAND protocol invoked at t={safety_t - t_start:.3f}s ({decision.reason})")
                on_safety_action("land")
            else:
                # Decision recorded; actual land protocol is the caller's (main/console).
                # Do not claim landing was initiated — only neutralize sticks pending caller.
                with drone.lock:
                    drone.sticks.update(roll=128, pitch=128, thr=128, yaw=128)
                note(
                    f"safety LAND decision at t={safety_t - t_start:.3f}s ({decision.reason}); "
                    f"awaiting caller land protocol (no on_safety_action)"
                )
                # Mark so we do not re-apply flight commands; caller still must land.
                safety_initiated = True

    last_new_frame_mono = t_start
    vision_crash_logged = False
    try:
        while core.state.reason is None:
            now = mono()
            # Hard deadline — never spin forever if a state forgets to terminate
            if now >= core.state.end_mono:
                if core.state.reason is None:
                    core.state.reason = "time is up"
                    if core.state.armed:
                        core.state.safety = SafetyAction.LAND
                break
            # Ingest camera + finished vision immediately. Do not wait for the 20 ms
            # tick to submit a decoded frame or to consume a completed measurement.
            t_rel_ingest = now - t_start
            origin_ready = bool(core.state.origin_locked) or bool(tracker.has_origin())
            cam_snap = None
            decoder_exc = None
            if decoder_api_present:
                try:
                    cam_snap = video.take_if_newer(last_camera_frame_id)
                except Exception as e:
                    decoder_exc = e
                    camera_interface_error_count += 1
                    camera_interface_mode = "INTERFACE_ERROR"
                    note(
                        f"take_if_newer raised ({camera_interface_error_count}): {e!r}\n"
                        f"{traceback.format_exc()}"
                    )
                    cam_snap = None
            if cam_snap is not None:
                fr = cam_snap.image
                cam_id = int(cam_snap.frame_id)
                decode_t = float(cam_snap.decode_t)
                last_camera_frame_id = cam_id
                last_frame = fr
                last_new_frame_mono = decode_t
                pending_new_frame = True
                pending_capture_t = decode_t
                inter_ms = getattr(cam_snap, "interframe_ms", None)
                read_ms = getattr(cam_snap, "read_duration_ms", None)
                last_cam_meta = {
                    "camera_decode_timestamp": decode_t,
                    "camera_interframe_ms": None if inter_ms is None else float(inter_ms),
                    "camera_read_duration_ms": None if read_ms is None else float(read_ms),
                    "camera_publish_age_ms": 1000.0 * max(0.0, now - decode_t),
                    "camera_fps_rolling": float(getattr(video, "fps", 0.0) or 0.0),
                    "camera_frames_decoded": int(getattr(video, "frames_decoded", cam_id) or cam_id),
                    "camera_frames_consumed": int(getattr(vision, "frames_consumed", 0) or 0),
                    "camera_frames_overwritten": int(
                        getattr(video, "frames_overwritten", 0) or 0
                    ),
                    "camera_frames_skipped": int(getattr(video, "frames_skipped", 0) or 0),
                    "vision_input_age_ms": 1000.0 * max(0.0, now - decode_t),
                    "camera_interface_mode": (
                        "DECODER_SNAPSHOT"
                        if camera_interface_mode == "INTERFACE_ERROR"
                        else camera_interface_mode
                    ),
                    "camera_interface_error_count": int(camera_interface_error_count),
                }
                if camera_interface_mode == "INTERFACE_ERROR":
                    camera_interface_mode = "DECODER_SNAPSHOT"
                    last_cam_meta["camera_interface_mode"] = camera_interface_mode
                if last_cam_meta["camera_interframe_ms"] is not None:
                    cam_phase_stats["all"].append(float(last_cam_meta["camera_interframe_ms"]))
                    takeoff_done = bool(getattr(core.state, "takeoff_done", False)) or bool(
                        getattr(core.state, "liftoff_confirmed", False)
                    )
                    if not takeoff_done:
                        cam_phase_stats["before_takeoff"].append(
                            float(last_cam_meta["camera_interframe_ms"])
                        )
                    else:
                        cam_phase_stats["after_takeoff"].append(
                            float(last_cam_meta["camera_interframe_ms"])
                        )
                t_rec0 = mono()
                recorder.submit(fr, t_rel_ingest, frame_id=cam_id)
                ingest_record_ms += 1000.0 * (mono() - t_rec0)
                if not origin_ready:
                    ok, n = vision.lock_origin(fr, decode_t, camera_frame_id=cam_id)
                    pending_origin_lock_result = (ok, n)
                else:
                    t_sub0 = mono()
                    vision.submit(fr, decode_t, camera_frame_id=cam_id)
                    ingest_submit_ms += 1000.0 * (mono() - t_sub0)
            elif not decoder_api_present:
                fr = getattr(video, "frame", None)
                if fr is not None and fr is not last_frame:
                    last_frame = fr
                    last_new_frame_mono = now
                    pending_new_frame = True
                    pending_capture_t = now
                    last_camera_frame_id += 1
                    cam_id = last_camera_frame_id
                    last_cam_meta = {
                        "camera_decode_timestamp": None,
                        "camera_interframe_ms": None,
                        "camera_read_duration_ms": None,
                        "camera_publish_age_ms": None,
                        "camera_fps_rolling": float(getattr(video, "fps", 0.0) or 0.0),
                        "camera_frames_decoded": cam_id,
                        "camera_frames_consumed": int(getattr(vision, "frames_consumed", 0) or 0),
                        "camera_frames_overwritten": int(
                            getattr(video, "frames_overwritten", 0) or 0
                        ),
                        "camera_frames_skipped": 0,
                        "vision_input_age_ms": None,
                        "camera_interface_mode": "LEGACY_FALLBACK",
                        "camera_interface_error_count": int(camera_interface_error_count),
                    }
                    t_rec0 = mono()
                    recorder.submit(fr, t_rel_ingest, frame_id=cam_id)
                    ingest_record_ms += 1000.0 * (mono() - t_rec0)
                    if not origin_ready:
                        ok, n = vision.lock_origin(fr, now, camera_frame_id=cam_id)
                        pending_origin_lock_result = (ok, n)
                    else:
                        t_sub0 = mono()
                        vision.submit(fr, now, camera_frame_id=cam_id)
                        ingest_submit_ms += 1000.0 * (mono() - t_sub0)
            else:
                last_cam_meta["camera_interface_mode"] = (
                    "INTERFACE_ERROR" if decoder_exc is not None else camera_interface_mode
                )
                last_cam_meta["camera_interface_error_count"] = int(camera_interface_error_count)
                if last_cam_meta.get("camera_decode_timestamp") is not None:
                    age = 1000.0 * max(0.0, now - float(last_cam_meta["camera_decode_timestamp"]))
                    last_cam_meta["camera_publish_age_ms"] = age
                    last_cam_meta["vision_input_age_ms"] = age

            t_snap0 = mono()
            got_snap = vision.take_new()
            snap_read_ms = 1000.0 * (mono() - t_snap0)
            max_vision_snapshot_read_ms = max(max_vision_snapshot_read_ms, snap_read_ms)
            if got_snap is not None:
                pending_new_snap = got_snap

            if pending_key is None and msvcrt is not None and msvcrt.kbhit():
                pending_key = msvcrt.getch()

            worker_ok_now = vision.worker_ok()
            due = now >= next_tick
            event = (
                pending_new_snap is not None
                or pending_origin_lock_result is not None
                or pending_key is not None
                or ((not worker_ok_now) and (not vision_crash_logged))
            )
            if not due and not event:
                remain = max(0.0, next_tick - now)
                sleep(min(0.001, remain if remain > 0.0 else 0.001))
                continue

            now = mono()
            dt_loop = now - prev_tick
            prev_tick = now
            if due:
                next_tick = now + CONTROL_PERIOD_S
            t_rel = now - t_start
            t_iter0 = now
            if last_cam_meta.get("camera_decode_timestamp") is not None:
                age = 1000.0 * max(0.0, now - float(last_cam_meta["camera_decode_timestamp"]))
                last_cam_meta["camera_publish_age_ms"] = age
                last_cam_meta["vision_input_age_ms"] = age
            control_intervals_ms.append(1000.0 * dt_loop)
            timing = {
                "vision_submit_ms": float(ingest_submit_ms),
                "vision_snapshot_read_ms": float(snap_read_ms),
                "control_decision_ms": 0.0,
                "command_application_ms": 0.0,
                "diagnostic_collection_ms": 0.0,
                "recording_enqueue_ms": float(ingest_record_ms),
                "control_deadline_missed": 0,
                "control_deadline_overrun_ms": 0.0,
                "diagnostic_images_dropped": int(
                    getattr(tracker, "diag_images_dropped", 0) or 0
                ),
                "diagnostic_events_dropped": int(
                    getattr(tracker, "diag_events_dropped", 0) or 0
                ),
            }
            ingest_record_ms = 0.0
            ingest_submit_ms = 0.0

            key = pending_key
            pending_key = None

            worker_ok = worker_ok_now
            if (not worker_ok) and (not vision_crash_logged):
                vision_crash_logged = True
                tb = None
                if hasattr(vision, "worker_error_traceback"):
                    try:
                        tb = vision.worker_error_traceback()
                    except Exception:
                        tb = None
                note(
                    "wall_hover: vision worker failed"
                    + (f"\n{tb}" if tb else " (no traceback available)")
                )
                flight_events.append(
                    {
                        "event": "vision_worker_crash",
                        "t": t_rel,
                        "traceback": tb or "",
                        "error": getattr(vision, "_error", None),
                    }
                )
                try:
                    with open(os.path.join(out, "vision_worker_crash.txt"), "w") as cf:
                        cf.write(tb or repr(getattr(vision, "_error", "unknown")))
                except Exception:
                    pass
            ev = ExternalEvents(key=key, worker_ok=worker_ok)
            ev.new_frame = bool(pending_new_frame)
            ev.frame_capture_t = pending_capture_t
            ev.origin_lock_result = pending_origin_lock_result
            pending_new_frame = False
            pending_capture_t = None
            pending_origin_lock_result = None

            # Runtime camera-freeze signal for core (capture cadence, not enum)
            if core.state.origin_locked and (now - last_new_frame_mono) >= TRACK_LOST_LAND_S:
                # Synthesize freeze via absent frames: core uses last_frame_mono
                pass

            new_snap = pending_new_snap
            pending_new_snap = None
            ev.new_snap = new_snap
            ev.latest_snap = vision.latest()

            # 2) Flight-control decision.
            t_dec0 = mono()
            decision = core.tick(now, ev)
            timing["control_decision_ms"] = 1000.0 * (mono() - t_dec0)

            if decision.note:
                note(f"wall_hover: {decision.note}")

            # 3) Safety first — before diagnostics / disk / ordinary sticks.
            if decision.safety != SafetyAction.NONE:
                _initiate_safety(decision)
                break

            # 4) Apply ordinary control commands.
            t_cmd0 = mono()
            if fly or decision.phase == Phase.ARMING:
                r, p, th, y = decision.stick_bytes
                with drone.lock:
                    drone.active = True
                    drone.sticks.update(roll=r, pitch=p, thr=th, yaw=y)
                # note_stick_request must NOT run while holding drone.lock (non-reentrant).
                if hasattr(drone, "note_stick_request"):
                    drone.note_stick_request()
                if decision.phase == Phase.ARMING:
                    drone.armed = False
                elif core.state.armed:
                    drone.armed = True
            timing["command_application_ms"] = 1000.0 * (mono() - t_cmd0)

            # 5) Non-blocking diagnostics / recording (must not delay safety or commands).
            t_diag0 = mono()
            if decision.save_reference and last_frame is not None:
                save_reference_frame(last_frame, out)
            if getattr(decision, "save_local_reference", False) and save_local_reference_frame is not None:
                loc_img = tracker.take_local_ref_image()
                if loc_img is not None:
                    ref_id = int(getattr(tracker, "local_ref_id", -1) or -1)
                    if ref_id < 0:
                        ref_id = int(
                            getattr(decision, "info", {}).get("local_reference_id", -1) or -1
                        )
                    save_local_reference_frame(
                        loc_img, out, index=local_ref_save_index, reference_id=ref_id
                    )
                    local_ref_save_index += 1
            for ev_item in tracker.drain_local_events():
                ev_item = dict(ev_item)
                ev_item["t"] = float(ev_item.get("t_mono", now)) - t_start
                flight_events.append(ev_item)
            if core.state.flight_events:
                flight_events.extend(core.state.flight_events)
                core.state.flight_events.clear()
            for diag_name, diag_img in tracker.drain_diag_images():
                recorder.submit_diag(diag_name, diag_img)
            timing["diagnostic_collection_ms"] = 1000.0 * (mono() - t_diag0)
            max_diagnostic_collection_ms = max(
                max_diagnostic_collection_ms, timing["diagnostic_collection_ms"]
            )
            drops = tracker.diagnostic_drop_counts() if hasattr(tracker, "diagnostic_drop_counts") else {}
            timing["diagnostic_images_dropped"] = int(drops.get("diagnostic_images_dropped", timing["diagnostic_images_dropped"]))
            timing["diagnostic_events_dropped"] = int(drops.get("diagnostic_events_dropped", timing["diagnostic_events_dropped"]))

            exec_ms = 1000.0 * (mono() - t_iter0)
            deadline_ms = 1000.0 * CONTROL_PERIOD_S
            overrun = exec_ms - deadline_ms
            timing["control_loop_execution_ms"] = exec_ms
            if overrun > 0.0:
                timing["control_deadline_missed"] = 1
                timing["control_deadline_overrun_ms"] = overrun

            snap_for_log = new_snap if new_snap is not None else ev.latest_snap
            # Refresh rolling camera stats each control tick (acquisition-thread counters).
            if hasattr(video, "camera_stats"):
                try:
                    cs = video.camera_stats() or {}
                    last_cam_meta["camera_fps_rolling"] = cs.get(
                        "camera_fps_rolling", last_cam_meta.get("camera_fps_rolling")
                    )
                    last_cam_meta["camera_frames_decoded"] = cs.get(
                        "camera_frames_decoded", last_cam_meta.get("camera_frames_decoded")
                    )
                    last_cam_meta["camera_frames_overwritten"] = cs.get(
                        "camera_frames_overwritten",
                        last_cam_meta.get("camera_frames_overwritten"),
                    )
                except Exception:
                    pass
            last_cam_meta["camera_frames_consumed"] = int(
                getattr(vision, "frames_consumed", 0) or 0
            )
            _log_row(
                log,
                t_rel,
                decision,
                tracker,
                ctrl,
                now,
                snap_for_log,
                dt_loop,
                drone,
                timing=timing,
                cam_meta=last_cam_meta,
            )
            # Drain UDP replies from the shared TX socket (no second consumer).
            if hasattr(drone, "drain_reply_events"):
                try:
                    for rev in drone.drain_reply_events() or []:
                        udp_reply_index += 1
                        t_evt = float(rev.get("t_mono", now)) - t_start
                        gap = rev.get("gap_s")
                        udp_log.writerow(
                            [
                                f"{t_evt:.4f}",
                                rev.get("hex", ""),
                                int(rev.get("length", 0) or 0),
                                "" if gap is None else f"{float(gap):.4f}",
                                int(bool(rev.get("changed"))),
                                udp_reply_index,
                            ]
                        )
                except Exception:
                    pass

    finally:
        # If loop exited with reason but safety not yet fired
        if core.state.reason and not safety_initiated and core.state.safety != SafetyAction.NONE:
            class _D:
                pass

            d = _D()
            d.safety = core.state.safety
            d.reason = core.state.reason
            d.phase = core.state.phase
            _initiate_safety(d)
        # Cleanup must not delay safety (already initiated). Short joins only.
        vision.stop(join_timeout=0.05)
        recorder.stop(join_timeout=0.05)
        # Final drain of any buffered UDP replies.
        if hasattr(drone, "drain_reply_events"):
            try:
                for rev in drone.drain_reply_events() or []:
                    udp_reply_index += 1
                    t_evt = float(rev.get("t_mono", mono())) - t_start
                    gap = rev.get("gap_s")
                    udp_log.writerow(
                        [
                            f"{t_evt:.4f}",
                            rev.get("hex", ""),
                            int(rev.get("length", 0) or 0),
                            "" if gap is None else f"{float(gap):.4f}",
                            int(bool(rev.get("changed"))),
                            udp_reply_index,
                        ]
                    )
            except Exception:
                pass
        try:
            udp_fp.close()
        except Exception:
            pass
        try:
            log_fp.close()
        except Exception:
            pass
        wifi_summary = {}
        if hasattr(drone, "wifi_flight_summary"):
            try:
                wifi_summary = dict(drone.wifi_flight_summary() or {})
            except Exception as e:
                note(f"wifi_flight_summary failed: {e!r}")
                wifi_summary = {}
        try:
            with open(os.path.join(out, "flight_wifi_summary.json"), "w") as wf:
                json.dump(wifi_summary, wf, indent=2, default=str)
        except Exception as e:
            note(f"flight_wifi_summary.json write failed: {e!r}")
        try:
            events_path = os.path.join(out, "flight_events.json")
            with open(events_path, "w") as ef:
                json.dump(flight_events, ef, indent=2, default=str)
        except Exception as e:
            note(f"flight_events.json write failed: {e!r}")
        control_timing_summary = _control_timing_summary(
            control_intervals_ms,
            max_vision_snapshot_read_ms=max_vision_snapshot_read_ms,
            max_diagnostic_collection_ms=max_diagnostic_collection_ms,
            tracker=tracker,
        )
        try:
            with open(os.path.join(out, "flight_control_timing.json"), "w") as cf:
                json.dump(control_timing_summary, cf, indent=2, default=str)
        except Exception as e:
            note(f"flight_control_timing.json write failed: {e!r}")
        try:
            summary = tracker.flight_local_summary()
            summary["flight_events"] = flight_events
            summary["wifi"] = wifi_summary
            summary["control_timing"] = control_timing_summary
            def _phase_pct(xs, p):
                if not xs:
                    return None
                ys = sorted(xs)
                i = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
                return ys[i]

            cam_sum = {
                "camera_interface_mode": camera_interface_mode,
                "camera_interface_error_count": int(camera_interface_error_count),
                "camera_driver_class": cam_iface.get("video_class"),
                "camera_driver_module_file": cam_iface.get("video_module_file"),
            }
            if hasattr(video, "camera_stats"):
                try:
                    cam_sum.update(dict(video.camera_stats() or {}))
                except Exception as e:
                    cam_sum["camera_stats_error"] = repr(e)
            if hasattr(video, "save_native_sample"):
                try:
                    cam_sum["camera_native_sample_flight"] = video.save_native_sample(out)
                except Exception as e:
                    cam_sum["camera_native_sample_error"] = repr(e)
            cam_sum["camera_frames_consumed"] = int(
                getattr(vision, "frames_consumed", 0) or 0
            )
            decoded = int(cam_sum.get("camera_frames_decoded", 0) or 0)
            processed = int(
                getattr(tracker.camera_buffer, "frames_processed", 0) or 0
            )
            cam_sum["camera_frames_processed_by_vision"] = processed
            cam_sum["vision_vs_camera_rate"] = (
                None if decoded <= 0 else float(processed) / float(decoded)
            )
            for phase, xs in cam_phase_stats.items():
                cam_sum[f"interframe_ms_median_{phase}"] = _phase_pct(xs, 50)
                cam_sum[f"interframe_ms_p95_{phase}"] = _phase_pct(xs, 95)
                cam_sum[f"interframe_ms_max_{phase}"] = max(xs) if xs else None
                cam_sum[f"interframe_count_{phase}"] = len(xs)
            summary["camera"] = cam_sum
            with open(os.path.join(out, "flight_local_summary.json"), "w") as sf:
                json.dump(summary, sf, indent=2, default=str)
        except Exception as e:
            note(f"flight_local_summary.json write failed: {e!r}")

    st = core.state
    end_reason = st.reason or "time is up"
    held = max(0.0, mono() - st.alt_lock_t) if st.alt_lock_t else 0.0
    note(
        f"wall_hover end: {end_reason} | held {held:.1f}s/{secs:.0f}s | "
        f"soft_rekeys {tracker.soft_rekeys} recovered {tracker.recovered_matches} "
        f"confirmed_hover={int(st.confirmed_hover)} dropped_rec={recorder._dropped} | "
        f"safety_at={'' if safety_t is None else f'{safety_t - t_start:.3f}s'} | {out}"
    )
    if persist_trim and st.confirmed_hover and end_reason == "time is up":
        save_trim(ctrl.trim, source=out)
    else:
        note("wall_hover: trim.json not updated (diagnostic / unconfirmed)")

    # Artifacts only after safety initiated (or clean end with no arm)
    def _git_bg():
        try:
            push_flight_artifacts_to_git(out)
        except Exception as e:
            note(f"artifact push deferred/failed: {e!r}")

    threading.Thread(target=_git_bg, daemon=True, name="wall_hover_git").start()

    # Expose meta for tests
    run_control_loop.last_meta = dict(
        safety_initiated=safety_initiated,
        safety_t=safety_t,
        t_ref=st.t_ref,
        t_arm_done=st.t_arm_done,
        t_post_arm_ok=st.t_post_arm_ok,
        t_climb=st.t_climb,
        t_alt_lock=st.t_alt_lock,
        t_hover=st.t_hover,
        t_track_loss=st.t_track_loss,
        t_land_decision=st.t_land_decision,
        phase=st.phase.value,
        core=st,
    )
    return end_reason, out


def _tx_snapshot(drone) -> dict:
    """Requested vs last UDP send. Does not imply confirmed physical response."""
    if hasattr(drone, "get_tx_snapshot"):
        try:
            return dict(drone.get_tx_snapshot() or {})
        except Exception:
            pass
    if hasattr(drone, "tx_lock") and hasattr(drone, "tx_log"):
        try:
            with drone.tx_lock:
                return dict(drone.tx_log)
        except Exception:
            pass
    return {}


def _fmt_opt(v, fmt: str = "{:.3f}"):
    """CSV cell: empty when metric was not evaluated (None / NaN)."""
    if v is None:
        return ""
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return ""
    if fv != fv:  # NaN
        return ""
    return fmt.format(fv)


_link_snapshot_errors = 0


def _link_snapshot(drone, now_mono=None) -> dict:
    """Non-blocking Wi-Fi / UDP reply snapshot for CSV."""
    global _link_snapshot_errors
    if hasattr(drone, "get_link_snapshot"):
        try:
            return dict(drone.get_link_snapshot(now_mono) or {})
        except Exception as e:
            _link_snapshot_errors += 1
            if _link_snapshot_errors <= 3:
                print(
                    f"get_link_snapshot raised ({_link_snapshot_errors}): {e!r}\n"
                    f"{traceback.format_exc()}",
                    flush=True,
                )
            return {}
    return {}


def _control_timing_summary(
    intervals_ms,
    *,
    max_vision_snapshot_read_ms: float,
    max_diagnostic_collection_ms: float,
    tracker,
) -> dict:
    def _pct(xs, p):
        if not xs:
            return None
        ys = sorted(xs)
        i = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
        return ys[i]

    xs = [float(v) for v in intervals_ms if v == v]
    local_summary = {}
    if hasattr(tracker, "flight_local_summary"):
        try:
            local_summary = tracker.flight_local_summary() or {}
        except Exception:
            local_summary = {}
    return {
        "control_loop_interval_median_ms": _pct(xs, 50),
        "control_loop_interval_p95_ms": _pct(xs, 95),
        "control_loop_interval_p99_ms": _pct(xs, 99),
        "control_loop_interval_max_ms": max(xs) if xs else None,
        "control_loop_intervals_over_40ms": sum(1 for v in xs if v > 40.0),
        "control_loop_intervals_over_100ms": sum(1 for v in xs if v > 100.0),
        "max_vision_snapshot_read_ms": max_vision_snapshot_read_ms,
        "max_diagnostic_collection_ms": max_diagnostic_collection_ms,
        "local_validation_attempts_executed": local_summary.get(
            "local_validation_attempts_executed",
            getattr(tracker, "diag_local_validation_executed", 0),
        ),
        "local_attempts_skipped_due_to_budget": local_summary.get(
            "local_attempts_skipped_due_to_budget",
            getattr(tracker, "diag_budget_skips", 0),
        ),
    }


def _log_row(
    log, t_rel, decision, tracker, ctrl, now, snap, dt_loop, drone, timing=None, cam_meta=None
):
    tl = _tx_snapshot(drone)
    link = _link_snapshot(drone, now)
    timing = timing or {}
    cam_meta = cam_meta or {}
    drone_tx = {
        "roll": tl.get("roll", ""),
        "pitch": tl.get("pitch", ""),
        "thr": tl.get("thr", ""),
        "t": f"{tl.get('t_mono', 0):.4f}" if tl.get("t_mono") else "",
        "seq": tl.get("seq", ""),
        "ok": int(bool(tl.get("ok"))) if "ok" in tl else "",
    }
    meas = snap.measurement if snap else None
    info = decision.info
    log.writerow(
        [
            f"{t_rel:.2f}",
            decision.phase.value,
            int(decision.m_ok),
            f"{decision.obs.get('x', 0):.1f}",
            f"{decision.obs.get('y', 0):.1f}",
            f"{decision.obs.get('s', 1):.3f}",
            int(decision.obs.get("n", 0)),
            tracker.soft_rekeys + tracker.hard_resets,
            f"{info.get('vx', decision.obs.get('vx', 0)):.1f}",
            f"{info.get('obs_vy', info.get('vy', decision.obs.get('vy', 0))):.1f}",
            f"{info.get('vs', 0):.3f}",
            int(decision.ignore_y),
            int(decision.armed),
            "" if decision.hover_thr is None else decision.hover_thr,
            decision.close_extra,
            decision.req_roll,
            decision.req_pitch,
            decision.req_thr,
            f"{info.get('trim_r', ctrl.trim[0]):.2f}",
            f"{info.get('trim_p', ctrl.trim[1]):.2f}",
            f"{info.get('trim_t', ctrl.trim[2]):.2f}",
            f"{info.get('roll_push', 0):.1f}",
            meas.frame_id if meas else "",
            meas.measurement_id if meas else "",
            f"{meas.capture_t:.4f}" if meas else "",
            f"{meas.processing_duration_ms:.1f}" if meas else "",
            f"{meas.age_ms(now):.1f}" if meas else "",
            f"{1000.0 * dt_loop:.1f}",
            snap.state.value if snap else "WAITING_FOR_REFERENCE",
            int(decision.m_ok),
            meas.pose_mode.value if meas else "UNKNOWN",
            decision.meas_kind.value,
            meas.reference_id if meas else "",
            meas.match_method if meas else "",
            meas.inlier_count if meas else 0,
            decision.req_roll,
            decision.req_pitch,
            decision.req_thr,
            drone_tx.get("roll", ""),
            drone_tx.get("pitch", ""),
            drone_tx.get("thr", ""),
            drone_tx.get("t", ""),
            drone_tx.get("seq", ""),
            drone_tx.get("ok", ""),
            int(meas.absolute_to_origin) if meas else 0,
            decision.hover_streak,
            int(decision.confirmed_hover),
            f"{float(info.get('obs_vx', decision.obs.get('vx', 0))):.6f}",
            f"{float(info.get('obs_vy', decision.obs.get('vy', 0))):.6f}",
            int(decision.alt_lock_streak),
            int(float(info.get("vertical_reversal_detected", 0))),
            int(float(info.get("altitude_lock_candidate", 0))),
            info.get("altitude_lock_rejection_reason", ""),
            f"{float(info.get('y_baseline', 0)):.3f}",
            int(float(info.get("alt_locked", 0))),
            (
                f"{float(info.get('stop_climb_elapsed_s')):.3f}"
                if info.get("stop_climb_elapsed_s") not in ("", None)
                else ""
            ),
            info.get("y_lock_reason", "") or "",
            (
                f"{float(info.get('y_lock_target')):.3f}"
                if info.get("y_lock_target") not in ("", None)
                else ""
            ),
            int(float(info.get("y_lock_timeout_pending", 0) or 0)),
            info.get("y_lock_timeout_source", "") or "",
            (
                f"{float(info.get('y_lock_timeout_meas_age_ms')):.1f}"
                if info.get("y_lock_timeout_meas_age_ms") not in ("", None)
                else ""
            ),
            int(float(info.get("y_lock_timeout_frame_id", -1) or -1)),
            info.get("roll_limit_mode", "") or "",
            int(float(info.get("roll_limit_value", 0) or 0)),
            int(float(info.get("roll_saturated", 0) or 0)),
            int(float(info.get("roll_before_limit", 0) or 0)),
            int(float(info.get("initial_climb_started", 0))),
            int(float(info.get("liftoff_confirmed", 0))),
            f"{float(info.get('thr_phase_base', 0)):.2f}",
            f"{float(info.get('thr_alt', 0)):.2f}",
            f"{float(info.get('thr_att', 0)):.2f}",
            f"{float(info.get('thr_final', decision.req_thr)):.2f}",
            f"{float(info.get('vs_filt', info.get('vs', 0))):.4f}",
            f"{float(info.get('s_pred', decision.obs.get('s', 1))):.4f}",
            f"{float(info.get('pitch_from_s', 0)):.2f}",
            f"{float(info.get('pitch_from_vs', 0)):.2f}",
            int(float(info.get("relative_damping_active", 0))),
            info.get("attitude_suppress_reason", ""),
            int(float(info.get("close_relieved", 0))),
            f"{float(info.get('close_release_rate', 0)):.1f}",
            info.get("close_release_reason", ""),
            f"{float(info.get('close_extra_before_release', 0)):.2f}",
            int(float(info.get("pitch_before_close_extra", 0))),
            int(float(info.get("pitch_after_close_extra", 0))),
            int(float(info.get("local_reference_id", -1))),
            int(float(info.get("local_reference_active", 0))),
            f"{float(info.get('local_reference_age_ms', 0)):.1f}",
            _fmt_opt(info.get("local_candidate_score"), "{:.3f}"),
            int(float(info.get("local_validation_streak", 0))),
            info.get("local_rejection_reason", ""),
            int(float(info.get("local_reset_count", 0))),
            f"{float(info.get('time_since_absolute_ms', 0)):.1f}",
            f"{float(info.get('time_since_usable_visual_ms', 0)):.1f}",
            int(float(info.get("degraded_hover_active", 0))),
            f"{float(info.get('degraded_hover_duration_ms', 0)):.1f}",
            info.get("active_control_source", "") or "",
            info.get("degraded_hover_entry_reason", "") or "",
            info.get("degraded_hover_exit_reason", "") or "",
            f"{float(info.get('reliable_visual_age_ms', 0)):.1f}",
            f"{float(info.get('relative_only_duration_ms', 0)):.1f}",
            f"{float(info.get('accumulated_relative_displacement', 0)):.2f}",
            f"{float(info.get('accumulated_tracking_uncertainty', 0)):.2f}",
            info.get("landing_trigger_reason", "") or "",
            int(float(info.get("absolute_recovery_attempts", 0))),
            int(float(info.get("absolute_recovery_success", 0))),
            f"{float(info.get('local_x', 0)):.2f}",
            f"{float(info.get('local_y', 0)):.2f}",
            f"{float(info.get('local_scale', 1)):.3f}",
            int(float(info.get("local_acquisition_attempted", 0))),
            info.get("local_acquisition_state", ""),
            int(float(info.get("local_candidate_count", 0))),
            int(float(info.get("local_candidate_frame_id", -1))),
            _fmt_opt(info.get("local_candidate_age_ms"), "{:.1f}"),
            _fmt_opt(info.get("local_candidate_sharpness"), "{:.1f}"),
            "" if info.get("local_candidate_feature_count") is None else int(info.get("local_candidate_feature_count")),
            _fmt_opt(info.get("local_candidate_spatial_coverage"), "{:.4f}"),
            "" if info.get("local_validation_inliers") is None else int(info.get("local_validation_inliers")),
            _fmt_opt(info.get("local_validation_inlier_ratio"), "{:.3f}"),
            _fmt_opt(info.get("local_validation_reprojection_error"), "{:.3f}"),
            _fmt_opt(info.get("local_validation_rotation"), "{:.2f}"),
            _fmt_opt(info.get("local_validation_translation"), "{:.2f}"),
            _fmt_opt(info.get("local_validation_scale"), "{:.3f}"),
            int(float(info.get("local_validation_required", 3))),
            _fmt_opt(info.get("local_rejection_value"), "{:.4f}"),
            _fmt_opt(info.get("local_rejection_threshold"), "{:.4f}"),
            _fmt_opt(info.get("frame_processing_budget_ms"), "{:.1f}"),
            _fmt_opt(info.get("absolute_matching_duration_ms"), "{:.1f}"),
            _fmt_opt(info.get("absolute_relocalization_duration_ms"), "{:.1f}"),
            _fmt_opt(info.get("local_candidate_selection_duration_ms"), "{:.1f}"),
            _fmt_opt(info.get("local_validation_duration_ms"), "{:.1f}"),
            _fmt_opt(info.get("budget_remaining_before_local_ms"), "{:.1f}"),
            _fmt_opt(info.get("budget_remaining_after_local_ms"), "{:.1f}"),
            int(float(info.get("local_skipped_due_to_budget", 0))),
            int(float(info.get("local_acquisition_attempt_count", 0))),
            f"{getattr(meas, 'theta_deg', 0.0):.2f}" if meas else "",
            f"{getattr(meas, 'dtheta_deg', 0.0):.2f}" if meas else "",
            f"{getattr(meas, 'spatial_coverage', 0.0):.4f}" if meas else "",
            f"{getattr(meas, 'reprojection_error', float('nan')):.3f}" if meas else "",
            getattr(meas, "chain_depth", "") if meas else "",
            f"{getattr(meas, 'chain_uncertainty', 0.0):.3f}" if meas else "",
            getattr(meas, "suppress_reasons", "") if meas else "",
            int(bool(getattr(meas, "budget_exhausted", False))) if meas else "",
            "" if link.get("ping_ms") is None else int(link.get("ping_ms")),
            _fmt_opt(link.get("ping_age_ms"), "{:.1f}"),
            _fmt_opt(link.get("reply_age_s"), "{:.3f}"),
            link.get("last_reply_hex", "") or "",
            "" if link.get("reply_count") is None else int(link.get("reply_count")),
            "" if link.get("ping_timeout_count") is None else int(link.get("ping_timeout_count")),
            ""
            if link.get("consecutive_ping_timeouts") is None
            else int(link.get("consecutive_ping_timeouts")),
            _fmt_opt(getattr(meas, "local_budget_allocated_ms", None) if meas else None, "{:.1f}"),
            _fmt_opt(getattr(meas, "local_budget_used_ms", None) if meas else None, "{:.1f}"),
            _fmt_opt(getattr(meas, "absolute_budget_allocated_ms", None) if meas else None, "{:.1f}"),
            _fmt_opt(getattr(meas, "absolute_budget_used_ms", None) if meas else None, "{:.1f}"),
            getattr(meas, "recovery_scheduling_mode", "") if meas else "",
            int(bool(getattr(meas, "absolute_skipped_due_to_budget", False))) if meas else "",
            int(bool(getattr(meas, "absolute_matching_attempted", False))) if meas else "",
            int(bool(getattr(meas, "absolute_matching_failed", False))) if meas else "",
            int(bool(getattr(meas, "absolute_matching_skipped", False))) if meas else "",
            getattr(meas, "wide_matching_skip_reason", "") if meas else "",
            _fmt_opt(getattr(meas, "budget_remaining_at_skip_ms", None) if meas else None, "{:.1f}"),
            _fmt_opt(getattr(meas, "frame_budget_overrun_ms", None) if meas else None, "{:.1f}"),
            int(bool(getattr(meas, "local_processed_before_absolute", False))) if meas else "",
            getattr(meas, "slowest_matching_operation", "") if meas else "",
            _fmt_opt(getattr(meas, "slowest_matching_operation_ms", None) if meas else None, "{:.1f}"),
            _fmt_opt(timing.get("control_loop_execution_ms"), "{:.2f}"),
            _fmt_opt(timing.get("vision_submit_ms"), "{:.2f}"),
            _fmt_opt(timing.get("vision_snapshot_read_ms"), "{:.2f}"),
            _fmt_opt(timing.get("control_decision_ms"), "{:.2f}"),
            _fmt_opt(timing.get("command_application_ms"), "{:.2f}"),
            _fmt_opt(timing.get("diagnostic_collection_ms"), "{:.2f}"),
            _fmt_opt(timing.get("recording_enqueue_ms"), "{:.2f}"),
            int(timing.get("control_deadline_missed", 0) or 0),
            _fmt_opt(timing.get("control_deadline_overrun_ms"), "{:.2f}"),
            int(timing.get("diagnostic_images_dropped", 0) or 0),
            int(timing.get("diagnostic_events_dropped", 0) or 0),
            int(getattr(meas, "local_recovery_episode_id", 0) or 0) if meas else "",
            _fmt_opt(getattr(meas, "local_loss_start_time", None) if meas else None, "{:.4f}"),
            _fmt_opt(getattr(meas, "local_candidate_quality_score", None) if meas else None, "{:.4f}"),
            _fmt_opt(getattr(meas, "local_candidate_recency_weight", None) if meas else None, "{:.4f}"),
            _fmt_opt(getattr(meas, "local_candidate_final_score", None) if meas else None, "{:.4f}"),
            int(getattr(meas, "local_eligible_candidate_count", 0) or 0) if meas else "",
            int(getattr(meas, "local_expired_candidate_count", 0) or 0) if meas else "",
            int(getattr(meas, "local_failed_candidate_count", 0) or 0) if meas else "",
            int(bool(getattr(meas, "local_candidate_from_current_episode", False))) if meas else "",
            _fmt_opt(getattr(meas, "local_pending_age_ms", None) if meas else None, "{:.1f}"),
            int(bool(getattr(meas, "local_validation_attempted", False))) if meas else "",
            int(bool(getattr(meas, "local_immediate_validation", False))) if meas else "",
            getattr(meas, "local_tracking_state", "") if meas else "",
            int(getattr(meas, "local_reference_generation", 0) or 0) if meas else 0,
            int(getattr(meas, "local_consecutive_failures", 0) or 0) if meas else 0,
            _fmt_opt(getattr(meas, "local_last_success_age_ms", None) if meas else None, "{:.1f}"),
            getattr(meas, "local_loss_reason", "") if meas else "",
            int(getattr(meas, "local_loss_frame_id", -1) if meas else -1),
            int(bool(getattr(meas, "local_reacquisition_started", False))) if meas else 0,
            int(getattr(meas, "local_reacquisition_attempt_count", 0) or 0) if meas else 0,
            int(getattr(meas, "local_reacquisition_success_count", 0) or 0) if meas else 0,
            _fmt_opt(getattr(meas, "local_reacquisition_duration_ms", None) if meas else None, "{:.1f}"),
            int(getattr(meas, "local_previous_reference_id", -1) if meas else -1),
            int(getattr(meas, "local_replacement_reference_id", -1) if meas else -1),
            int(bool(getattr(meas, "local_replacement_linked_to_previous", False))) if meas else 0,
            int(getattr(meas, "local_replacement_validation_streak", 0) or 0) if meas else 0,
            getattr(meas, "local_replacement_block_reason", "") if meas else "",
            _fmt_opt(getattr(meas, "local_reset_cooldown_remaining_ms", None) if meas else None, "{:.1f}"),
            _fmt_opt(getattr(meas, "absolute_watchdog_remaining_ms", None) if meas else None, "{:.1f}"),
            int(getattr(meas, "camera_frame_id", 0) or 0) if meas else "",
            _fmt_opt(getattr(meas, "camera_capture_timestamp", None) if meas else None, "{:.4f}"),
            int(getattr(meas, "camera_buffer_size", 0) or 0) if meas else "",
            int(getattr(meas, "camera_frames_received", 0) or 0) if meas else "",
            int(getattr(meas, "camera_frames_processed", 0) or 0) if meas else "",
            int(getattr(meas, "camera_frames_skipped", 0) or 0) if meas else "",
            _fmt_opt(getattr(meas, "vision_queue_age_ms", None) if meas else None, "{:.1f}"),
            _fmt_opt(getattr(meas, "vision_total_age_ms", None) if meas else None, "{:.1f}"),
            int(bool(getattr(meas, "vision_deadline_exceeded", False))) if meas else "",
            int(getattr(meas, "vision_deadline_exceeded_count", 0) or 0) if meas else "",
            int(bool(getattr(meas, "stale_result_discarded", False))) if meas else "",
            int(getattr(meas, "stale_result_discarded_count", 0) or 0) if meas else "",
            int(bool(getattr(meas, "wide_matching_attempted", False))) if meas else "",
            int(bool(getattr(meas, "wide_matching_skipped", False))) if meas else "",
            _fmt_opt(getattr(meas, "wide_matching_duration_ms", None) if meas else None, "{:.1f}"),
            int(bool(getattr(meas, "background_recovery_active", False))) if meas else "",
            _fmt_opt(getattr(meas, "background_recovery_result_age_ms", None) if meas else None, "{:.1f}"),
            int(bool(getattr(meas, "background_recovery_result_discarded", False))) if meas else "",
            int(bool(getattr(meas, "immediate_local_recovery_triggered", False))) if meas else "",
            getattr(meas, "immediate_local_recovery_reason", "") if meas else "",
            int(getattr(meas, "buffered_reference_candidates_available", 0) or 0) if meas else "",
            int(getattr(meas, "buffered_validation_frames_used", 0) or 0) if meas else "",
            _fmt_opt(getattr(meas, "selected_reference_age_ms", None) if meas else None, "{:.1f}"),
            int(getattr(meas, "primary_reference_id", -1) if meas else getattr(tracker, "current_ref_id", -1)),
            getattr(meas, "primary_reference_status", "") if meas else getattr(tracker, "current_ref_status", ""),
            int(getattr(meas, "backup_reference_id", -1) if meas else getattr(tracker, "backup_ref_id", -1)),
            int(getattr(meas, "candidate_reference_id", -1) if meas else -1),
            _fmt_opt(getattr(meas, "candidate_age_ms", None) if meas else None, "{:.1f}"),
            _fmt_opt(getattr(meas, "candidate_sharpness", None) if meas else None, "{:.1f}"),
            ""
            if not meas or getattr(meas, "candidate_feature_count", None) is None
            else int(meas.candidate_feature_count),
            int(getattr(meas, "candidate_validation_streak", 0) or 0) if meas else 0,
            ""
            if not meas or getattr(meas, "candidate_validation_inliers", None) is None
            else int(meas.candidate_validation_inliers),
            _fmt_opt(getattr(meas, "candidate_validation_coverage", None) if meas else None, "{:.4f}"),
            getattr(meas, "candidate_rejection_reason", "") if meas else "",
            getattr(meas, "candidate_promotion_reason", "") if meas else "",
            _fmt_opt(
                getattr(meas, "candidate_transform_consistency_error", None) if meas else None,
                "{:.2f}",
            ),
            int(getattr(meas, "reference_used_for_measurement", -1) if meas else -1),
            getattr(meas, "measurement_reference_status", "") if meas else "",
            int(bool(getattr(meas, "history_match_used", False))) if meas else 0,
            int(bool(getattr(meas, "history_promotion_attempted", False))) if meas else 0,
            int(bool(getattr(meas, "history_promotion_blocked", False))) if meas else 0,
            getattr(meas, "history_promotion_block_reason", "") if meas else "",
            (
                getattr(meas, "reference_change_reason", "")
                or getattr(tracker, "ref_change_reason", "")
                if meas is not None or tracker is not None
                else ""
            ),
            int(getattr(meas, "promotion_validation_count", 0) or 0) if meas else 0,
            _fmt_opt(cam_meta.get("camera_decode_timestamp"), "{:.4f}"),
            _fmt_opt(cam_meta.get("camera_interframe_ms"), "{:.1f}"),
            _fmt_opt(cam_meta.get("camera_read_duration_ms"), "{:.1f}"),
            _fmt_opt(cam_meta.get("camera_publish_age_ms"), "{:.1f}"),
            _fmt_opt(cam_meta.get("camera_fps_rolling"), "{:.2f}"),
            int(cam_meta.get("camera_frames_decoded", 0) or 0),
            int(cam_meta.get("camera_frames_consumed", 0) or 0),
            int(cam_meta.get("camera_frames_overwritten", 0) or 0),
            int(cam_meta.get("camera_frames_skipped", 0) or 0),
            _fmt_opt(cam_meta.get("vision_input_age_ms"), "{:.1f}"),
            # Defaults must be literals: this helper cannot see run_control_loop locals
            # (NameError on camera_interface_mode crashed pre-takeoff flights 134646/700/743).
            cam_meta.get("camera_interface_mode", ""),
            int(cam_meta.get("camera_interface_error_count", 0) or 0),
        ]
    )
