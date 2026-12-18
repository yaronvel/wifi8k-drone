"""Execute _log_row + run_control_loop offline (no drone).

Catches the NameError that crashed 20261215-134646/700/743 before takeoff.
"""
from __future__ import annotations

import csv
import io
import os
import py_compile
import sys
import tempfile
import threading
import time
import types
import unittest
from collections import deque
from dataclasses import dataclass
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MATCHER = os.path.join(HERE, "wall_flow_v3.py")

from wall_hover_core import Phase
from wall_hover_runtime import (
    _log_row,
    ensure_camera_decoder_interface,
    inspect_camera_interface,
    reload_ufo_fly_driver,
    run_control_loop,
)
import wall_hover
import ufo_fly


EXPECTED_CSV_COLUMNS = 417  # thr_alt_raw + alt_cut_*


def _header_fields_from_runtime() -> list:
    """Parse the production CSV header definition (must stay in sync with _log_row)."""
    path = os.path.join(HERE, "wall_hover_runtime.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    # Extract the log.writerow(( ... )) header near run start.
    start = src.find("log.writerow(")
    assert start > 0
    end = src.find("udp_path", start)
    assert end > start
    chunk = src[start:end]
    fields = []
    for q in __import__("re").findall(r'"([^"]*)"', chunk):
        fields.extend(q.split())
    return fields


class _FakeDecision:
    def __init__(self, cam_mode_note=None):
        from wall_hover_core import MeasEventKind

        self.phase = Phase.ARMING
        self.m_ok = False
        self.obs = {"x": 0, "y": 0, "s": 1, "n": 0, "vx": 0, "vy": 0, "vs": 0}
        self.info = {
            "vx": 0,
            "vy": 0,
            "vs": 0,
            "obs_vx": 0,
            "obs_vy": 0,
            "trim_r": 0,
            "trim_p": 0,
            "trim_t": 0,
            "roll_push": 0,
            "vertical_reversal_detected": 0,
            "altitude_lock_candidate": 0,
            "altitude_lock_rejection_reason": "",
            "y_baseline": 0,
            "alt_locked": 0,
            "initial_climb_started": 0,
            "liftoff_confirmed": 0,
            "thr_phase_base": 0,
            "thr_alt": 0,
            "thr_alt_raw": 0,
            "thr_att": 0,
            "alt_cut_eligible": 0,
            "alt_cut_allow": 0,
            "thr_final": 128,
            "vs_filt": 0,
            "s_pred": 1,
            "pitch_from_s": 0,
            "pitch_from_vs": 0,
            "relative_damping_active": 0,
            "attitude_suppress_reason": "",
            "close_relieved": 0,
            "close_release_rate": 0,
            "close_release_reason": "",
            "close_extra_before_release": 0,
            "pitch_before_close_extra": 0,
            "pitch_after_close_extra": 0,
        }
        self.ignore_y = False
        self.armed = False
        self.hover_thr = None
        self.close_extra = 0
        self.req_roll = 0
        self.req_pitch = 0
        self.req_thr = 128
        self.meas_kind = MeasEventKind.NONE
        self.hover_streak = 0
        self.confirmed_hover = False
        self.alt_lock_streak = 0


class _FakeTracker:
    current_ref_id = 1
    backup_ref_id = -1
    ref_change_reason = ""
    current_ref_status = ""
    soft_rekeys = 0
    hard_resets = 0


class _FakeCtrl:
    trim = np.array([0.0, 0.0, 0.0])
    pitch_bias = 0.0


class _FakeDrone:
    def get_tx_snapshot(self):
        return dict(seq=1, t_mono=1.0, ok=True, roll=0, pitch=0, thr=0)

    def get_link_snapshot(self, now_mono=None):
        return dict(
            ping_ms=None,
            ping_age_ms=None,
            reply_age_s=None,
            last_reply_hex="",
            reply_count=0,
            ping_timeout_count=0,
            consecutive_ping_timeouts=0,
        )


class _ListWriter:
    def __init__(self):
        self.rows = []

    def writerow(self, row):
        self.rows.append(list(row))


@dataclass
class FakeSnapshot:
    frame_id: int
    decode_t: float
    image: np.ndarray
    read_duration_ms: float
    interframe_ms: float


class FakeDecoderVideo:
    def __init__(self):
        self.frame = None
        self.fps = 20.0
        self.stop = threading.Event()
        self._lock = threading.Lock()
        self._latest = None
        self._frame_id = 0
        self._consumed_id = 0
        self.frames_decoded = 0
        self.frames_overwritten = 0
        self.frames_skipped = 0

    def publish(self, image, decode_t, interframe_ms=50.0):
        with self._lock:
            self._frame_id += 1
            snap = FakeSnapshot(self._frame_id, decode_t, image, 2.0, interframe_ms)
            self._latest = snap
            self.frame = image
            self.frames_decoded += 1
            return snap

    def take_if_newer(self, last_id=0):
        with self._lock:
            snap = self._latest
            if snap is None or snap.frame_id <= int(last_id):
                return None
            self._consumed_id = max(self._consumed_id, snap.frame_id)
            return snap

    def camera_stats(self):
        return {
            "camera_fps_rolling": self.fps,
            "camera_frames_decoded": self.frames_decoded,
            "camera_frames_overwritten": self.frames_overwritten,
        }


class LegacyVideo:
    def __init__(self):
        self.frame = None
        self.fps = 0.0
        self.stop = threading.Event()


class MockDrone:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.sticks = dict(roll=128, pitch=128, thr=128, yaw=128)
        self.armed = False
        self.active = False
        self.emergencies = 0
        self.tx_lock = threading.Lock()
        self.tx_seq = 0
        self.tx_log = dict(seq=0, t_mono=0.0, ok=True, roll=0, pitch=0, thr=0)
        self._req_seq = 0
        self._last_tx_req_seq = 0

    def emergency(self):
        self.emergencies += 1

    def note_stick_request(self):
        with self.tx_lock:
            self._req_seq += 1

    def ensure_ping_monitor(self):
        return None

    def reset_link_stats(self):
        return None

    def get_link_snapshot(self, now_mono=None):
        return dict(
            ping_ms=None,
            ping_age_ms=None,
            reply_age_s=None,
            last_reply_hex="",
            reply_count=0,
            ping_timeout_count=0,
            consecutive_ping_timeouts=0,
        )

    def get_tx_snapshot(self):
        with self.tx_lock:
            return dict(self.tx_log)

    def wifi_flight_summary(self):
        return {}

    def drain_reply_events(self):
        return []


class MockKeys:
    def kbhit(self):
        return False

    def getch(self):
        return b""


def _textured(seed=0):
    rng = np.random.RandomState(seed)
    g = rng.randint(0, 255, (240, 320), dtype=np.uint8)
    for i in range(20):
        cv2.rectangle(g, (10 + i * 12, 10), (20 + i * 12, 80), int(200 - i), -1)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


class LogRowCameraFixTests(unittest.TestCase):
    def test_py_compile_console_and_modified_modules(self):
        """Regression: console.py must compile (global video before use)."""
        mods = [
            "console.py",
            "wall_hover_runtime.py",
            "wall_hover_vision.py",
            "ufo_fly.py",
            "test_log_row_camera_fix.py",
            "test_reference_probation_invariants.py",
            "test_camera_decoder_interface.py",
            "compare_reference_probation_replay.py",
        ]
        for name in mods:
            path = os.path.join(HERE, name)
            self.assertTrue(os.path.isfile(path), path)
            py_compile.compile(path, doraise=True)

    def test_header_has_exactly_217_columns(self):
        fields = _header_fields_from_runtime()
        self.assertEqual(len(fields), EXPECTED_CSV_COLUMNS, fields[-10:])

    def _call_log_row(self, cam_meta):
        w = _ListWriter()
        # Must not raise NameError even when defaults would have referenced
        # run_control_loop locals (the 134646 crash).
        _log_row(
            w,
            0.05,
            _FakeDecision(),
            _FakeTracker(),
            _FakeCtrl(),
            1.0,
            None,
            0.05,
            _FakeDrone(),
            timing={},
            cam_meta=cam_meta,
        )
        self.assertEqual(len(w.rows), 1)
        return w.rows[0]

    def test_log_row_decoder_snapshot(self):
        row = self._call_log_row(
            {
                "camera_interface_mode": "DECODER_SNAPSHOT",
                "camera_interface_error_count": 0,
                "camera_decode_timestamp": 1.23,
                "camera_interframe_ms": 50.0,
                "camera_read_duration_ms": 2.0,
                "camera_publish_age_ms": 3.0,
                "camera_fps_rolling": 20.0,
                "camera_frames_decoded": 5,
                "camera_frames_consumed": 4,
                "camera_frames_overwritten": 1,
                "camera_frames_skipped": 0,
                "vision_input_age_ms": 3.0,
            }
        )
        self.assertEqual(len(row), EXPECTED_CSV_COLUMNS)
        fields = _header_fields_from_runtime()
        self.assertEqual(row[fields.index("camera_interface_mode")], "DECODER_SNAPSHOT")
        self.assertEqual(row[fields.index("camera_interface_error_count")], 0)
        self.assertEqual(row[fields.index("preprocess")], "none")
        self.assertEqual(row[fields.index("track_class")], "lost")
        self.assertEqual(row[fields.index("n_detected")], 0)
        self.assertEqual(row[fields.index("reference_age_ms")], "")

    def test_log_row_legacy_fallback(self):
        row = self._call_log_row({"camera_interface_mode": "LEGACY_FALLBACK"})
        self.assertEqual(len(row), EXPECTED_CSV_COLUMNS)
        fields = _header_fields_from_runtime()
        self.assertEqual(row[fields.index("camera_interface_mode")], "LEGACY_FALLBACK")

    def test_log_row_interface_error(self):
        row = self._call_log_row(
            {
                "camera_interface_mode": "INTERFACE_ERROR",
                "camera_interface_error_count": 3,
            }
        )
        self.assertEqual(len(row), EXPECTED_CSV_COLUMNS)
        fields = _header_fields_from_runtime()
        self.assertEqual(row[fields.index("camera_interface_mode")], "INTERFACE_ERROR")
        self.assertEqual(row[fields.index("camera_interface_error_count")], 3)

    def test_log_row_missing_cam_meta(self):
        row = self._call_log_row(None)
        self.assertEqual(len(row), EXPECTED_CSV_COLUMNS)
        fields = _header_fields_from_runtime()
        self.assertEqual(row[fields.index("camera_interface_mode")], "")
        self.assertEqual(row[fields.index("camera_interface_error_count")], 0)

    def test_log_row_empty_cam_meta(self):
        row = self._call_log_row({})
        self.assertEqual(len(row), EXPECTED_CSV_COLUMNS)
        fields = _header_fields_from_runtime()
        self.assertEqual(row[fields.index("camera_interface_mode")], "")
        self.assertEqual(row[fields.index("camera_interface_error_count")], 0)

    def test_ufo_fly_video_exposes_decoder_api(self):
        self.assertTrue(callable(getattr(ufo_fly.Video, "take_if_newer", None)))
        self.assertTrue(callable(getattr(ufo_fly.Video, "camera_stats", None)))

    def test_reload_helper_noop_when_current(self):
        notes = []
        mod = reload_ufo_fly_driver(notes.append)
        self.assertTrue(hasattr(mod.Video, "take_if_newer"))
        self.assertEqual(notes, [])  # already current — no reload noise

    def test_ensure_upgrades_after_stale_module_reload(self):
        """Simulate console that imported an old Video class, then disk has new API."""
        notes = []
        legacy = LegacyVideo()

        class NewVideo(FakeDecoderVideo):
            pass

        fake = types.ModuleType("ufo_fly")
        fake.Video = NewVideo
        fake.__file__ = "<fake_ufo_fly>"

        with mock.patch.dict(sys.modules, {"ufo_fly": fake}):
            # First inspect sees legacy instance.
            self.assertEqual(
                inspect_camera_interface(legacy)["camera_interface_mode"], "LEGACY_FALLBACK"
            )
            video, info = ensure_camera_decoder_interface(legacy, notes.append)
        self.assertEqual(info["camera_interface_mode"], "DECODER_SNAPSHOT")
        self.assertTrue(callable(getattr(video, "take_if_newer", None)))
        self.assertTrue(any("recreating" in n for n in notes))

    def test_run_control_loop_writes_multiple_csv_rows_and_arms(self):
        """Full production path: fake decoder camera + fake drone, no network."""
        video = FakeDecoderVideo()
        drone = MockDrone()
        keys = MockKeys()
        out = tempfile.mkdtemp(prefix="wh_logfix_")
        stop = threading.Event()

        def feeder():
            i = 0
            t0 = time.monotonic()
            while not stop.is_set():
                video.publish(_textured(i), time.monotonic() - t0 + 1.0, interframe_ms=50.0)
                i += 1
                time.sleep(0.03)

        th = threading.Thread(target=feeder, daemon=True)
        th.start()
        notes = []
        # LAND keeps the control loop. Unblock the test once rows exist.
        threading.Timer(6.0, drone.stop.set).start()
        try:
            reason, out_dir = run_control_loop(
                drone=drone,
                video=video,
                secs=1.2,
                ctrl=wall_hover.WallHoverControl(pitch_bias=0, trim=(0.0, 0.0, 0.0)),
                matcher_path=MATCHER,
                msvcrt=keys,
                fly=False,
                persist_trim=False,
                out=out,
                note=notes.append,
                save_reference_frame=lambda *a, **k: None,
                push_flight_artifacts_to_git=lambda *a, **k: None,
                arm_motors=wall_hover.arm_motors,
                save_trim=lambda *a, **k: None,
                fence=wall_hover.fence,
                CLIMB_THR=wall_hover.CLIMB_THR,
                CLIMB_GIVE_UP=8.0,
                Y_CLIMB_PX=wall_hover.Y_CLIMB_PX,
                LIFT_PX=wall_hover.LIFT_PX,
                STOP_CLIMB_AFTER_S=0.2,
                STOP_CLIMB_THR=wall_hover.STOP_CLIMB_THR,
                FLOAT_THR=wall_hover.FLOAT_THR,
                VY_LOCK_THRESH_PX_S=wall_hover.VY_LOCK_THRESH_PX_S,
                VY_LOCK_STREAK=wall_hover.VY_LOCK_STREAK,
                ALT_LOCK_GIVE_UP_S=3.0,
                CLOSE_START=wall_hover.CLOSE_START,
                CLOSE_STEP=wall_hover.CLOSE_STEP,
                CLOSE_STEP_S=wall_hover.CLOSE_STEP_S,
                CLOSE_MAX_EXTRA=wall_hover.CLOSE_MAX_EXTRA,
                CLOSE_SETTLE_DS=wall_hover.CLOSE_SETTLE_DS,
                CLOSE_VS_RELIEF=wall_hover.CLOSE_VS_RELIEF,
                TAKEOFF_ROLL_GAIN=wall_hover.TAKEOFF_ROLL_GAIN,
                TAKEOFF_PITCH_GAIN=wall_hover.TAKEOFF_PITCH_GAIN,
                TAKEOFF_ROLL_LIMIT=wall_hover.TAKEOFF_ROLL_LIMIT,
                CLOSE_ROLL_LIMIT=wall_hover.CLOSE_ROLL_LIMIT,
                TAKEOFF_CLOSE_STEP=wall_hover.TAKEOFF_CLOSE_STEP,
                DEBUG_ROLL_ZERO=True,
            )
        finally:
            stop.set()
            th.join(timeout=2.0)

        # Must not have crashed in _log_row with NameError.
        self.assertFalse(any("camera_interface_mode" in n and "Error" in n for n in notes))
        self.assertFalse(any("NameError" in n for n in notes))
        log_path = os.path.join(out_dir, "log.csv")
        self.assertTrue(os.path.isfile(log_path), log_path)
        with open(log_path, newline="") as f:
            rows = list(csv.reader(f))
        self.assertGreaterEqual(len(rows), 3, "header + multiple data rows required")
        self.assertEqual(len(rows[0]), EXPECTED_CSV_COLUMNS)
        for i, row in enumerate(rows[1:], start=1):
            self.assertEqual(len(row), EXPECTED_CSV_COLUMNS, f"row {i} width mismatch")
        # Camera mode should be DECODER_SNAPSHOT when fake decoder is used.
        mode_idx = rows[0].index("camera_interface_mode")
        modes = {r[mode_idx] for r in rows[1:] if r[mode_idx]}
        self.assertIn("DECODER_SNAPSHOT", modes)
        meta = getattr(run_control_loop, "last_meta", {})
        # Progressed past idle into arm / later phases under fake camera.
        phase = str(meta.get("phase", ""))
        self.assertTrue(phase, meta)
        self.assertNotEqual(phase.lower(), "idle")


if __name__ == "__main__":
    unittest.main()
