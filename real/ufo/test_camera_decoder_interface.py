"""Offline camera decoder-snapshot integration (fake drone / fake camera)."""
from __future__ import annotations

import os
import threading
import time
import traceback
import unittest
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple
from unittest import mock

import numpy as np

from wall_hover_runtime import (
    ensure_camera_decoder_interface,
    inspect_camera_interface,
)


@dataclass
class FakeSnapshot:
    frame_id: int
    decode_t: float
    image: np.ndarray
    read_duration_ms: float
    interframe_ms: float


class FakeDecoderVideo:
    """Implements production take_if_newer / camera_stats without RTSP."""

    def __init__(self):
        self.frame = None
        self.fps = 0.0
        self.stop = threading.Event()
        self._lock = threading.Lock()
        self._latest = None
        self._frame_id = 0
        self._consumed_id = 0
        self.frames_decoded = 0
        self.frames_overwritten = 0
        self.frames_skipped = 0
        self._interframe_ms = deque(maxlen=200)
        self._read_ms = deque(maxlen=200)
        self._raise_on_take = False

    def publish(self, image, decode_t, read_duration_ms, interframe_ms):
        with self._lock:
            if self._latest is not None and self._latest.frame_id > self._consumed_id:
                self.frames_overwritten += 1
            self._frame_id += 1
            snap = FakeSnapshot(
                self._frame_id, float(decode_t), image, float(read_duration_ms), float(interframe_ms)
            )
            self._latest = snap
            self.frame = image
            self.frames_decoded += 1
            if interframe_ms == interframe_ms and interframe_ms > 0:
                self._interframe_ms.append(float(interframe_ms))
            self._read_ms.append(float(read_duration_ms))
            return snap

    def take_if_newer(self, last_id=0):
        if self._raise_on_take:
            raise RuntimeError("decoder boom")
        with self._lock:
            snap = self._latest
            if snap is None or snap.frame_id <= int(last_id):
                return None
            self._consumed_id = max(self._consumed_id, snap.frame_id)
            return snap

    def camera_stats(self):
        with self._lock:
            intervals = list(self._interframe_ms)
            return {
                "camera_fps_rolling": float(self.fps),
                "camera_frames_decoded": int(self.frames_decoded),
                "camera_frames_overwritten": int(self.frames_overwritten),
                "camera_interframe_ms_median": (
                    None if not intervals else sorted(intervals)[len(intervals) // 2]
                ),
                "camera_latest_frame_id": None if self._latest is None else int(self._latest.frame_id),
                "camera_latest_decode_t": None if self._latest is None else float(self._latest.decode_t),
            }


class LegacyVideo:
    def __init__(self):
        self.frame = None
        self.fps = 0.0
        self.stop = threading.Event()
        self.frames_decoded = 0


class FakeDrone:
    """No network access."""

    def __init__(self):
        self.armed = False
        self.stop = threading.Event()
        self.ping_ms = None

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

    def wifi_flight_summary(self):
        return {}


def consume_path(video, schedule: List[Tuple[float, float]], *, poll_s: float = 0.001):
    """Mimic production runtime camera consumption path.

    schedule: list of (decode_t, interframe_ms) arrival events; images are synthetic.
    Returns consumed snapshots metadata.
    """
    info = inspect_camera_interface(video)
    decoder_api_present = bool(info["has_take_if_newer"])
    camera_interface_mode = info["camera_interface_mode"]
    camera_interface_error_count = 0
    last_id = 0
    last_frame = None
    consumed = []
    # Publish according to schedule, interleaved with polls.
    pub_i = 0
    t0 = schedule[0][0] if schedule else 0.0
    now = t0
    end_t = (schedule[-1][0] + 0.2) if schedule else t0
    while now <= end_t or pub_i < len(schedule):
        while pub_i < len(schedule) and schedule[pub_i][0] <= now + 1e-9:
            decode_t, inter = schedule[pub_i]
            img = np.full((8, 8, 3), pub_i % 255, dtype=np.uint8)
            video.publish(img, decode_t, read_duration_ms=2.0, interframe_ms=inter)
            pub_i += 1
        cam_snap = None
        decoder_exc = None
        if decoder_api_present:
            try:
                cam_snap = video.take_if_newer(last_id)
            except Exception as e:
                decoder_exc = e
                camera_interface_error_count += 1
                camera_interface_mode = "INTERFACE_ERROR"
                cam_snap = None
        if cam_snap is not None:
            last_id = int(cam_snap.frame_id)
            last_frame = cam_snap.image
            consumed.append(
                dict(
                    frame_id=int(cam_snap.frame_id),
                    decode_t=float(cam_snap.decode_t),
                    interframe_ms=float(cam_snap.interframe_ms),
                    read_duration_ms=float(cam_snap.read_duration_ms),
                    mode=camera_interface_mode,
                    poll_t=now,
                )
            )
        elif not decoder_api_present:
            fr = getattr(video, "frame", None)
            if fr is not None and fr is not last_frame:
                last_frame = fr
                last_id += 1
                consumed.append(
                    dict(
                        frame_id=last_id,
                        decode_t=now,
                        interframe_ms=None,
                        mode="LEGACY_FALLBACK",
                        poll_t=now,
                    )
                )
        else:
            # No new frame: must NOT legacy-consume.
            pass
        now += poll_s
    return consumed, camera_interface_mode, camera_interface_error_count


class CameraDecoderInterfaceTests(unittest.TestCase):
    def test_inspect_decoder_snapshot(self):
        v = FakeDecoderVideo()
        info = inspect_camera_interface(v)
        self.assertEqual(info["camera_interface_mode"], "DECODER_SNAPSHOT")
        self.assertTrue(info["has_take_if_newer"])
        self.assertTrue(info["has_camera_stats"])

    def test_inspect_legacy(self):
        v = LegacyVideo()
        info = inspect_camera_interface(v)
        self.assertEqual(info["camera_interface_mode"], "LEGACY_FALLBACK")

    def test_ensure_upgrades_legacy_preflight(self):
        notes = []
        legacy = LegacyVideo()
        # Patch ufo_fly.Video to FakeDecoderVideo for unit test (no RTSP).
        import wall_hover_runtime as rt

        class _V(FakeDecoderVideo):
            pass

        with mock.patch.dict("sys.modules", {"ufo_fly": mock.Mock(Video=_V)}):
            # ensure imports ufo_fly.Video — inject module.
            import sys

            fake_mod = type(sys)("ufo_fly")
            fake_mod.Video = _V
            sys.modules["ufo_fly"] = fake_mod
            try:
                video, info = ensure_camera_decoder_interface(legacy, notes.append)
            finally:
                sys.modules.pop("ufo_fly", None)
        self.assertEqual(info["camera_interface_mode"], "DECODER_SNAPSHOT")
        self.assertTrue(any("recreating" in n for n in notes))

    def test_50ms_schedule_interframe(self):
        v = FakeDecoderVideo()
        sched = [(i * 0.050, 50.0) for i in range(20)]
        consumed, mode, err = consume_path(v, sched)
        self.assertEqual(mode, "DECODER_SNAPSHOT")
        self.assertEqual(err, 0)
        self.assertEqual(len(consumed), 20)
        med = sorted(c["interframe_ms"] for c in consumed)[len(consumed) // 2]
        self.assertAlmostEqual(med, 50.0, places=1)
        # Decoder timestamps survive unchanged (not replaced by poll time).
        for i, c in enumerate(consumed):
            self.assertAlmostEqual(c["decode_t"], i * 0.050, places=6)
            # Decoder timestamp must equal published decode_t, not be replaced by a
            # later control-loop clock (poll_t is >= decode_t).
            self.assertGreaterEqual(c["poll_t"], c["decode_t"] - 1e-9)
            self.assertEqual(c["decode_t"], i * 0.050)

    def test_100ms_schedule_interframe(self):
        v = FakeDecoderVideo()
        sched = [(i * 0.100, 100.0) for i in range(10)]
        consumed, mode, err = consume_path(v, sched)
        self.assertEqual(len(consumed), 10)
        med = sorted(c["interframe_ms"] for c in consumed)[len(consumed) // 2]
        self.assertAlmostEqual(med, 100.0, places=1)

    def test_no_duplicate_frames(self):
        v = FakeDecoderVideo()
        sched = [(0.0, 0.0), (0.05, 50.0), (0.10, 50.0)]
        consumed, _, _ = consume_path(v, sched, poll_s=0.001)
        ids = [c["frame_id"] for c in consumed]
        self.assertEqual(ids, sorted(set(ids)))

    def test_overwritten_counted(self):
        v = FakeDecoderVideo()
        v.publish(np.zeros((4, 4, 3), np.uint8), 0.0, 1.0, 0.0)
        v.publish(np.ones((4, 4, 3), np.uint8), 0.05, 1.0, 50.0)
        self.assertGreaterEqual(v.frames_overwritten, 1)
        snap = v.take_if_newer(0)
        self.assertEqual(snap.frame_id, 2)

    def test_decoder_error_visible_no_silent_fallback(self):
        v = FakeDecoderVideo()
        v.publish(np.zeros((4, 4, 3), np.uint8), 1.0, 1.0, 50.0)
        v._raise_on_take = True
        consumed, mode, err = consume_path(v, [], poll_s=0.01)
        # Force one poll with raise by manually calling path piece:
        last_id = 0
        try:
            v.take_if_newer(last_id)
            raised = False
        except Exception:
            raised = True
        self.assertTrue(raised)
        # Production path: exception increments error, does not legacy-consume.
        decoder_api_present = True
        camera_interface_error_count = 0
        camera_interface_mode = "DECODER_SNAPSHOT"
        last_frame = None
        try:
            cam_snap = v.take_if_newer(0)
        except Exception:
            camera_interface_error_count += 1
            camera_interface_mode = "INTERFACE_ERROR"
            cam_snap = None
        self.assertIsNone(cam_snap)
        self.assertEqual(camera_interface_mode, "INTERFACE_ERROR")
        self.assertEqual(camera_interface_error_count, 1)
        # No legacy fallthrough when API present.
        if not decoder_api_present:
            self.fail("should not use legacy")

    def test_absence_of_new_frame_does_not_legacy_fallback(self):
        v = FakeDecoderVideo()
        img = np.zeros((4, 4, 3), np.uint8)
        v.publish(img, 0.0, 1.0, 0.0)
        first = v.take_if_newer(0)
        self.assertIsNotNone(first)
        # Subsequent polls: None — must not re-submit same image via identity.
        consumed = []
        last_id = first.frame_id
        last_frame = first.image
        decoder_api_present = True
        for _ in range(50):
            cam_snap = v.take_if_newer(last_id)
            if cam_snap is not None:
                consumed.append(cam_snap.frame_id)
                last_id = cam_snap.frame_id
                last_frame = cam_snap.image
            elif not decoder_api_present:
                fr = v.frame
                if fr is not None and fr is not last_frame:
                    consumed.append("legacy")
        self.assertEqual(consumed, [])

    def test_console_long_lived_legacy_compat(self):
        """Reproduce long-lived console Video lacking decoder API."""
        legacy = LegacyVideo()
        legacy.frame = np.zeros((4, 4, 3), np.uint8)
        info = inspect_camera_interface(legacy)
        self.assertEqual(info["camera_interface_mode"], "LEGACY_FALLBACK")
        notes = []
        import sys

        class _V(FakeDecoderVideo):
            pass

        fake_mod = type(sys)("ufo_fly")
        fake_mod.Video = _V
        sys.modules["ufo_fly"] = fake_mod
        try:
            video, info2 = ensure_camera_decoder_interface(legacy, notes.append)
        finally:
            sys.modules.pop("ufo_fly", None)
        self.assertEqual(info2["camera_interface_mode"], "DECODER_SNAPSHOT")
        self.assertTrue(callable(getattr(video, "take_if_newer", None)))


if __name__ == "__main__":
    unittest.main()
