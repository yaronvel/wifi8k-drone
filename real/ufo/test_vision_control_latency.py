"""Latency path: submit on decode, latest-only queue, consume measurements promptly."""
from __future__ import annotations

import csv
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MATCHER = os.path.join(HERE, "wall_flow_v3.py")

from wall_hover_runtime import run_control_loop
from wall_hover_vision import LatestFrameQueue, VisionWorker
import wall_hover
from test_log_row_camera_fix import FakeDecoderVideo, MockDrone, MockKeys, _textured


def _run_loop(video, drone, secs=1.0):
    out = tempfile.mkdtemp(prefix="wh_lat_")
    notes = []
    box = {}

    def _runner():
        box["ret"] = run_control_loop(
            drone=drone,
            video=video,
            secs=secs,
            ctrl=wall_hover.WallHoverControl(pitch_bias=0, trim=(0.0, 0.0, 0.0)),
            matcher_path=MATCHER,
            msvcrt=MockKeys(),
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

    th = threading.Thread(target=_runner, daemon=True)
    th.start()
    return th, box, out, notes


class LatestFrameQueueTests(unittest.TestCase):
    def test_latest_only_and_wake(self):
        q = LatestFrameQueue()
        got = []

        def waiter():
            got.append(q.take(timeout=0.5))

        th = threading.Thread(target=waiter)
        th.start()
        time.sleep(0.02)
        img = np.zeros((4, 4, 3), np.uint8)
        t0 = time.monotonic()
        q.push(img, 1.0, camera_frame_id=1)
        th.join(timeout=1.0)
        self.assertFalse(th.is_alive())
        self.assertIsNotNone(got[0])
        self.assertEqual(got[0][3], 1)
        self.assertLess(time.monotonic() - t0, 0.1)

        q.push(img, 2.0, camera_frame_id=2)
        q.push(img + 1, 3.0, camera_frame_id=3)
        item = q.take()
        self.assertEqual(item[3], 3)
        self.assertEqual(q.dropped, 1)


class RuntimeLatencyTests(unittest.TestCase):
    def test_submit_does_not_wait_for_control_period(self):
        video = FakeDecoderVideo()
        drone = MockDrone()
        stop = threading.Event()
        submit_ages = []
        orig = VisionWorker.submit

        def wrapped(self, frame, capture_t=None, camera_frame_id=None):
            if capture_t is not None:
                submit_ages.append(1000.0 * max(0.0, time.monotonic() - float(capture_t)))
            return orig(self, frame, capture_t, camera_frame_id=camera_frame_id)

        def feeder():
            i = 0
            while not stop.is_set():
                video.publish(_textured(i), time.monotonic(), interframe_ms=30.0)
                i += 1
                time.sleep(0.03)

        feed = threading.Thread(target=feeder, daemon=True)
        with mock.patch.object(VisionWorker, "submit", wrapped):
            feed.start()
            th, box, out, notes = _run_loop(video, drone, secs=1.0)
            # LAND holds the loop open; stop like the other runtime tests.
            deadline = time.monotonic() + 8.0
            while th.is_alive() and time.monotonic() < deadline:
                if len(submit_ages) >= 8:
                    time.sleep(0.05)
                    stop_evt = getattr(drone, "stop", None)
                    if stop_evt is not None:
                        stop_evt.set()
                    break
                time.sleep(0.02)
            stop_evt = getattr(drone, "stop", None)
            if th.is_alive() and stop_evt is not None:
                stop_evt.set()
            th.join(timeout=5.0)
            stop.set()
            feed.join(timeout=1.0)
        self.assertFalse(th.is_alive(), notes[-8:])
        self.assertGreaterEqual(len(submit_ages), 5, submit_ages)
        # Immediate ingest should keep submit age well below one 20 ms control period.
        med = sorted(submit_ages)[len(submit_ages) // 2]
        self.assertLess(med, 12.0, submit_ages)

    def test_finished_measurement_logged_without_waiting_full_period(self):
        video = FakeDecoderVideo()
        drone = MockDrone()
        stop = threading.Event()

        def feeder():
            i = 0
            while not stop.is_set():
                video.publish(_textured(i), time.monotonic(), interframe_ms=40.0)
                i += 1
                time.sleep(0.04)

        feed = threading.Thread(target=feeder, daemon=True)
        feed.start()
        th, box, out, notes = _run_loop(video, drone, secs=1.2)
        deadline = time.monotonic() + 8.0
        log_path = os.path.join(out, "log.csv")
        t_ready = None
        while th.is_alive() and time.monotonic() < deadline:
            if os.path.isfile(log_path) and os.path.getsize(log_path) > 2000:
                if t_ready is None:
                    t_ready = time.monotonic()
                elif time.monotonic() - t_ready >= 0.8:
                    stop_evt = getattr(drone, "stop", None)
                    if stop_evt is not None:
                        stop_evt.set()
                    break
            time.sleep(0.02)
        stop_evt = getattr(drone, "stop", None)
        if th.is_alive() and stop_evt is not None:
            stop_evt.set()
        th.join(timeout=5.0)
        stop.set()
        feed.join(timeout=1.0)
        self.assertFalse(th.is_alive(), notes[-8:])
        log_path = os.path.join(out, "log.csv")
        with open(log_path, newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 8)
        extras = []
        prev_mid = None
        for r in rows:
            mid = r.get("measurement_id")
            age = r.get("measurement_age_ms")
            proc = r.get("processing_duration_ms")
            if not mid or not age or not proc:
                continue
            if mid != prev_mid:
                extras.append(float(age) - float(proc))
                prev_mid = mid
        self.assertGreaterEqual(len(extras), 4, extras)
        med = sorted(extras)[len(extras) // 2]
        # Decode→submit + queue + consume should no longer add a full extra period
        # on top of process time. Keep a generous bound for CI jitter.
        self.assertLess(med, 45.0, extras)


if __name__ == "__main__":
    unittest.main()
