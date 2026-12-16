"""Abort LAND decisions cut the motors at once; planned lands keep the soft land sequence."""
from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from wall_hover_core import FlightCore, SafetyAction, is_abort_reason
from test_wall_hover_safety import MockDrone, MockKeys, MockVideo, run_flight, textured

ABORT = "unconfirmed takeoff abort after 0.35s unreliable vision"


def _feed(video, stop, keys=None, key_at=None):
    base = textured(4)

    def run():
        n = 0
        while not stop.is_set():
            video.set_frame(base)
            n += 1
            if keys is not None and n == key_at:
                keys.push(b"l")
            time.sleep(0.05)

    threading.Thread(target=run, daemon=True).start()


class TestAbortReasons(unittest.TestCase):
    def test_planned_lands_are_not_aborts(self):
        self.assertFalse(is_abort_reason("key: land"))
        self.assertFalse(is_abort_reason("time is up"))

    def test_failures_are_aborts(self):
        for r in (ABORT, "camera freeze after arming", "no y-change liftoff in 8s", "vision worker failed"):
            self.assertTrue(is_abort_reason(r), r)


class TestAbortCutsMotors(unittest.TestCase):
    def test_abort_land_decision_cuts_motors_and_skips_soft_land(self):
        drone, video, stop = MockDrone(), MockVideo(), threading.Event()
        _feed(video, stop)
        real_tick = FlightCore.tick
        ticks = {"n": 0}

        def tick(self, now, ev):
            ticks["n"] += 1
            if ticks["n"] == 10:
                self._terminate(self.state, now, ABORT, SafetyAction.LAND)
                return self._decision(self.state, now)
            return real_tick(self, now, ev)

        with mock.patch.object(FlightCore, "tick", tick):
            reason, _, _, safety, _ = run_flight(video, drone, secs=2.0, fly=True)
        stop.set()
        self.assertEqual(reason, ABORT)
        self.assertEqual(drone.emergencies, 1)
        self.assertEqual(drone.sticks["thr"], 0)
        self.assertEqual([k for _, k in safety], ["emergency"])

    def test_key_land_keeps_soft_land(self):
        drone, video, keys, stop = MockDrone(), MockVideo(), MockKeys(), threading.Event()
        _feed(video, stop, keys, key_at=5)
        reason, _, _, safety, _ = run_flight(video, drone, secs=2.0, fly=True, msvcrt=keys)
        stop.set()
        self.assertEqual(reason, "key: land")
        self.assertEqual(drone.emergencies, 0)
        self.assertEqual([k for _, k in safety], ["land"])


if __name__ == "__main__":
    unittest.main()
