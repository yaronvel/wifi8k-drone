"""Abort LAND decisions cut the motors at once; planned lands keep the soft land sequence."""
from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from decisions import omit_until_flight_thr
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


class TestDecisionsArmingPrefix(unittest.TestCase):
    def test_drops_rows_until_thr_leaves_arming_values(self):
        rows = [
            {"thr": "-128", "t": "0.1"},
            {"thr": "127", "t": "1.1"},
            {"thr": "0", "t": "1.5"},
            {"thr": "112", "t": "2.5"},
            {"thr": "0", "t": "4.0"},
        ]
        kept = omit_until_flight_thr(rows)
        self.assertEqual([r["t"] for r in kept], ["2.5", "4.0"])

    def test_keeps_log_when_thr_never_leaves_arming(self):
        rows = [{"thr": "0"}, {"thr": "-128"}]
        self.assertEqual(omit_until_flight_thr(rows), rows)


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
            reason, out_dir, _, safety, _ = run_flight(video, drone, secs=2.0, fly=True)
        stop.set()
        self.assertEqual(reason, ABORT)
        self.assertEqual(drone.emergencies, 0)
        self.assertGreaterEqual(getattr(drone, "land_holds", 0), 1)
        self.assertEqual(drone.sticks["thr"], 128)
        self.assertTrue(drone.land_hold)
        self.assertEqual([k for _, k in safety], ["land_hold"])
        import csv
        import os

        with open(os.path.join(out_dir, "log.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        land_rows = [r for r in rows if r.get("phase") == "land"]
        self.assertGreaterEqual(len(land_rows), 1)
        self.assertEqual(land_rows[-1].get("landing_trigger_reason"), ABORT)
        self.assertEqual(land_rows[-1].get("thr"), "0")

    def test_land_hold_space_cuts_motors_and_exits(self):
        drone, video, keys, stop = MockDrone(), MockVideo(), MockKeys(), threading.Event()
        _feed(video, stop)
        real_tick = FlightCore.tick
        ticks = {"n": 0}

        def tick(self, now, ev):
            ticks["n"] += 1
            if ticks["n"] == 8:
                self._terminate(self.state, now, ABORT, SafetyAction.LAND)
                return self._decision(self.state, now)
            return real_tick(self, now, ev)

        def stopper():
            time.sleep(0.15)
            keys.push(b" ")

        threading.Thread(target=stopper, daemon=True).start()
        with mock.patch.object(FlightCore, "tick", tick):
            reason, _, _, safety, _ = run_flight(video, drone, secs=5.0, fly=True, msvcrt=keys)
        stop.set()
        self.assertEqual(reason, "stop")
        self.assertGreaterEqual(drone.land_holds, 1)
        self.assertGreaterEqual(drone.emergencies, 1)
        self.assertEqual(drone.sticks.get("thr"), 0)
        self.assertFalse(drone.land_hold)
        kinds = [k for _, k in safety]
        self.assertIn("land_hold", kinds)
        self.assertIn("emergency", kinds)

    def test_land_hold_ignores_non_space_keys(self):
        drone, video, keys, stop = MockDrone(), MockVideo(), MockKeys(), threading.Event()
        _feed(video, stop)
        real_tick = FlightCore.tick
        ticks = {"n": 0}

        def tick(self, now, ev):
            ticks["n"] += 1
            if ticks["n"] == 8:
                self._terminate(self.state, now, ABORT, SafetyAction.LAND)
                return self._decision(self.state, now)
            return real_tick(self, now, ev)

        def presser():
            time.sleep(0.15)
            keys.push(b"l")

        threading.Thread(target=presser, daemon=True).start()
        with mock.patch.object(FlightCore, "tick", tick):
            reason, _, _, safety, _ = run_flight(video, drone, secs=5.0, fly=True, msvcrt=keys)
        stop.set()
        self.assertEqual(reason, ABORT)
        self.assertGreaterEqual(drone.land_holds, 2)
        self.assertEqual(drone.emergencies, 0)
        self.assertEqual([k for _, k in safety], ["land_hold"])
        self.assertTrue(drone.land_hold)

    def test_key_land_holds_land_in_the_loop(self):
        drone, video, keys, stop = MockDrone(), MockVideo(), MockKeys(), threading.Event()
        _feed(video, stop, keys, key_at=5)
        reason, _, _, safety, _ = run_flight(video, drone, secs=2.0, fly=True, msvcrt=keys)
        stop.set()
        self.assertEqual(reason, "key: land")
        self.assertEqual(drone.emergencies, 0)
        self.assertGreaterEqual(getattr(drone, "land_holds", 0), 1)
        self.assertTrue(drone.land_hold)
        self.assertEqual([k for _, k in safety], ["land_hold"])


if __name__ == "__main__":
    unittest.main()
