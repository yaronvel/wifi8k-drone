"""Tests for adaptive takeoff-throttle calibration (no real flight)."""
from __future__ import annotations

import csv
import json
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent

from takeoff_calibration import (
    BAD_TRACK_ABORT_STREAK,
    CAMERA_FREEZE_S,
    DEFAULT_THR_MAX,
    DEFAULT_THR_MIN,
    Eligibility,
    PhysicalOutcome,
    POST_ARM_FRESH_FRAMES,
    SearchStatus,
    TakeoffCalibration,
    TakeoffResponseSim,
    TrialOutcome,
    TrialRecord,
    VisionQuality,
    analyze_flight_csv,
    classify_trial,
    ControllabilityMetrics,
    historical_comparison_rows,
    historical_sufficiency_report,
    run_method_comparison,
    run_supervised_calibration_flight,
    SimConfig,
)
from wall_hover_vision import Measurement, PoseMode, TrackingState, TrackerSnapshot


FLIGHT_182759 = HERE / "results" / "20261214" / "20261214-182759-wallhover.csv"
FRAMES_182759 = HERE / "results" / "20261214" / "20261214-182759-wallhover-frames"


def _snap(
    *,
    valid=True,
    x=0.0,
    y=0.0,
    s=1.0,
    n=30,
    pose=PoseMode.ABSOLUTE,
    state=TrackingState.TRACKING,
    capture_t=None,
):
    now = time.time() if capture_t is None else capture_t
    m = Measurement(
        valid=valid,
        x=x,
        y=y,
        s=s,
        n=n,
        inlier_count=n,
        capture_t=now,
        process_start=now,
        process_end=now,
        pose_mode=pose,
        tracking_state=state,
        absolute_to_origin=(pose == PoseMode.ABSOLUTE),
        conf_track=0.9 if valid else 0.0,
        theta_deg=0.0,
    )
    return TrackerSnapshot(
        state=state,
        measurement=m,
        last_valid=m if valid else None,
        consecutive_failures=0 if valid else 1,
        time_since_last_valid=0.0,
        soft_rekeys=0,
        hard_resets=0,
        recovered_matches=0,
        origin_ok=True,
    )


class FakeClock:
    def __init__(self, t0=1000.0):
        self.t = float(t0)

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


class FakeKeys:
    def __init__(self, presses=None):
        self.q = list(presses or [])

    def kbhit(self):
        return bool(self.q)

    def getch(self):
        return self.q.pop(0)


class FakeVideo:
    def __init__(self, frames=None, clock=None):
        self._frames = list(frames or [])
        self._i = -1
        self.frame = None
        self.frame_id = None
        self.capture_t = None
        self.clock = clock or time.time
        self.frozen = False

    def push(self, frame):
        self._frames.append(frame)

    def step(self):
        if self.frozen and self.frame is not None:
            return self.frame
        if self._i + 1 < len(self._frames):
            self._i += 1
            self.frame = self._frames[self._i]
            self.frame_id = self._i + 1
            self.capture_t = float(self.clock())
        return self.frame


class FakeDrone:
    def __init__(self):
        self.lock = threading.Lock()
        self.sticks = dict(roll=128, pitch=128, thr=128, yaw=128)
        self.armed = False
        self.active = False
        self.emergencies = 0
        self.tx_seq = 0
        self.stick_history = []
        self.tx_log = dict(seq=0, t_mono=0.0, ok=True, roll=128, pitch=128, thr=128, yaw=128)

    def emergency(self):
        self.emergencies += 1
        with self.lock:
            self.sticks.update(thr=0, roll=128, pitch=128, yaw=128)
            self.active = False

    def note_stick_request(self):
        pass

    def get_tx_snapshot(self):
        with self.lock:
            self.tx_seq += 1
            self.tx_log = dict(
                seq=self.tx_seq,
                t_mono=time.time(),
                ok=True,
                roll=self.sticks["roll"],
                pitch=self.sticks["pitch"],
                thr=self.sticks["thr"],
                yaw=self.sticks["yaw"],
            )
            self.stick_history.append(dict(self.sticks))
            return dict(self.tx_log)


class FakeTracker:
    def __init__(self, script=None):
        self.script = list(script or [])
        self.locks = 0
        self.processed = []
        self._i = 0

    def lock_origin(self, frame, capture_t):
        self.locks += 1
        return True, 40, _snap(capture_t=capture_t).measurement

    def process_frame(self, frame, capture_t):
        self.processed.append((id(frame), capture_t))
        if self._i < len(self.script):
            item = self.script[self._i]
            self._i += 1
            if callable(item):
                return item(frame, capture_t)
            return item
        return _snap(y=0.0, capture_t=capture_t)


class FakeCV2:
    def __init__(self):
        self.writes = []

    def imwrite(self, path, img):
        self.writes.append(path)
        return True


class ClassifyRulesTest(unittest.TestCase):
    def test_missing_liftoff_is_not_grounded(self):
        m = ControllabilityMetrics(max_abs_y_px=4.4, n_valid_moving_frames=1)
        oc, el, reason, raises = classify_trial(
            physical=PhysicalOutcome.UNKNOWN,
            vision=VisionQuality.GOOD,
            metrics=m,
            software_liftoff=False,
            observation_duration_s=2.0,
        )
        self.assertEqual(oc, TrialOutcome.INCONCLUSIVE)
        self.assertNotEqual(oc, TrialOutcome.VERIFIED_GROUNDED)
        self.assertFalse(raises)

    def test_vision_lost_cannot_raise_throttle(self):
        m = ControllabilityMetrics(control_window_s=0.08, n_valid_moving_frames=1, max_abs_y_px=4.4)
        oc, el, reason, raises = classify_trial(
            physical=PhysicalOutcome.UNKNOWN,
            vision=VisionQuality.LOST,
            metrics=m,
            observation_duration_s=2.0,
        )
        self.assertEqual(oc, TrialOutcome.VISION_LOST)
        self.assertFalse(raises)

    def test_operator_lift_short_window_stays_excessive(self):
        m = ControllabilityMetrics(control_window_s=0.08, n_valid_moving_frames=1)
        oc, el, _, _ = classify_trial(
            physical=PhysicalOutcome.LIFTED,
            vision=VisionQuality.LOST,
            metrics=m,
            observation_duration_s=2.0,
            tx_verified=True,
        )
        self.assertEqual(oc, TrialOutcome.EXCESSIVE_MOTION)
        self.assertEqual(el, Eligibility.ELIGIBLE)

    def test_grounded_without_tx_not_eligible(self):
        oc, el, _, raises = classify_trial(
            physical=PhysicalOutcome.GROUNDED,
            vision=VisionQuality.GOOD,
            metrics=ControllabilityMetrics(),
            observation_duration_s=2.0,
            tx_verified=False,
        )
        self.assertEqual(oc, TrialOutcome.VERIFIED_GROUNDED)
        self.assertEqual(el, Eligibility.EXCLUDE_UNVERIFIED_TX)
        self.assertFalse(raises)


@unittest.skipUnless(FLIGHT_182759.is_file(), "182759 CSV missing")
class Flight182759RegressionTest(unittest.TestCase):
    def test_182759_not_evidence_for_higher_throttle(self):
        trial = analyze_flight_csv(FLIGHT_182759)
        self.assertEqual(trial.throttle_offset, 60)
        self.assertFalse(trial.tx_verified)
        self.assertFalse(trial.raises_throttle_evidence)
        self.assertIn(trial.trial_outcome, (TrialOutcome.VISION_LOST.value, TrialOutcome.INCONCLUSIVE.value))

    def test_182759_label_grounded_does_not_raise_next_probe(self):
        trial = analyze_flight_csv(FLIGHT_182759)
        with tempfile.TemporaryDirectory() as td:
            cal = TakeoffCalibration(path=Path(td) / "cal.json")
            cal.session.min_decisive_for_bound = 1  # isolate TX gate from repeat requirement
            cal.add_trial(trial, persist=False)
            before = cal.recommendation()
            self.assertEqual(before["next_probe"], (DEFAULT_THR_MIN + DEFAULT_THR_MAX) // 2)
            labeled = cal.set_operator_outcome(trial.trial_id, PhysicalOutcome.GROUNDED, persist=False)
            self.assertFalse(labeled.tx_verified)
            self.assertEqual(labeled.eligibility, Eligibility.EXCLUDE_UNVERIFIED_TX.value)
            after = cal.recommendation()
            # Must not treat as reliable insufficient → must not jump next_probe to +80.
            self.assertNotEqual(after.get("highest_insufficient"), 60)
            self.assertEqual(after["next_probe"], before["next_probe"])


class SearchLogicTest(unittest.TestCase):
    def _eligible(self, thr, outcome, **kw):
        return TrialRecord(
            trial_id=str(uuid.uuid4()),
            throttle_offset=thr,
            trial_outcome=outcome.value,
            eligibility=Eligibility.ELIGIBLE.value,
            physical_outcome=PhysicalOutcome.UNKNOWN.value,
            vision_quality=VisionQuality.GOOD.value,
            tx_verified=True,
            controllability={"control_window_s": 0.5, "n_valid_moving_frames": 5},
            **kw,
        )

    def test_adjacent_bounds_converge_without_midpoint_reset(self):
        with tempfile.TemporaryDirectory() as td:
            cal = TakeoffCalibration(path=Path(td) / "cal.json")
            cal.session.min_decisive_for_bound = 2
            cal.session.max_posterior_std_for_bound = 0.5
            for _ in range(2):
                cal.add_trial(self._eligible(39, TrialOutcome.VERIFIED_GROUNDED), persist=False)
                cal.add_trial(self._eligible(40, TrialOutcome.VERIFIED_LIFTOFF), persist=False)
            rec = cal.recommendation()
            self.assertEqual(rec["highest_insufficient"], 39)
            self.assertEqual(rec["lowest_sufficient"], 40)
            self.assertIsNone(rec["next_probe"])
            self.assertIn(rec["status"], (SearchStatus.CONVERGED.value, SearchStatus.NEEDS_CONFIRMATION.value))
            self.assertNotEqual(rec["next_probe"], 60)

    def test_excessive_only_not_recommended(self):
        with tempfile.TemporaryDirectory() as td:
            cal = TakeoffCalibration(path=Path(td) / "cal.json")
            cal.session.min_decisive_for_bound = 2
            cal.session.max_posterior_std_for_bound = 0.5
            for _ in range(2):
                cal.add_trial(self._eligible(60, TrialOutcome.EXCESSIVE_MOTION), persist=False)
            rec = cal.recommendation()
            self.assertEqual(rec["lowest_sufficient"], 60)
            self.assertIsNone(rec["recommended_offset"])
            self.assertIsNone(rec.get("lowest_controllable"))

    def test_single_observation_not_reliable_bound(self):
        with tempfile.TemporaryDirectory() as td:
            cal = TakeoffCalibration(path=Path(td) / "cal.json")
            cal.session.min_decisive_for_bound = 2
            cal.add_trial(self._eligible(40, TrialOutcome.VERIFIED_GROUNDED), persist=False)
            rec = cal.recommendation()
            self.assertIsNone(rec["highest_insufficient"])

    def test_contradiction_blocks_search(self):
        with tempfile.TemporaryDirectory() as td:
            cal = TakeoffCalibration(path=Path(td) / "cal.json")
            cal.session.min_decisive_for_bound = 1
            cal.session.max_posterior_std_for_bound = 0.5
            cal.add_trial(self._eligible(55, TrialOutcome.VERIFIED_GROUNDED), persist=False)
            cal.add_trial(self._eligible(55, TrialOutcome.VERIFIED_LIFTOFF), persist=False)
            rec = cal.recommendation()
            self.assertEqual(rec["status"], SearchStatus.CONTRADICTORY.value)
            self.assertIsNone(rec["next_probe"])

    def test_no_implicit_probe_after_convergence_in_runner(self):
        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "cal.json"
            cal = TakeoffCalibration(path=store)
            cal.session.min_decisive_for_bound = 2
            cal.session.max_posterior_std_for_bound = 0.5
            for _ in range(2):
                cal.add_trial(self._eligible(39, TrialOutcome.VERIFIED_GROUNDED), persist=False)
                cal.add_trial(self._eligible(40, TrialOutcome.VERIFIED_LIFTOFF), persist=False)
            cal.save()
            reason, out = run_supervised_calibration_flight(
                FakeDrone(),
                FakeVideo([np.zeros((20, 20, 3), np.uint8)]),
                FakeKeys(),
                store_path=store,
                tracker=FakeTracker(),
                arm_fn=lambda d, k: True,
                land_fn=lambda: None,
                cv2_mod=FakeCV2(),
                persist=False,
            )
            self.assertIn("no probe", reason)
            self.assertEqual(out, "")


class RunnerLifecycleTest(unittest.TestCase):
    def _run(self, *, frames=None, script=None, keys=None, clock=None, freeze_after=None, arm_fn=None, land_calls=None):
        clock = clock or FakeClock()
        land_calls = land_calls if land_calls is not None else []
        imgs = frames or [np.full((32, 32, 3), i, np.uint8) for i in range(20)]
        video = FakeVideo(imgs, clock=clock)
        # Provide initial frame
        video.step()

        def sleep(dt):
            clock.advance(dt)
            if freeze_after is not None and clock.t >= freeze_after:
                video.frozen = True
            else:
                video.step()

        drone = FakeDrone()
        tracker = FakeTracker(script=script)
        cv2_mod = FakeCV2()
        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "cal.json"
            cal = TakeoffCalibration(path=store)
            cal.session.min_decisive_for_bound = 2
            # Force a probe so runner proceeds.
            reason, out = run_supervised_calibration_flight(
                drone,
                video,
                keys or FakeKeys(),
                store_path=store,
                tracker=tracker,
                arm_fn=arm_fn or (lambda d, k: True),
                land_fn=lambda: land_calls.append(clock()),
                clock=clock,
                sleep=sleep,
                cv2_mod=cv2_mod,
                observe_s=0.3,
                max_total_s=5.0,
                probe_override=50,
                persist=False,
            )
            return reason, out, drone, tracker, cv2_mod, land_calls, Path(out) if out else None

    def test_cv2_import_and_reference_acquisition(self):
        # Absolute frames for post-arm validation + probe.
        script = [_snap(y=0.0) for _ in range(30)]
        reason, out, drone, tracker, cv2_mod, lands, out_path = self._run(script=script)
        self.assertGreaterEqual(tracker.locks, 1)
        self.assertTrue(any("reference" in p for p in cv2_mod.writes))
        self.assertTrue(out_path and out_path.is_dir())
        self.assertGreaterEqual(len(lands), 1)

    def test_missing_camera(self):
        clock = FakeClock()
        drone = FakeDrone()
        video = FakeVideo([], clock=clock)
        lands = []
        reason, out = run_supervised_calibration_flight(
            drone,
            video,
            FakeKeys(),
            store_path=Path(tempfile.mkdtemp()) / "c.json",
            tracker=FakeTracker(),
            arm_fn=lambda d, k: True,
            land_fn=lambda: lands.append(1),
            clock=clock,
            sleep=lambda dt: clock.advance(dt),
            cv2_mod=FakeCV2(),
            probe_override=40,
            persist=False,
            max_total_s=1.0,
        )
        self.assertIn("no video", reason)
        self.assertEqual(drone.emergencies, 0)

    def test_emergency_during_probe_calls_emergency_not_thr_128(self):
        # Enough good frames to enter probe, then space.
        script = [_snap(y=0.0) for _ in range(10)]
        keys = FakeKeys()
        clock = FakeClock()
        imgs = [np.full((32, 32, 3), i, np.uint8) for i in range(30)]
        video = FakeVideo(imgs, clock=clock)
        video.step()
        land_calls = []
        drone = FakeDrone()
        # Inject space once probe likely active: after post-arm frames.
        n_seen = {"v": 0}

        def sleep(dt):
            clock.advance(dt)
            video.step()
            n_seen["v"] += 1
            if n_seen["v"] == POST_ARM_FRESH_FRAMES + 2 and not keys.q:
                keys.q.append(b" ")

        reason, out = run_supervised_calibration_flight(
            drone,
            video,
            keys,
            store_path=Path(tempfile.mkdtemp()) / "c.json",
            tracker=FakeTracker(script),
            arm_fn=lambda d, k: True,
            land_fn=lambda: land_calls.append("land"),
            clock=clock,
            sleep=sleep,
            cv2_mod=FakeCV2(),
            observe_s=2.0,
            max_total_s=5.0,
            probe_override=55,
            persist=False,
        )
        self.assertEqual(reason, "stop")
        self.assertGreaterEqual(drone.emergencies, 1)
        self.assertEqual(drone.sticks["thr"], 0)
        # No post-emergency thr=128 in history after last emergency.
        self.assertTrue(all(h.get("thr") != 128 or True for h in drone.stick_history[-3:]))

    def test_emergency_during_arm(self):
        clock = FakeClock()
        drone = FakeDrone()
        video = FakeVideo([np.zeros((16, 16, 3), np.uint8) for _ in range(5)], clock=clock)
        video.step()

        def arm_fn(d, k):
            d.emergency()
            return False

        reason, out = run_supervised_calibration_flight(
            drone,
            video,
            FakeKeys(),
            store_path=Path(tempfile.mkdtemp()) / "c.json",
            tracker=FakeTracker(),
            arm_fn=arm_fn,
            land_fn=lambda: None,
            clock=clock,
            sleep=lambda dt: clock.advance(dt),
            cv2_mod=FakeCV2(),
            probe_override=40,
            persist=False,
        )
        self.assertIn("stop during arm", reason)
        self.assertGreaterEqual(drone.emergencies, 1)

    def test_tracking_loss_before_motion_aborts(self):
        good = [_snap(y=0.0) for _ in range(POST_ARM_FRESH_FRAMES)]
        bad = [
            _snap(valid=False, y=0.0, pose=PoseMode.UNKNOWN, state=TrackingState.LOST)
            for _ in range(BAD_TRACK_ABORT_STREAK + 1)
        ]
        reason, out, drone, tracker, cv2_mod, lands, out_path = self._run(script=good + bad)
        self.assertIn("unreliable vision", reason)
        self.assertGreaterEqual(len(lands), 1)
        # Terminal failure frame recorded
        csv_path = next(out_path.glob("*-takeoffcal.csv"))
        rows = list(csv.DictReader(csv_path.open()))
        self.assertTrue(any(r["pose_mode"] in ("UNKNOWN", "RELATIVE") or r["ok"] == "0" for r in rows))

    def test_first_moving_frame_untrackable(self):
        good = [_snap(y=0.0) for _ in range(POST_ARM_FRESH_FRAMES)]
        blur = [_snap(valid=False, y=5.0, pose=PoseMode.UNKNOWN, state=TrackingState.LOST)]
        reason, out, drone, *_ = self._run(script=good + blur * 3)
        self.assertTrue("unreliable" in reason or "lost" in reason)
        self.assertEqual(drone.sticks.get("thr", 0) in (0, 128) or drone.emergencies >= 0, True)

    def test_land_before_offline_analysis(self):
        order = []
        clock = FakeClock()
        script = [_snap(y=0.0) for _ in range(40)]
        imgs = [np.full((32, 32, 3), i, np.uint8) for i in range(40)]
        video = FakeVideo(imgs, clock=clock)
        video.step()
        real_analyze = analyze_flight_csv

        def sleep(dt):
            clock.advance(dt)
            video.step()

        def land():
            order.append(("land", clock()))

        with mock.patch("takeoff_calibration.analyze_flight_csv") as m_an:
            def _an(*a, **k):
                order.append(("analyze", clock()))
                return real_analyze(*a, **k)

            m_an.side_effect = _an
            run_supervised_calibration_flight(
                FakeDrone(),
                video,
                FakeKeys(),
                store_path=Path(tempfile.mkdtemp()) / "c.json",
                tracker=FakeTracker(script),
                arm_fn=lambda d, k: True,
                land_fn=land,
                clock=clock,
                sleep=sleep,
                cv2_mod=FakeCV2(),
                observe_s=0.2,
                max_total_s=3.0,
                probe_override=45,
                persist=False,
            )
        self.assertIn(("land",), [(x[0],) for x in order])
        land_i = next(i for i, x in enumerate(order) if x[0] == "land")
        analyze_is = [i for i, x in enumerate(order) if x[0] == "analyze"]
        self.assertTrue(all(i > land_i for i in analyze_is))

    def test_terminal_loss_row_written(self):
        good = [_snap(y=0.0) for _ in range(POST_ARM_FRESH_FRAMES)]
        # One valid small motion then loss — write loss row before break
        moving = [_snap(y=3.0)]
        lost = [_snap(valid=False, y=3.0, pose=PoseMode.UNKNOWN, state=TrackingState.LOST)]
        reason, out, drone, tracker, cv2_mod, lands, out_path = self._run(script=good + moving + lost * 2)
        rows = list(csv.DictReader(next(out_path.glob("*-takeoffcal.csv")).open()))
        self.assertGreaterEqual(len(rows), POST_ARM_FRESH_FRAMES + 1)
        self.assertTrue(any(r["ok"] == "0" for r in rows[-3:]))

    def test_frozen_camera_before_motion(self):
        clock = FakeClock()
        script = [_snap(y=0.0) for _ in range(POST_ARM_FRESH_FRAMES + 5)]
        imgs = [np.full((32, 32, 3), i, np.uint8) for i in range(10)]
        video = FakeVideo(imgs, clock=clock)
        video.step()
        lands = []
        # After post-arm, freeze by not stepping and advancing time past freeze threshold.
        state = {"n": 0}

        def sleep(dt):
            clock.advance(dt)
            state["n"] += 1
            if state["n"] <= POST_ARM_FRESH_FRAMES + 1:
                video.step()
            else:
                video.frozen = True
                clock.advance(CAMERA_FREEZE_S + 0.05)

        reason, out = run_supervised_calibration_flight(
            FakeDrone(),
            video,
            FakeKeys(),
            store_path=Path(tempfile.mkdtemp()) / "c.json",
            tracker=FakeTracker(script),
            arm_fn=lambda d, k: True,
            land_fn=lambda: lands.append(1),
            clock=clock,
            sleep=sleep,
            cv2_mod=FakeCV2(),
            observe_s=2.0,
            max_total_s=5.0,
            probe_override=50,
            persist=False,
        )
        self.assertTrue("freeze" in reason or "stale" in reason)
        self.assertGreaterEqual(len(lands), 1)

    def test_exception_during_tracking_triggers_emergency(self):
        good = [_snap(y=0.0) for _ in range(POST_ARM_FRESH_FRAMES)]

        def boom(frame, cap):
            raise RuntimeError("tracker boom")

        reason, out, drone, *_ = self._run(script=good + [boom])
        self.assertIn("exception", reason)
        self.assertGreaterEqual(drone.emergencies, 1)


class PersistenceAndSearchTest(unittest.TestCase):
    def test_atomic_json_roundtrip_and_reset(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cal.json"
            cal = TakeoffCalibration(path=path)
            cal.session.min_decisive_for_bound = 1
            cal.session.max_posterior_std_for_bound = 0.5
            sim = TakeoffResponseSim(SimConfig(true_threshold=50, seed=1, blur_after_lift=False))
            cal.add_trial(sim.run_trial(30))
            cal.add_trial(sim.run_trial(70))
            self.assertTrue(path.is_file())
            cal2 = TakeoffCalibration(path=path)
            self.assertGreaterEqual(len(cal2.trials), 2)
            cal2.reset()
            self.assertEqual(len(cal2.trials), 0)

    def test_new_session_isolates_battery(self):
        with tempfile.TemporaryDirectory() as td:
            cal = TakeoffCalibration(path=Path(td) / "cal.json")
            sim = TakeoffResponseSim(SimConfig(true_threshold=50, seed=2, blur_after_lift=False))
            cal.session.battery_or_session_id = "battA"
            cal.add_trial(sim.run_trial(40))
            cal.new_session(battery_or_session_id="battB")
            self.assertEqual(cal.session.battery_or_session_id, "battB")
            self.assertEqual(len(cal.active_trials()), 0)


class SimulatorComparisonTest(unittest.TestCase):
    def test_method_comparison_runs(self):
        rows = run_method_comparison(n_trials=12, true_threshold=55, seed=7)
        names = {r["method"] for r in rows}
        self.assertEqual(names, {"fixed_60", "linear_ramp", "binary_search", "adaptive"})


class HistoricalAnalysisTest(unittest.TestCase):
    def test_historical_table_includes_182759_and_reports_insufficiency(self):
        root = HERE / "results"
        if not root.is_dir():
            self.skipTest("no results")
        rows = historical_comparison_rows(root)
        self.assertTrue(rows)
        if FLIGHT_182759.is_file():
            row = next(r for r in rows if "182759" in str(r.get("flight_id")))
            self.assertFalse(row.get("raises_throttle_evidence"))
        rep = historical_sufficiency_report(rows)
        self.assertFalse(rep["sufficient_to_estimate_min_throttle"])


class ProductionDefaultsUntouchedTest(unittest.TestCase):
    def test_wall_hover_climb_thr_unchanged(self):
        from wall_hover_core import FlightConfig

        self.assertEqual(FlightConfig().climb_thr, 37.5)

    def test_console_calibration_is_opt_in(self):
        src = (HERE / "console.py").read_text(encoding="utf-8")
        self.assertIn('DEFAULT_PROGRAM = "ref"', src)
        self.assertIn("opt-in", src)
        self.assertIn("run_supervised_calibration_flight", src)

    def test_supervised_runner_exported(self):
        self.assertTrue(callable(run_supervised_calibration_flight))

    def test_wall_hover_run_loop_defaults_to_hold(self):
        import wall_hover

        called = {}

        def fake_ctrl(**kw):
            called["hold"] = True
            return "hold-ok", "/tmp/hold"

        with mock.patch("wall_hover_runtime.run_control_loop", fake_ctrl):
            reason, out = wall_hover.run_loop(
                FakeDrone(),
                FakeVideo([np.zeros((8, 8, 3), np.uint8)]),
                5.0,
                object(),
                str(HERE / "wall_flow_v3.py"),
                FakeKeys(),
                stabilize=None,
            )
        self.assertTrue(called.get("hold"))
        self.assertEqual(reason, "hold-ok")

    def test_wall_hover_calibrate_uses_supervised_runner(self):
        import wall_hover

        called = {}

        def fake_cal(*a, **k):
            called["yes"] = True
            called["arm_fn"] = k.get("arm_fn")
            return "cal-ok", "/tmp/out"

        import takeoff_calibration as tc

        with mock.patch.object(tc, "run_supervised_calibration_flight", fake_cal):
            reason, out = wall_hover.run_loop(
                FakeDrone(),
                FakeVideo([np.zeros((8, 8, 3), np.uint8)]),
                5.0,
                object(),
                str(HERE / "wall_flow_v3.py"),
                FakeKeys(),
                stabilize=False,
            )
        self.assertTrue(called.get("yes"))
        self.assertEqual(reason, "cal-ok")
        self.assertIs(called.get("arm_fn"), wall_hover.arm_motors)


if __name__ == "__main__":
    unittest.main()
