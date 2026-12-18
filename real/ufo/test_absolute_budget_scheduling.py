"""Absolute matching must not be marked budget-skipped merely because wide was skipped."""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MATCHER = os.path.join(HERE, "wall_flow_v3.py")

from wall_hover_vision import ReferenceTracker


def _bgr(seed=0):
    rng = np.random.RandomState(seed)
    g = rng.randint(40, 200, (180, 240), dtype=np.uint8)
    for i in range(12):
        cv2.rectangle(g, (8 + i * 18, 10), (20 + i * 18, 70), int(160 - i * 4), -1)
        cv2.circle(g, (30 + i * 15, 120), 6, int(100 + i * 5), -1)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


class AbsoluteBudgetSchedulingTests(unittest.TestCase):
    def test_live_wide_disabled_still_attempts_absolute_and_reloc(self):
        import time as _time

        tr = ReferenceTracker(MATCHER, offline_ignore_match_budget=False, match_budget_ms=80.0)
        t0 = _time.monotonic()
        ok, _, _ = tr.lock_origin(_bgr(1), t0)
        self.assertTrue(ok)
        # Recovery scheduling without force_immediate (that path skips old absolute on purpose).
        # Struggle + local seek still leaves budget for absolute LK/reloc after local attempt.
        tr.last_absolute_capture_t = t0
        tr.linked_to_origin = False
        tr.consecutive_failures = 1
        # Heavily shifted frame so current_lk fails and reloc is needed.
        shifted = np.roll(_bgr(1), shift=40, axis=1)
        cap = _time.monotonic()
        with mock.patch.object(tr, "_wide_match_allowed", return_value=False):
            with mock.patch.object(tr, "_freshness_deadline_exceeded", return_value=False):
                snap = tr.process_frame(shifted, cap, camera_frame_id=50)
        m = snap.measurement
        self.assertTrue(
            m.absolute_matching_attempted,
            f"attempted={m.absolute_matching_attempted} skipped={m.absolute_matching_skipped} "
            f"reason={m.reason} wide_skip={m.wide_matching_skip_reason} "
            f"abs_budget_skip={m.absolute_skipped_due_to_budget}",
        )
        # Core bug fix: disabling/skipping wide must not mark absolute as budget-skipped
        # when absolute work was actually attempted.
        self.assertFalse(m.absolute_matching_skipped)
        self.assertFalse(m.absolute_skipped_due_to_budget)
        if m.wide_matching_skipped:
            self.assertEqual(m.wide_matching_skip_reason, "live_wide_disabled")

    def test_diagnostics_fields_present(self):
        tr = ReferenceTracker(MATCHER, offline_ignore_match_budget=True)
        ok, _, _ = tr.lock_origin(_bgr(2), 0.0)
        self.assertTrue(ok)
        snap = tr.process_frame(_bgr(2), 0.05, camera_frame_id=2)
        m = snap.measurement
        for name in (
            "absolute_matching_attempted",
            "absolute_matching_failed",
            "absolute_matching_skipped",
            "wide_matching_skip_reason",
            "budget_remaining_at_skip_ms",
        ):
            self.assertTrue(hasattr(m, name), name)


if __name__ == "__main__":
    unittest.main()
