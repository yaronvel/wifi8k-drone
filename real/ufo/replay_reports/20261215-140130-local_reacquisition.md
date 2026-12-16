# LOCAL reacquisition replay — recording gap

**Flight requested:** `/home/yaron/Projects/cave-drone-gz/real/ufo/results/20261215/20261215-140130-wallhover`
**Status:** JPEG frame set / CSV not present in workspace (checked `results/20261215/`).

## Honest limitation

Offline pixel-identical A/B replay of frames 228–248 could not be executed because
`20261215-140130-wallhover` frames are not available locally or via the configured
remote. Thresholds were **not** relaxed to force a synthetic success.

## Configuration contradiction (preserved)

| Parameter | Value |
| --- | --- |
| `LOCAL_MIN_RESET_INTERVAL_S` | 1.5 s |
| Absolute track-lost land (`TRACK_LOST_LAND_S`) | 1.0 s |

A second **independent LOCAL origin activation** after the first acquisition at
~6.50 s cannot complete before the absolute watchdog lands at ~7.148 s, because
the reset cooldown (1.5 s) exceeds the remaining watchdog budget (~0.65 s after
first LOCAL). Search/validate of a replacement is allowed immediately; activation
reports `minimum_reset_interval`.

## Answers from the observed flight sequence (not pixel replay)

1. **When original LOCAL becomes unusable:** between frames 239–242 (LOCAL match
   failures / 0-inlier unknowns); by frame 242 the lifecycle would declare LOST
   (3 distinct fails or 150 ms without LOCAL success).
2. **When replacement searching begins:** immediately on LOCAL loss (no 300 ms delay).
3. **Frames 244–248 viability:** relative inliers 24–33 — useful as candidate
   *evidence*, not automatic LOCAL validation.
4. **Validation:** three consecutive distinct-frame validation still required;
   relative-only does not qualify.
5. **Activation block:** `minimum_reset_interval` (1.5 s since first LOCAL) —
   blocks activation before land even if validation would succeed.
6. **Reacquisition before 7.148 s land:** **search/validate yes; activate new
   independent origin no** (cooldown vs 1.0 s watchdog). Linked reactivation of
   a prior LOCAL coordinate system would still be gated by the same activation
   helper today.

## Synthetic expected-state table (modified implementation)

| frame_id | capture_t | pose_mode | local_reference_id | local_tracking_state | local_consecutive_failures | inlier_count | local_candidate_frame_id | local_validation_streak | local_rejection_reason | local_reset_cooldown_remaining_ms | absolute_watchdog_remaining_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 231 | 6.5 | LOCAL | 231 | LOCAL_TRACKING | 0 | 15 | -1 | 0 |  | 1500 | 500 |
| 239 | 6.79 | LOCAL | 231 | LOCAL_TRACKING | 0 | 15 | -1 | 0 |  | 1210 | 210 |
| 240 | 6.83 | RELATIVE | 231 | LOCAL_DEGRADED | 1 | 35 | -1 | 0 | local_track_fail | 1170 | 170 |
| 241 | 6.88 | UNKNOWN | 231 | LOCAL_DEGRADED | 2 | 0 | -1 | 0 | local_track_fail | 1120 | 120 |
| 242 | 6.92 | RELATIVE | -1 | LOCAL_REACQUIRING | 0 | 25 | 242 | 0 | local_lost | 1080 | 80 |
| 243 | 6.96 | UNKNOWN | -1 | LOCAL_REACQUIRING | 0 | 0 | 243 | 0 |  | 1040 | 40 |
| 244 | 6.98 | RELATIVE | -1 | LOCAL_REACQUIRING | 0 | 27 | 244 | 0 |  | 1020 | 20 |
| 245 | 7.02 | RELATIVE | -1 | LOCAL_VALIDATING | 0 | 33 | 245 | 0 | minimum_reset_interval | 980 | 0 |
| 246 | 7.07 | RELATIVE | -1 | LOCAL_VALIDATING | 0 | 33 | 246 | 0 | minimum_reset_interval | 930 | 0 |
| 247 | 7.09 | RELATIVE | -1 | LOCAL_VALIDATING | 0 | 29 | 247 | 0 | minimum_reset_interval | 910 | 0 |
| 248 | 7.13 | RELATIVE | -1 | LOCAL_VALIDATING | 0 | 24 | 248 | 0 | minimum_reset_interval | 870 | 0 |
