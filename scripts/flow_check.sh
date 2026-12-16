#!/usr/bin/env bash
# flow_check.sh: is PX4 getting optical flow + range data, and is EKF2 using them?
B="${PX4_DIR:-$HOME/PX4-Autopilot}/build/px4_sitl_default/bin"
for t in sensor_optical_flow distance_sensor vehicle_optical_flow; do
  echo "== $t"
  "$B/px4-listener" --instance 0 "$t" -n 1 2>&1 | grep -E 'never|quality|pixel_flow|current_distance|integration_timespan|signal_quality|delta_angle_available|Topic' | head -6
done
echo "== estimator_status_flags"
"$B/px4-listener" --instance 0 estimator_status_flags -n 1 2>&1 | grep -E 'cs_opt_flow:|cs_rng_hgt:|cs_baro_hgt:|cs_inertial_dead_reckoning|reject_optflow|fs_bad_optflow'
echo "== vehicle_local_position"
"$B/px4-listener" --instance 0 vehicle_local_position -n 1 2>&1 | grep -E 'xy_valid|v_xy_valid|dead_reckoning|dist_bottom:|dist_bottom_valid| z:'
