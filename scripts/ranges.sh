#!/usr/bin/env bash
# ranges.sh: one reading of every CaveAero range topic (noisy and _true)
export GZ_IP=127.0.0.1
for t in floor_dist ceil_dist dist_front dist_left dist_right dist_front_left dist_front_right \
         dist_back_left dist_back_right floor_dist_true ceil_dist_true wall_dist_true; do
  v=$(timeout 3 gz topic -e -t "/cave_aero/$t" -n 1 2>/dev/null | awk '/data/{print $2}')
  printf "%-18s %s\n" "$t" "${v:--}"
done
