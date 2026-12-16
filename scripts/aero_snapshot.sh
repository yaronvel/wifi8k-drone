#!/usr/bin/env bash
# One reading of every /cave_aero topic (needs the sim running).
export GZ_IP=127.0.0.1
for t in floor_dist ceil_dist wall_dist ground_ratio ceiling_ratio wall_force turb_force confinement dust thrust props_broken; do
  v=$(timeout 3 gz topic -e -n 1 -t /cave_aero/$t 2>/dev/null | awk '/data/{print $2}')
  printf "%-14s %s\n" "$t" "${v:-(none)}"
done
