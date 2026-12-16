// AeroModel.hh: near-surface rotor aerodynamics for a multirotor in a confined space.
//
// Pure functions, no Gazebo types, so they can be unit-tested and later swapped
// for lookup tables fitted from CFD (Phase 1A: OpenFOAM / RotorPy).
//
// Every coefficient here is a PLACEHOLDER until we fit it from CFD or flight data.
// The functional forms follow the literature:
//   ground effect : Cheeseman & Bennett (1955), T_IGE/T_OGE = 1 / (1 - (R/4z)^2)
//   ceiling effect: inverse-square form after Sanchez-Cuevas, Heredia, Ollero (2017),
//                   T_ICE/T = 1 / (1 - (1/k1) (R/z)^2)
//   wall suction  : Coanda-like pull toward a near wall, ~ T (R/d)^2   (parametric)
//   recirculation : random forces/torques scaled by thrust x confinement (parametric)
//   brownout      : dust level from floor distance x downwash strength (parametric)
#pragma once

#include <array>
#include <cmath>

namespace cave_aero {

struct AeroParams {
  double rotor_radius = 0.14;    // m (PX4 gz x500 model: 0.279 m props)

  // ground effect
  double ge_min_z_over_r = 0.5;  // clamp: below this the formula blows up
  double ge_max_ratio = 1.4;     // cap on T_IGE / T_OGE

  // ceiling effect
  double ce_k1 = 6.924;
  double ce_min_z_over_r = 0.6;
  double ce_max_ratio = 1.6;

  // wall suction
  double wall_k = 0.08;          // F = wall_k * T_total * (R/d)^2
  double wall_range_over_r = 6;  // no effect beyond this distance
  double wall_max_frac = 0.25;   // cap: max fraction of total thrust

  // recirculation turbulence
  double turb_force_k = 0.06;    // force sigma = k * T_total * confinement
  double turb_torque_k = 0.004;  // torque sigma (N m per N of thrust) * confinement
  double turb_tau = 0.08;        // s, correlation time (Ornstein-Uhlenbeck)
  double conf_range_over_r = 8;  // surfaces closer than this count as confining

  // brownout / dust kick-up
  double dust_height_over_r = 8; // dust starts lifting below this floor distance
};

// T_IGE / T_OGE for one rotor at height z (m) above the floor. z <= 0 or NaN -> 1.
double groundEffectRatio(double z, const AeroParams &p);

// T_ICE / T for one rotor at distance z (m) below a ceiling. z <= 0 or NaN -> 1.
double ceilingEffectRatio(double z, const AeroParams &p);

// Magnitude (N) of the pull toward a wall at distance d (m), given total thrust (N).
double wallSuction(double d, double total_thrust, const AeroParams &p);

// Confinement 0..1 from a set of distances (m): 0 = open air, 1 = boxed in.
double confinement(const double *dists, int n, const AeroParams &p);

// Dust kick-up level 0..1 from floor distance (m) and thrust relative to hover.
double dustLevel(double floor_dist, double thrust_over_hover, const AeroParams &p);

// One Ornstein-Uhlenbeck step: x' = x - x dt/tau + sigma sqrt(2 dt / tau) n,  n ~ N(0,1).
double ouStep(double x, double sigma, double tau, double dt, double gauss);

}  // namespace cave_aero
