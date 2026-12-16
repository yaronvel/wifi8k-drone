#include "AeroModel.hh"

#include <algorithm>

namespace cave_aero {

static bool valid(double x) { return std::isfinite(x) && x > 0; }

double groundEffectRatio(double z, const AeroParams &p) {
  if (!valid(z)) return 1.0;
  const double R = p.rotor_radius;
  z = std::max(z, p.ge_min_z_over_r * R);
  const double q = R / (4.0 * z);
  const double ratio = 1.0 / (1.0 - q * q);
  return std::clamp(ratio, 1.0, p.ge_max_ratio);
}

double ceilingEffectRatio(double z, const AeroParams &p) {
  if (!valid(z)) return 1.0;
  const double R = p.rotor_radius;
  z = std::max(z, p.ce_min_z_over_r * R);
  const double q = R / z;
  const double denom = 1.0 - (q * q) / p.ce_k1;
  if (denom <= 0) return p.ce_max_ratio;
  return std::clamp(1.0 / denom, 1.0, p.ce_max_ratio);
}

double wallSuction(double d, double total_thrust, const AeroParams &p) {
  if (!valid(d) || total_thrust <= 0) return 0.0;
  const double R = p.rotor_radius;
  const double range = p.wall_range_over_r * R;
  if (d >= range) return 0.0;
  d = std::max(d, 0.5 * R);
  const double q = R / d;
  // fade to zero at the range limit so the force has no step
  const double fade = 1.0 - d / range;
  const double f = p.wall_k * total_thrust * q * q * fade;
  return std::min(f, p.wall_max_frac * total_thrust);
}

double confinement(const double *dists, int n, const AeroParams &p) {
  if (n <= 0) return 0.0;
  const double range = p.conf_range_over_r * p.rotor_radius;
  double sum = 0;
  for (int i = 0; i < n; ++i) {
    const double d = dists[i];
    if (valid(d) && d < range) sum += 1.0 - d / range;
  }
  return std::clamp(sum / n, 0.0, 1.0);
}

double dustLevel(double floor_dist, double thrust_over_hover, const AeroParams &p) {
  if (!valid(floor_dist)) return 0.0;
  const double h0 = p.dust_height_over_r * p.rotor_radius;
  if (floor_dist >= h0) return 0.0;
  const double geo = 1.0 - floor_dist / h0;
  return std::clamp(geo * std::max(thrust_over_hover, 0.0), 0.0, 1.0);
}

double ouStep(double x, double sigma, double tau, double dt, double gauss) {
  if (tau <= 0) return sigma * gauss;
  return x - x * dt / tau + sigma * std::sqrt(2.0 * dt / tau) * gauss;
}

}  // namespace cave_aero
