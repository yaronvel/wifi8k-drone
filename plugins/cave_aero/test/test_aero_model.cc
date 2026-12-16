// Sanity tests for the aero formulas: limits, monotonicity, caps.
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "AeroModel.hh"

using namespace cave_aero;

static int fails = 0;
#define CHECK(cond)                                              \
  do {                                                           \
    if (!(cond)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); ++fails; } \
  } while (0)

int main() {
  AeroParams p;
  const double R = p.rotor_radius;

  // ground effect: 1 far away, grows when closer, capped, NaN-safe
  CHECK(std::fabs(groundEffectRatio(10 * R, p) - 1.0) < 0.001);
  CHECK(groundEffectRatio(1 * R, p) > groundEffectRatio(2 * R, p));
  CHECK(std::fabs(groundEffectRatio(1 * R, p) - 1.0 / (1 - 1.0 / 16)) < 1e-9);  // textbook value
  CHECK(groundEffectRatio(0.01 * R, p) <= p.ge_max_ratio);
  CHECK(groundEffectRatio(NAN, p) == 1.0);
  CHECK(groundEffectRatio(-1, p) == 1.0);

  // ceiling effect: stronger than ground effect at the same distance (known result)
  CHECK(ceilingEffectRatio(1 * R, p) > groundEffectRatio(1 * R, p));
  CHECK(ceilingEffectRatio(0.1 * R, p) <= p.ce_max_ratio);
  CHECK(std::fabs(ceilingEffectRatio(20 * R, p) - 1.0) < 0.001);

  // wall suction: zero outside range, monotone, capped
  const double T = 20.0;
  CHECK(wallSuction(p.wall_range_over_r * R + 0.01, T, p) == 0.0);
  CHECK(wallSuction(1 * R, T, p) > wallSuction(2 * R, T, p));
  CHECK(wallSuction(0.01, T, p) <= p.wall_max_frac * T + 1e-12);
  CHECK(wallSuction(1 * R, 0, p) == 0.0);

  // confinement
  double open[6] = {NAN, NAN, NAN, NAN, NAN, NAN};
  double boxed[6] = {R, R, R, R, R, R};
  CHECK(confinement(open, 6, p) == 0.0);
  CHECK(confinement(boxed, 6, p) > 0.8);

  // dust
  CHECK(dustLevel(100, 1, p) == 0.0);
  CHECK(dustLevel(1 * R, 1, p) > dustLevel(4 * R, 1, p));
  CHECK(dustLevel(1 * R, 0, p) == 0.0);

  // OU noise: stationary std ~ sigma
  double x = 0, s2 = 0;
  std::srand(1);
  const int N = 200000;
  for (int i = 0; i < N; ++i) {
    double u1 = (std::rand() + 1.0) / (RAND_MAX + 2.0), u2 = (std::rand() + 1.0) / (RAND_MAX + 2.0);
    double g = std::sqrt(-2 * std::log(u1)) * std::cos(2 * M_PI * u2);
    x = ouStep(x, 1.0, 0.08, 0.004, g);
    s2 += x * x;
  }
  const double sd = std::sqrt(s2 / N);
  CHECK(sd > 0.85 && sd < 1.15);

  std::printf("ground ratio at h=R: %.3f, h=2R: %.3f | ceiling at R: %.3f | wall at R (T=20N): %.2f N | OU sd %.3f\n",
              groundEffectRatio(R, p), groundEffectRatio(2 * R, p), ceilingEffectRatio(R, p),
              wallSuction(R, T, p), sd);
  std::printf(fails ? "%d FAILED\n" : "all aero model tests passed\n", fails);
  return fails ? 1 : 0;
}
