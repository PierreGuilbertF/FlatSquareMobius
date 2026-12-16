#include "profile.h"

#include <cmath>
#include <iostream>
#include <math.h>

int main() {
  constexpr double h = 1e-5;
  constexpr double tolerance = 1e-13;
  for (double amplitude : {0.0, 1e-10, 0.001, 0.01, 0.25, 1.0}) {
    for (double norm : {0.5, 1.0, 10.0, 100.0}) {
      const CorrugationProfile profile(amplitude, norm);
      const double angle = ComputeAngularAmplitude(amplitude, norm);
      const double mean = 1.0 / std::hypot(1.0, amplitude * norm);
      if (!(angle >= 0.0 && angle <= 2.404825557695773 &&
            std::abs(::j0(angle) - mean) < tolerance)) {
        std::cerr << "Bessel inversion failed\n";
        return 1;
      }

      Eigen::Vector2d average = Eigen::Vector2d::Zero();
      for (int i = 0; i < 128; ++i) {
        const double t = i / 128.0;
        const auto velocity = profile.EvaluateProfileDerivative(t);
        average += velocity / 128.0;
        const double circle = velocity.squaredNorm() + 2.0 * velocity.x() / norm;
        if (!(std::abs(circle - amplitude * amplitude) <=
              tolerance * amplitude * amplitude)) {
          std::cerr << "Circle constraint failed at t = " << t << '\n';
          return 1;
        }

        const auto value = profile.EvaluateProfile(t);
        const Eigen::Vector2d half_period(value.x(), -value.y());
        if (!(profile.EvaluateProfile(t + 1.0) - value).isZero(tolerance) ||
            !(profile.EvaluateProfile(-t) + value).isZero(tolerance) ||
            !(profile.EvaluateProfile(t + 0.5) - half_period).isZero(tolerance)) {
          std::cerr << "Profile symmetry failed at t = " << t << '\n';
          return 1;
        }

        const Eigen::Vector2d derivative =
            (profile.EvaluateProfile(t + h) - profile.EvaluateProfile(t - h)) /
            (2.0 * h);
        if (!((derivative - velocity).norm() <= 1e-8 * amplitude)) {
          std::cerr << "Profile derivative mismatch at t = " << t << '\n';
          return 1;
        }
      }
      if (!average.isZero(tolerance * amplitude)) {
        std::cerr << "Nonzero mean velocity\n";
        return 1;
      }
    }
  }
  return 0;
}
