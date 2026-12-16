#include "geometry.h"
#include "mobius.h"
#include "phase.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>

int main() {
  const Mobius mobius;
  constexpr int intervals = 100;
  constexpr double tolerance = 1e-14;
  double max_error = 0.0;

  for (int i = 0; i <= intervals; ++i) {
    const double u = double(i) / intervals;
    for (int k = 0; k <= intervals; ++k) {
      const double v = double(k) / intervals;
      const Eigen::Matrix2d initial =
          Eigen::Matrix2d::Identity() - PullbackMetric(mobius.Jacobean(u, v));
      Eigen::Matrix2d mixed = initial;
      mixed(0, 1) = mixed(1, 0) = 0.05 * std::cos(std::numbers::pi * v);

      for (const auto &defect : {initial, mixed}) {
        const auto weights = ComputeWeights(defect, u, v);
        if (!(weights.array() > 0.0).all()) {
          std::cerr << "Nonpositive weight at " << u << ", " << v << '\n';
          return 1;
        }

        Eigen::Matrix2d reconstructed = Eigen::Matrix2d::Zero();
        for (int j = 0; j < 4; ++j) {
          const auto gradient = EvaluatePhase(j, u, v).gradient;
          reconstructed += weights[j] * gradient * gradient.transpose();
        }
        const double error = (defect - reconstructed).norm();
        if (!(error < tolerance)) {
          std::cerr << "Reconstruction error " << error << " at " << u << ", " << v << '\n';
          return 1;
        }
        max_error = std::max(max_error, error);

        // Reflection of u changes the sign of both mixed entries.
        Eigen::Matrix2d transformed = defect;
        transformed(0, 1) *= -1.0;
        transformed(1, 0) *= -1.0;
        const auto lifted = ComputeWeights(transformed, 1.0 - u, v + 1.0);
        if (!weights.isApprox(lifted, tolerance)) {
          std::cerr << "Weight mismatch at " << u << ", " << v << '\n';
          return 1;
        }
      }
    }
  }
  std::cout << "Maximum reconstruction error: " << max_error << '\n';
  return 0;
}
