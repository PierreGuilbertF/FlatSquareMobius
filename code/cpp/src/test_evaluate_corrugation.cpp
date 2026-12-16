#include "corrugation.h"
#include "differential.h"
#include "geometry.h"
#include "mobius.h"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {
// Differentiate from inside each edge, without assuming the seam relation.
Eigen::Vector3d SeamDerivative(const SurfaceEvaluator &surface, double u, double v) {
  const double h = (v == 0.0 ? 1.0 : -1.0) / 65536;
  return (-25 * surface(u, v) + 48 * surface(u, v + h) -
          36 * surface(u, v + 2 * h) + 16 * surface(u, v + 3 * h) -
          3 * surface(u, v + 4 * h)) / (12 * h);
}
} // namespace

int main() {
  const Mobius mobius;
  constexpr double rho = 0.1;
  constexpr int intervals = 65536;
  for (int j = 0; j < 4; ++j) {
    double previous_error = 0.0;
    for (double base : {16.0, 64.0}) {
      const double frequency = base + (j == 3 ? 0.5 : 0.0);
      const SurfaceEvaluator surface = [&](double u, double v) {
        const auto J = mobius.Jacobean(u, v);
        const Eigen::Matrix2d defect = Eigen::Matrix2d::Identity() - PullbackMetric(J);
        const double amplitude = std::sqrt(rho * ComputeWeights(defect, u, v)[j]);
        return EvaluateCorrugation(mobius.Evaluate(u, v), J, EvaluatePhase(j, u, v),
                                   amplitude, frequency);
      };

      double error = 0.0;
      for (int i = 0; i <= intervals; i += intervals / 16) {
        const double u = double(i) / intervals;
        const auto left = NumericalJacobean(surface, i, 0, intervals, intervals);
        const auto right = NumericalJacobean(surface, intervals - i, intervals,
                                             intervals, intervals);
        if (!(surface(u, 0) - surface(1 - u, 1)).isZero(1e-12) ||
            !(left.col(0) + right.col(0)).isZero(1e-8) ||
            !(SeamDerivative(surface, u, 0) -
              SeamDerivative(surface, 1 - u, 1)).isZero(1e-8)) {
          std::cerr << "Seam mismatch for phase " << j << " at u = " << u << '\n';
          return 1;
        }

        // Sample away from a regular subdivision of the oscillation period.
        for (int k = 0; k <= 19; ++k) {
          const int index = k * intervals / 19;
          const double v = double(index) / intervals;
          const auto g = PullbackMetric(mobius.Jacobean(u, v));
          const auto weights = ComputeWeights(Eigen::Matrix2d::Identity() - g, u, v);
          const auto gradient = EvaluatePhase(j, u, v).gradient;
          const Eigen::Matrix2d target = g + rho * weights[j] * gradient * gradient.transpose();
          const auto J = NumericalJacobean(surface, i, index, intervals, intervals);
          const double residual = (PullbackMetric(J) - target).norm();
          if (!std::isfinite(residual))
            return 1;
          error = std::max(error, residual);
        }
      }
      std::cout << "Phase " << j << ", N = " << frequency
                << ", maximum metric error = " << error << '\n';
      if (previous_error > 0.0 && error > 0.4 * previous_error)
        return 1;
      previous_error = error;
    }
  }
  return 0;
}
