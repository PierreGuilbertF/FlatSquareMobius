#include "stage.h"
#include "differential.h"
#include "geometry.h"
#include "mobius.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
  constexpr int n = 256;
  const StageParameters parameters;
  const auto stage = ApplyInitialStage(n, parameters);
  const auto &initial = stage.surfaces.front();
  const auto &final = stage.surfaces.back();
  if (std::abs(initial.defect_norm - 0.99) > 1e-13 ||
      !(final.defect_norm < initial.defect_norm && final.target_error < 0.08))
    return 1;

  const Mobius mobius;
  for (int j = 0; j < 4; ++j) {
    const auto &current = stage.surfaces[j];
    const auto &next = stage.surfaces[j + 1];
    if (!(next.minimum_metric > 0 && next.minimum_defect > 0 &&
          next.seam_error < 1e-12 && next.points.size() == (n + 1) * (n + 1))) {
      std::cerr << "Invalid grid after phase " << j << '\n';
      return 1;
    }

    // Reconstruct each update using the initial weights and the current frame.
    const SurfaceEvaluator sample = [&](double u, double v) {
      return current.points[std::lround(v * n) * (n + 1) + std::lround(u * n)];
    };
    for (int row : {0, 37, 123, n}) {
      for (int col : {0, 41, 163, n}) {
        const double u = double(col) / n, v = double(row) / n;
        const auto J0 = mobius.Jacobean(u, v);
        const auto weights = ComputeWeights(Eigen::Matrix2d::Identity() - PullbackMetric(J0), u, v);
        const auto J = j == 0 ? J0 : NumericalJacobean(sample, col, row, n, n);
        const auto expected = EvaluateCorrugation(sample(u, v), J, EvaluatePhase(j, u, v),
            std::sqrt(parameters.rho * weights[j]), parameters.frequencies[j]);
        if (!expected.isApprox(next.points[row * (n + 1) + col], 1e-12)) {
          std::cerr << "Incorrect cumulative correction for phase " << j << '\n';
          return 1;
        }
      }
    }
  }

  auto invalid = parameters;
  invalid.frequencies[3] = 100.0;
  try {
    ApplyInitialStage(8, invalid);
    return 1;
  } catch (const std::invalid_argument &) {
    return 0;
  }
}
