#include <algorithm>
#include <cmath>
#include <iostream>

#include "differential.h"
#include "mobius.h"

int TestNumericalJacobean() {
  Mobius mobius;
  // An even transverse perturbation preserves the seam and exercises the edges.
  const auto evaluate = [&](double u, double v) {
    Eigen::Vector3d point = mobius.Evaluate(u, v);
    point.z() += std::pow(u - 0.5, 6);
    return point;
  };

  Eigen::Vector2d previous_error;
  for (int N : {32, 64}) {
    Eigen::Vector2d error = Eigen::Vector2d::Zero();
    for (int i = 0; i <= N; ++i) {
      for (int j = 0; j <= 2 * N; ++j) {
        const double u = static_cast<double>(i) / N;
        const double v = static_cast<double>(j) / (2 * N);
        auto exact = mobius.Jacobean(u, v);
        exact(2, 0) += 6.0 * std::pow(u - 0.5, 5);
        const auto J = NumericalJacobean(evaluate, i, j, N, 2 * N);
        if (!J.allFinite()) {
          return 1;
        }
        error = error.cwiseMax((J - exact).colwise().norm().transpose());
      }
    }
    if (N == 64 && (!(error.array() < 1e-5).all() ||
                    !(error.array() * 14.0 < previous_error.array()).all())) {
      std::cerr << "Jacobean errors: " << error.transpose() << '\n';
      return 1;
    }
    previous_error = error;
  }
  return 0;
}

int main() { return TestNumericalJacobean(); }
