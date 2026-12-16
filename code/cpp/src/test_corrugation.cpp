#include "corrugation.h"
#include "geometry.h"
#include "mobius.h"

#include <algorithm>
#include <iostream>

int main() {
  Mobius mobius;
  const auto evaluate = [&](double u, double v) { return mobius.Evaluate(u, v); };
  const auto jacobean = [&](double u, double v) { return mobius.Jacobean(u, v); };
  const auto phase = [](double u, double) {
    return CorrugationPhase{u - 0.5, Eigen::Vector2d::UnitX()};
  };
  double previous_error = 0.0;
  for (int N : {16, 64}) {
    const auto surface = BuildCorrugation(evaluate, jacobean, phase, 0.5, N);
    double error = 0.0;
    for (int i = 0; i < 37; ++i) {
      const double u = (i + 0.5) / 37;
      if (!((surface(u, 1) - surface(1 - u, 0)).norm() < 1e-12)) return 1;
      for (int j = 1; j < 12; ++j) {
        const double v = j / 12.0, h = 1e-6;
        Eigen::Matrix<double, 3, 2> J;
        J.col(0) = (surface(u+h,v) - surface(u-h,v)) / (2*h);
        J.col(1) = (surface(u,v+h) - surface(u,v-h)) / (2*h);
        auto target = PullbackMetric(jacobean(u, v));
        target(0, 0) += 0.495;
        const double residual = (PullbackMetric(J) - target).norm();
        if (!std::isfinite(residual)) return 1;
        error = std::max(error, residual);
      }
    }
    std::cout << "N = " << N << ", maximum metric error = " << error << '\n';
    if (N == 64 && (error >= previous_error / 2 || error >= 0.04)) return 1;
    previous_error = error;
  }
  return 0;
}
