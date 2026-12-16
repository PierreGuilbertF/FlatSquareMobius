#include "phase.h"

#include <cmath>
#include <iostream>

int main() {
  constexpr double h = 1e-5;
  for (int j = 0; j < 4; ++j) {
    for (double u : {0.0, 0.25, 0.5, 1.0}) {
      for (double v : {0.0, 0.125, 0.5, 0.75, 1.0}) {
        const auto phase = EvaluatePhase(j, u, v);
        const auto transformed = EvaluatePhase(j, 1.0 - u, v + 1.0);
        const double sign = j == 3 ? 1.0 : -1.0;
        const double shift = j == 3 ? 1.0 : 0.0;
        const Eigen::Vector2d gradient(-phase.gradient.x(), phase.gradient.y());
        if (std::abs(transformed.value - (sign * phase.value + shift)) > 1e-13 ||
            !transformed.gradient.isApprox(sign * gradient, 1e-13)) {
          std::cerr << "Seam mismatch for phase " << j << '\n';
          return 1;
        }

        const double du = (EvaluatePhase(j, u + h, v).value -
                           EvaluatePhase(j, u - h, v).value) / (2.0 * h);
        const double dv = (EvaluatePhase(j, u, v + h).value -
                           EvaluatePhase(j, u, v - h).value) / (2.0 * h);
        if (!phase.gradient.isApprox(Eigen::Vector2d(du, dv), 1e-9)) {
          std::cerr << "Gradient mismatch for phase " << j << '\n';
          return 1;
        }
      }
    }
  }
  return 0;
}
