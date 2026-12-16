#include "phase.h"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace {
constexpr double pi = std::numbers::pi;

double PhaseAngle(int j, double v) {
  return pi * v + 2.0 * pi * j / 3.0;
}
} // namespace

CorrugationPhase EvaluatePhase(int j, double u, double v, double s) {
  if (j < 0 || j > 3)
    throw std::out_of_range("Phase index must be between 0 and 3");

  if (j == 3)
    return {v, Eigen::Vector2d::UnitY()};

  const double angle = PhaseAngle(j, v);
  return {u - 0.5 + (s / pi) * std::sin(angle),
          Eigen::Vector2d(1.0, s * std::cos(angle))};
}

Eigen::Vector4d ComputeWeights(const Eigen::Matrix2d &defect, double /*u*/,
                               double v, double s) {
  // The longitudinal coordinate is v in the code and u in the paper.
  const double A = defect(1, 1);
  const double B = defect(0, 1);
  const double C = defect(0, 0);

  Eigen::Vector4d weights;
  for (int j = 0; j < 3; ++j)
    weights[j] = C / 3.0 + 2.0 * B * std::cos(PhaseAngle(j, v)) / (3.0 * s);

  weights[3] = A - 0.5 * s * (s * C + B * std::cos(3.0 * pi * v));
  return weights;
}
