#include "mobius.h"
#include <cmath>

Eigen::Vector3d Mobius::Evaluate(double u, double v) const {
  // assert u and v in [0, 1]^2
  const double l = (u - 0.5) * width_;
  const double theta = v * 2.0 * M_PI;
  const Eigen::Vector3d circle =
      radius_ * Eigen::Vector3d(std::cos(theta), std::sin(theta), 0.0);
  const Eigen::Vector3d band =
      l * Eigen::Vector3d(std::cos(theta / 2.0) * std::cos(theta),
                          std::cos(theta / 2.0) * std::sin(theta),
                          std::sin(theta / 2.0));
  return circle + band;
}

Eigen::Matrix<double, 3, 2> Mobius::Jacobean(double u, double v) const {
  // assert (u, v) in [0, 1]^2
  Eigen::Matrix<double, 3, 2> jacobean;

  const double l = (u - 0.5) * width_;
  const double theta = v * 2.0 * M_PI;

  // Partial derivatice relatice to u (band width)
  const Eigen::Vector3d partial_u(std::cos(theta / 2.0) * std::cos(theta),
                                  std::cos(theta / 2.0) * std::sin(theta),
                                  std::sin(theta / 2.0));

  // Partial derivative relative to v (angle)
  const double a = -radius_ * std::sin(theta) -
                   l * (0.5 * std::sin(theta / 2.0) * std::cos(theta) +
                        std::cos(theta / 2.0) * std::sin(theta));
  const double b = radius_ * std::cos(theta) +
                   l * (-0.5 * std::sin(theta / 2.0) * std::sin(theta) +
                        std::cos(theta / 2.0) * std::cos(theta));
  const double c = 0.5 * l * std::cos(theta / 2.0);
  const Eigen::Vector3d partial_v(a, b, c);

  jacobean.col(0) = width_ * partial_u;
  jacobean.col(1) = 2.0 * M_PI * partial_v;
  return jacobean;
}