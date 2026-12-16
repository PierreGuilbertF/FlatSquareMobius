#pragma once

#include <Eigen/Core>

inline Eigen::Matrix<double, 2, 2>
PullbackMetric(const Eigen::Matrix<double, 3, 2> &J) {
  return J.transpose() * J;
}