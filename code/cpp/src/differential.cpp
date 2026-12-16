#include "differential.h"
#include <algorithm>
#include <stdexcept>

Eigen::Matrix<double, 3, 2> NumericalJacobean(
    const std::function<Eigen::Vector3d(double, double)> &evaluate,
    int i, int j, int u_intervals, int v_intervals) {
  if (u_intervals < 4 || v_intervals < 4 || i < 0 || i > u_intervals ||
      j < 0 || j > v_intervals) {
    throw std::invalid_argument("Invalid Mobius grid or sample index");
  }

  const double u = static_cast<double>(i) / u_intervals;
  const double v = static_cast<double>(j) / v_intervals;
  Eigen::Matrix<double, 3, 2> J = Eigen::Matrix<double, 3, 2>::Zero();

  // Shift the five-point stencil inside the free boundaries.
  static constexpr int weights[5][5] = {
      {-25, 48, -36, 16, -3}, {-3, -10, 18, -6, 1}, {1, -8, 0, 8, -1},
      {-1, 6, -18, 10, 3}, {3, -16, 36, -48, 25}};
  const int first = std::clamp(i - 2, 0, u_intervals - 4);
  for (int k = 0; k < 5; ++k) {
    const int weight = weights[i - first][k];
    if (weight != 0) {
      J.col(0) += weight * evaluate(static_cast<double>(first + k) / u_intervals, v);
    }
  }

  // Crossing the seam reverses the transverse coordinate.
  for (int offset : {-2, -1, 1, 2}) {
    long long index = static_cast<long long>(j) + offset;
    double sample_u = u;
    if (index < 0 || index > v_intervals) {
      index += index < 0 ? v_intervals : -v_intervals;
      sample_u = static_cast<double>(u_intervals - i) / u_intervals;
    }
    J.col(1) += weights[2][offset + 2] *
                evaluate(sample_u, static_cast<double>(index) / v_intervals);
  }

  J.col(0) *= u_intervals / 12.0;
  J.col(1) *= v_intervals / 12.0;
  return J;
}
