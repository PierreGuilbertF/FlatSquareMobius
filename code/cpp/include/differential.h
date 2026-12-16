#pragma once

#include <Eigen/Core>
#include <functional>

// Fourth-order numerical differential on a Mobius topology.
// Evaluate at (i / u_intervals, j / v_intervals) on the unit square.
// Both endpoints are accepted. Use at least four intervals per direction.
Eigen::Matrix<double, 3, 2> NumericalJacobean(
    const std::function<Eigen::Vector3d(double, double)> &evaluate,
    int i, int j, int u_intervals, int v_intervals);
