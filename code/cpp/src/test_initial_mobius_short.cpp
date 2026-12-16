#include <algorithm>
#include <iostream>
#include <numeric>
#include <vector>

#include <Eigen/Eigenvalues>

#include "geometry.h"
#include "mobius.h"

int InitialMobiusShort() {
  Mobius mobius;

  const unsigned int N = 1000;
  const double delta = 1.0 / static_cast<double>(N - 1);

  double maximal_eigen_value = 0.0;

  for (int i = 0; i < N; ++i) {
    const double u = static_cast<double>(i) * delta;
    for (int j = 0; j < N; ++j) {
      const double v = static_cast<double>(j) * delta;

      // Compute metric
      const Eigen::Matrix<double, 3, 2> J = mobius.Jacobean(u, v);
      const Eigen::Matrix<double, 2, 2> g = PullbackMetric(J);

      // Compute eigen values and sort them
      const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 2, 2>> solver(
          g);
      const auto evals = solver.eigenvalues();
      std::vector<int> idx(evals.size());
      std::iota(idx.begin(), idx.end(), 0);
      // Descending order
      std::sort(idx.begin(), idx.end(),
                [&](int a, int b) { return evals(a) > evals(b); });

      maximal_eigen_value = std::max(maximal_eigen_value, evals(idx[0]));
    }
  }

  return maximal_eigen_value < 1.0 ? 0 : 1;
}

int main() { return InitialMobiusShort(); }
