#include <iostream>

#include "mobius.h"

int InitialMobiusSeam() {
  Mobius mobius;

  const unsigned int N = 1001;
  const double tolerance = 1e-12;

  for (unsigned int i = 0; i < N; ++i) {
    const double u = static_cast<double>(i) / (N - 1);
    const Eigen::Vector3d end = mobius.Evaluate(u, 1.0);
    const Eigen::Vector3d start = mobius.Evaluate(1.0 - u, 0.0);
    const auto J_end = mobius.Jacobean(u, 1.0);
    const auto J_start = mobius.Jacobean(1.0 - u, 0.0);

    // The seam reverses the transverse derivative.
    const double position_error = (end - start).norm();
    const double u_error = (J_end.col(0) + J_start.col(0)).norm();
    const double v_error = (J_end.col(1) - J_start.col(1)).norm();
    if (!(position_error <= tolerance && u_error <= tolerance &&
          v_error <= tolerance)) {
      std::cerr << "Seam mismatch at u = " << u << ", position error = "
                << position_error << ", u derivative error = " << u_error
                << ", v derivative error = " << v_error << '\n';
      return 1;
    }
  }
  return 0;
}

int main() { return InitialMobiusSeam(); }
