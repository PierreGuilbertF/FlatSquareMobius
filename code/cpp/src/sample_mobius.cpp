#include "mobius.h"
#include <Eigen/Geometry>
#include <iomanip>
#include <iostream>
#include <string_view>

int main(int argc, char **argv) {
  const bool metric = argc == 2 && std::string_view(argv[1]) == "--metric";
  const Mobius mobius;
  std::cout << std::setprecision(16);
  for (int i = 0; i <= 600; ++i) {
    const double u = i / 600.0;
    for (int j = 0; j <= 100; ++j) {
      const double v = j / 100.0;
      // The paper uses u along the loop and v across the strip.
      const auto jacobian = mobius.Jacobean(v, u);
      if (metric) {
        const Eigen::Matrix2d g = jacobian.transpose() * jacobian;
        std::cout << g(1, 1) << ' ' << g(0, 1) << ' ' << g(0, 0) << '\n';
        continue;
      }
      const auto point = mobius.Evaluate(v, u);
      const auto normal = jacobian.col(0).cross(jacobian.col(1)).normalized();
      std::cout << point.transpose() << ' ' << normal.transpose() << '\n';
    }
  }
}
