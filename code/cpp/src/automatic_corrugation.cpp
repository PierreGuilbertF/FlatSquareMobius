#include "automatic_corrugation.h"
#include "corrugation.h"
#include "differential.h"
#include "geometry.h"
#include "mobius.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using Matrix = Eigen::Matrix<double, 3, 2>;
struct Measures {
  double minimum = 1, maximum = 0;
  Eigen::Vector2d score = Eigen::Vector2d::Zero();
};

size_t Index(double u, double v, int n) {
  return size_t(std::lround(v * n)) * (n + 1) + std::lround(u * n);
}

Measures Measure(const CorrugationGrid &grid, int stride,
                 std::vector<Matrix> *derivatives) {
  const int n = grid.intervals, m = n / stride;
  SurfaceEvaluator sample = [&](double u, double v) {
    return grid.points[Index(u, v, n)];
  };
  Measures result;
  for (int j = 0; j <= m; ++j) {
    for (int i = 0; i <= m; ++i) {
      Matrix J = NumericalJacobean(sample, i, j, m, m);
      if (derivatives)
        derivatives->push_back(J);
      Eigen::Matrix2d D = Eigen::Matrix2d::Identity() - PullbackMetric(J);
      double mid = 0.5 * D.trace();
      double gap = std::hypot(0.5 * (D(0, 0) - D(1, 1)), D(0, 1));
      if (!D.allFinite())
        throw std::runtime_error("Non-finite metric");
      result.minimum = std::min(result.minimum, mid - gap);
      result.maximum = std::max(result.maximum, mid + gap);
      result.score += D.diagonal();
    }
  }
  return result;
}
} // namespace

std::vector<CorrugationGrid> AutomaticCorrugations(int n, int max_steps,
                                                   double tolerance) {
  if (n < 32 || n % 2 || max_steps < 0 || !(tolerance > 0))
    throw std::invalid_argument(
        "Expected an even grid >= 32 and positive tolerance");
  Mobius mobius;
  std::vector<CorrugationGrid> stages;
  CorrugationGrid initial{n, {}, 0, "Initial"};
  for (int j = 0; j <= n; ++j)
    for (int i = 0; i <= n; ++i)
      initial.points.push_back(mobius.Evaluate(double(i) / n, double(j) / n));
  stages.push_back(std::move(initial));
  for (int step = 0;; ++step) {
    auto &current = stages.back();
    std::vector<Matrix> derivatives;
    Measures before = Measure(current, 1, &derivatives);
    current.defect = before.maximum;
    if (step == max_steps || before.maximum <= tolerance)
      break;
    if (!(before.minimum > 0))
      throw std::runtime_error("Input is not short on the grid");
    SurfaceEvaluator evaluate = [&](double u, double v) {
      return current.points[Index(u, v, n)];
    };
    JacobeanEvaluator jacobean = [&](double u, double v) -> Matrix {
      if (step == 0)
        return mobius.Jacobean(u, v);
      return derivatives[Index(u, v, n)];
    };
    bool accepted = false;
    for (int trial = 0; trial < 2 && !accepted; ++trial) {
      bool transverse = (before.score.x() >= before.score.y()) != bool(trial);
      for (double fraction : {0.5, 0.25, 0.125, 0.0625}) {
        if (accepted)
          break;
        for (int N = 2; (N + (transverse ? 0.0 : 0.5)) * 12 <= n; N *= 2) {
          // A half turn changes the sign of odd (normal) harmonics only.
          const double scale = 1.0 + 0.5 / N;
          auto phase = [=](double u, double v) -> CorrugationPhase {
            if (transverse)
              return {u - 0.5, Eigen::Vector2d::UnitX()};
            return {scale * v, Eigen::Vector2d(0, scale)};
          };
          auto surface =
              BuildCorrugation(evaluate, jacobean, phase, fraction, N);
          CorrugationGrid next{n,
                               {},
                               0,
                               std::string(transverse ? "u N=" : "v N=") +
                                   std::to_string(N) +
                                   (transverse ? "" : "+1/2") +
                                   " fraction=" + std::to_string(fraction)};
          next.points.reserve(current.points.size());
          for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i)
              next.points.push_back(surface(double(i) / n, double(j) / n));
          bool seam = true;
          for (int i = 0; i <= n; ++i)
            seam &= (next.points[size_t(n) * (n + 1) + i] - next.points[n - i])
                        .norm() < 1e-10;
          Measures fine = Measure(next, 1, nullptr),
                   coarse = Measure(next, 2, nullptr);
          double uncertainty =
              std::max({1e-6, std::abs(fine.maximum - coarse.maximum),
                        std::abs(fine.minimum - coarse.minimum)});
          if (seam && fine.minimum > uncertainty &&
              fine.maximum + uncertainty < before.maximum) {
            next.defect = fine.maximum;
            std::cout << "Step " << step + 1 << " " << next.label << " : "
                      << before.maximum << " -> " << next.defect << std::endl;
            stages.push_back(std::move(next));
            accepted = true;
            break;
          }
        }
      }
    }
    if (!accepted) {
      std::cout << "No resolved improving step on this grid.\n";
      break;
    }
  }
  return stages;
}
