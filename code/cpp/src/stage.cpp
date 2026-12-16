#include "stage.h"
#include "differential.h"
#include "geometry.h"
#include "mobius.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
using Jacobean = Eigen::Matrix<double, 3, 2>;

double HalfSpectralGap(const Eigen::Matrix2d &matrix) {
  return std::hypot(0.5 * (matrix(0, 0) - matrix(1, 1)), matrix(0, 1));
}

void Measure(StageSurface &surface, const Eigen::Matrix2d &metric,
             const Eigen::Matrix2d &target) {
  if (!metric.allFinite())
    throw std::domain_error("Non-finite stage metric");
  const double mid = 0.5 * metric.trace();
  const double gap = HalfSpectralGap(metric);
  surface.minimum_metric = std::min(surface.minimum_metric, mid - gap);
  surface.minimum_defect = std::min(surface.minimum_defect, 1.0 - mid - gap);
  surface.defect_norm = std::max(surface.defect_norm, std::abs(1.0 - mid) + gap);
  const Eigen::Matrix2d error = metric - target;
  surface.target_error = std::max(surface.target_error,
                                  std::abs(0.5 * error.trace()) + HalfSpectralGap(error));
}

void MeasureSeam(StageSurface &surface, int n) {
  const size_t last = size_t(n) * (n + 1);
  for (int col = 0; col <= n; ++col) {
    const auto difference = surface.points[last + col] - surface.points[n - col];
    surface.seam_error = std::max(surface.seam_error, difference.norm());
  }
}
} // namespace

CorrugationStage ApplyStage(int n, const StageParameters &parameters,
                            const SurfaceEvaluator &evaluate,
                            const JacobeanEvaluator &jacobean) {
  if (n < 4 || !evaluate || !jacobean ||
      !(parameters.rho > 0.0 && parameters.rho < 1.0) ||
      !(std::isfinite(parameters.phase_s) && parameters.phase_s > 0.0))
    throw std::invalid_argument("Invalid stage input");
  for (double frequency : parameters.frequencies)
    if (!std::isfinite(frequency) || frequency <= 0.0)
      throw std::invalid_argument("Expected positive finite frequencies");
  if (std::fmod(parameters.frequencies[3], 1.0) != 0.5)
    throw std::invalid_argument("Phase 3 requires a half-integer frequency");

  const size_t side = size_t(n) + 1;
  const size_t count = side * side;
  CorrugationStage stage{n, {}};
  std::vector<Jacobean> derivatives(count);
  std::vector<Eigen::Vector4d> amplitudes(count);
  std::vector<Eigen::Matrix2d> targets(count);
  auto &initial = stage.surfaces[0];
  initial.points.resize(count);

  // Freeze all four amplitudes before changing the immersion.
  for (int row = 0; row <= n; ++row) {
    for (int col = 0; col <= n; ++col) {
      const size_t index = row * side + col;
      const double u = double(col) / n, v = double(row) / n;
      initial.points[index] = evaluate(u, v);
      derivatives[index] = jacobean(u, v);
      targets[index] = PullbackMetric(derivatives[index]);
      Measure(initial, targets[index], targets[index]);
      const auto weights = ComputeWeights(Eigen::Matrix2d::Identity() - targets[index], u, v,
                                        parameters.phase_s);
      if (!initial.points[index].allFinite() || !(weights.array() > 0.0).all())
        throw std::domain_error("Expected finite positions and positive phase weights");
      amplitudes[index] = (parameters.rho * weights.array()).sqrt();
    }
  }
  MeasureSeam(initial, n);
  if (initial.minimum_metric <= 0.0 || initial.minimum_defect <= 0.0)
    throw std::domain_error("Expected a strictly short immersion");

  for (int j = 0; j < 4; ++j) {
    const auto &current = stage.surfaces[j];
    auto &next = stage.surfaces[j + 1];
    next.points.resize(count);
    for (int row = 0; row <= n; ++row) {
      for (int col = 0; col <= n; ++col) {
        const size_t index = row * side + col;
        const auto phase = EvaluatePhase(j, double(col) / n, double(row) / n, parameters.phase_s);
        const double a = amplitudes[index][j];
        next.points[index] = EvaluateCorrugation(current.points[index], derivatives[index],
                                                phase, a, parameters.frequencies[j]);
        targets[index] += a * a * phase.gradient * phase.gradient.transpose();
      }
    }

    // Differentiate only once the entire corrected grid is available.
    const SurfaceEvaluator sample = [&](double u, double v) {
      return next.points[std::lround(v * n) * side + std::lround(u * n)];
    };
    for (int row = 0; row <= n; ++row) {
      for (int col = 0; col <= n; ++col) {
        const size_t index = row * side + col;
        derivatives[index] = NumericalJacobean(sample, col, row, n, n);
        Measure(next, PullbackMetric(derivatives[index]), targets[index]);
      }
    }
    MeasureSeam(next, n);
  }
  return stage;
}

CorrugationStage ApplyInitialStage(int intervals, const StageParameters &parameters) {
  const Mobius mobius(parameters.mobius_width, parameters.mobius_radius);
  return ApplyStage(intervals, parameters,
                    [&](double u, double v) { return mobius.Evaluate(u, v); },
                    [&](double u, double v) { return mobius.Jacobean(u, v); });
}
