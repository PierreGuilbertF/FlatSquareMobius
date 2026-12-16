#include "corrugation.h"
#include "geometry.h"
#include "profile.h"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <cmath>
#include <stdexcept>
#include <utility>

Eigen::Vector3d EvaluateCorrugation(
    const Eigen::Vector3d &position,
    const Eigen::Matrix<double, 3, 2> &jacobean,
    const CorrugationPhase &phase, double amplitude, double frequency) {
  if (!std::isfinite(frequency) || frequency <= 0.0)
    throw std::invalid_argument("Expected a positive finite frequency");

  const double t = frequency * phase.value;
  const Eigen::Matrix2d g = PullbackMetric(jacobean);
  const Eigen::LLT<Eigen::Matrix2d> metric(g);
  if (!g.allFinite() || metric.info() != Eigen::Success ||
      !std::isfinite(t) || !phase.gradient.allFinite() || phase.gradient.isZero(0.0))
    throw std::domain_error("Expected an immersion and a regular phase");

  // Push the Riemannian gradient forward and normalize it.
  const Eigen::Vector2d dual = metric.solve(phase.gradient);
  const double gradient_norm = std::sqrt(phase.gradient.dot(dual));
  const Eigen::Vector3d tangent = (jacobean * dual) / gradient_norm;
  const Eigen::Vector3d normal = jacobean.col(0).cross(jacobean.col(1)).normalized();

  const CorrugationProfile profile(amplitude, gradient_norm);
  const auto displacement = profile.EvaluateProfile(t);
  return position + (displacement.x() * tangent + displacement.y() * normal) / frequency;
}

SurfaceEvaluator BuildCorrugation(
    SurfaceEvaluator evaluate, JacobeanEvaluator jacobean,
    std::function<CorrugationPhase(double, double)> phase,
    double fraction, int frequency) {
  if (!evaluate || !jacobean || !phase || !(fraction > 0.0 && fraction < 1.0) ||
      frequency <= 0) {
    throw std::invalid_argument("Invalid corrugation parameters");
  }
  return [evaluate = std::move(evaluate), jacobean = std::move(jacobean),
          phase = std::move(phase), fraction, frequency](double u, double v)
             -> Eigen::Vector3d {
    const auto J = jacobean(u, v);
    const auto p = phase(u, v);
    const Eigen::Matrix2d defect = Eigen::Matrix2d::Identity() - PullbackMetric(J);
    const Eigen::LLT<Eigen::Matrix2d> factor(defect);
    if (!defect.allFinite() || factor.info() != Eigen::Success)
      throw std::domain_error("Expected a strictly short surface");

    const double amplitude = std::sqrt(fraction / p.gradient.dot(factor.solve(p.gradient)));
    return EvaluateCorrugation(evaluate(u, v), J, p, amplitude, frequency);
  };
}
