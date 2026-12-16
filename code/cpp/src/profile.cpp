#include "profile.h"

#include <cmath>
#include <math.h>
#include <numbers>
#include <stdexcept>

double ComputeAngularAmplitude(double amplitude, double gradient_norm) {
  if (!std::isfinite(amplitude) || amplitude < 0.0 ||
      !std::isfinite(gradient_norm) || gradient_norm <= 0.0)
    throw std::invalid_argument("Expected a nonnegative amplitude and a positive gradient norm");

  const double x = amplitude * gradient_norm;
  if (x == 0.0)
    return 0.0;

  // Invert J0 on its decreasing branch up to the first zero.
  const double scale = std::hypot(1.0, x);
  const double mean = 1.0 / scale;
  double low = 0.0;
  double high = 2.404825557695773;

  // For small x, compare (1 - J0(angle)) / x^2 to avoid cancellation.
  const bool small = x < 0.01;
  if (small)
    high = 2.0 * x;

  for (int i = 0; i < 54; ++i) {
    const double mid = (low + high) * 0.5;
    bool increase;
    if (small) {
      const double z = mid * mid / 4.0;
      const double ratio = mid / x;
      const double deficit = ratio * ratio / 4.0 *
          (1.0 - z / 4.0 + z * z / 36.0 - z * z * z / 576.0);
      increase = deficit < mean / (scale + 1.0);
    } else {
      increase = ::j0(mid) > mean;
    }
    if (increase)
      low = mid;
    else
      high = mid;
  }
  return (low + high) * 0.5;
}

CorrugationProfile::CorrugationProfile(double amplitude, double gradient_norm)
    : angle_(ComputeAngularAmplitude(amplitude, gradient_norm)),
      radius_(std::hypot(amplitude, 1.0 / gradient_norm)),
      // Rationalized form of radius - 1 / gradient_norm.
      offset_(amplitude * (amplitude / radius_) /
              (1.0 + (1.0 / gradient_norm) / radius_)) {}

Eigen::Vector2d CorrugationProfile::EvaluateProfileDerivative(double t) const {
  const double theta = angle_ * std::cos(2.0 * std::numbers::pi * std::remainder(t, 1.0));
  const double half_sine = std::sin(theta / 2.0);
  return {offset_ - radius_ * (2.0 * half_sine * half_sine),
          radius_ * std::sin(theta)};
}

Eigen::Vector2d CorrugationProfile::EvaluateProfile(double t) const {
  // Integrated Fourier series of exp(i * angle * cos(2*pi*t)), without its mean.
  // For angle <= 2.405 the omitted harmonics above 24 are below double precision.
  Eigen::Vector2d primitive = Eigen::Vector2d::Zero();
  const double phase = 2.0 * std::numbers::pi * std::remainder(t, 1.0);
  for (int k = 1; k <= 24; ++k) {
    const double sign = (k / 2) % 2 == 0 ? 1.0 : -1.0;
    primitive[k % 2] += sign * ::jn(k, angle_) * std::sin(k * phase) /
                         (std::numbers::pi * k);
  }
  return radius_ * primitive;
}
