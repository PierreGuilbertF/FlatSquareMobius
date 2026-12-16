#pragma once

#include <Eigen/Core>

// gradient_norm is the norm of the phase gradient in the induced metric.
double ComputeAngularAmplitude(double amplitude, double gradient_norm);

class CorrugationProfile {
public:
  CorrugationProfile(double amplitude, double gradient_norm);

  // Tangential and normal components in the moving frame.
  Eigen::Vector2d EvaluateProfileDerivative(double t) const;
  Eigen::Vector2d EvaluateProfile(double t) const;

private:
  double angle_;
  double radius_;
  double offset_;
};
