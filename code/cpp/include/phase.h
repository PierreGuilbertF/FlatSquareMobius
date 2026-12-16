#pragma once

#include <Eigen/Core>

// Default slope s of the three oblique phases.
inline constexpr double kDefaultPhaseSlope = 0.25;

struct CorrugationPhase {
  double value;
  Eigen::Vector2d gradient;
};

// Coordinates follow Mobius::Jacobean: u across the strip, v along the loop.
// These correspond to (v, u) in the manuscript.
CorrugationPhase EvaluatePhase(int j, double u, double v,
                               double s = kDefaultPhaseSlope);

// Decompose a symmetric defect in the four phase gradients (Eq. 20).
// Weights are signed outside the admissible cone.
Eigen::Vector4d ComputeWeights(const Eigen::Matrix2d &defect, double u, double v,
                               double s = kDefaultPhaseSlope);
