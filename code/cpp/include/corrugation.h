#pragma once

#include "phase.h"
#include <Eigen/Core>
#include <functional>

using SurfaceEvaluator = std::function<Eigen::Vector3d(double, double)>;
using JacobeanEvaluator = std::function<Eigen::Matrix<double, 3, 2>(double, double)>;

// Apply one corrugation with a prescribed amplitude and frequency.
// For EvaluatePhase(3, ...), use a positive half-integer frequency.
Eigen::Vector3d EvaluateCorrugation(
    const Eigen::Vector3d &position,
    const Eigen::Matrix<double, 3, 2> &jacobean,
    const CorrugationPhase &phase, double amplitude, double frequency);

// Build the evaluator for one corrugation of a strictly short surface.
// Compute the local defect I - J.transpose() * J from the current Jacobean.
// The phase and frame must give a displacement compatible with the Mobius seam.
// Use a nonzero phase gradient, a fraction in (0, 1) and a positive frequency.
SurfaceEvaluator BuildCorrugation(
    SurfaceEvaluator evaluate, JacobeanEvaluator jacobean,
    std::function<CorrugationPhase(double, double)> phase,
    double fraction, int frequency);
