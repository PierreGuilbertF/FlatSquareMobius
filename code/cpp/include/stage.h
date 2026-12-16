#pragma once

#include "corrugation.h"
#include <array>
#include <vector>

struct StageParameters {
  double rho = 1.0 / 400.0;
  std::array<double, 4> frequencies = {1.0, 4.0, 16.0, 100.5};
  // Slope s of the three oblique phases.
  double phase_s = kDefaultPhaseSlope;
  // Initial Mobius band (used by ApplyInitialStage).
  double mobius_width = 0.1;
  double mobius_radius = 0.1;
};

struct StageSurface {
  // Both copies of the seam are included, u varies fastest.
  std::vector<Eigen::Vector3d> points;
  double defect_norm = 0.0;
  double minimum_defect = 1.0;
  double minimum_metric = 1.0;
  double seam_error = 0.0;
  // Maximum operator norm relative to the prescribed cumulative metric.
  double target_error = 0.0;
};

struct CorrugationStage {
  int intervals;
  // The input surface followed by the four cumulative corrections.
  std::array<StageSurface, 5> surfaces;
};

CorrugationStage ApplyStage(int intervals, const StageParameters &parameters,
                            const SurfaceEvaluator &evaluate,
                            const JacobeanEvaluator &jacobean);

CorrugationStage ApplyInitialStage(int intervals, const StageParameters &parameters);
