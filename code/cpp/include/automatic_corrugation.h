#pragma once

#include <Eigen/Core>
#include <string>
#include <vector>

struct CorrugationGrid {
  int intervals;
  std::vector<Eigen::Vector3d> points;
  double defect;
  std::string label;
};

// Uniform unit-square grid, including both copies of the seam, u index first.
std::vector<CorrugationGrid> AutomaticCorrugations(int intervals, int max_steps,
                                                   double tolerance);
