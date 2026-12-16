#pragma once

// CUDA implementation of one corrugation stage on the initial Mobius band.
// This header is deliberately free of Eigen so it can be included by nvcc and
// by any host compiler. See stage_gpu.h for the Eigen-based convenience API.

#include <array>
#include <string>
#include <vector>

struct GpuStageParameters {
  double rho = 1.0 / 400.0;
  std::array<double, 4> frequencies = {1.0, 4.0, 16.0, 100.5};
  double phase_s = 0.25;
  double mobius_width = 0.1;
  double mobius_radius = 0.1;
  // CUDA device ordinal.
  int device = 0;
  // Download the three intermediate surfaces as well as the initial and final
  // ones. When false, only surfaces[0] and surfaces[4] carry points.
  bool download_all = true;
};

struct GpuSurface {
  // Interleaved x, y, z; both copies of the seam are included, u fastest.
  std::vector<double> xyz;
  double defect_norm = 0.0;
  double minimum_defect = 1.0;
  double minimum_metric = 1.0;
  double seam_error = 0.0;
  double target_error = 0.0;
};

struct GpuTiming {
  // Wall time of all kernels, including the small reductions copied back to
  // the host (excludes allocation and surface downloads).
  double compute_ms = 0.0;
  // Wall time of the whole call.
  double total_ms = 0.0;
  std::string device_name;
};

struct GpuStageResult {
  int intervals = 0;
  std::array<GpuSurface, 5> surfaces;
  GpuTiming timing;
};

// Mirrors ApplyInitialStage. Throws std::invalid_argument for invalid input,
// std::domain_error when the stage leaves the admissible region (same checks
// as the CPU code) and std::runtime_error on CUDA failures.
GpuStageResult RunInitialStageGpu(int intervals, const GpuStageParameters &parameters);
