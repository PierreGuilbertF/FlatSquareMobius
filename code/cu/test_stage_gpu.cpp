#include "configuration.h"
#include "stage_gpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
double RelativeDifference(double a, double b) {
  return std::abs(a - b) / std::max({std::abs(a), std::abs(b), 1e-300});
}
} // namespace

// Compares the GPU stage with the CPU reference on the same parameters.
// Returns 77 (CTest "skipped") when no CUDA device is available.
int main() {
  constexpr int n = 256;
  const int device = configuration::cuda_device;
  const StageParameters parameters;

  const auto cpu_start = std::chrono::steady_clock::now();
  const auto cpu = ApplyInitialStage(n, parameters);
  const double cpu_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - cpu_start).count();

  CorrugationStage gpu;
  GpuTiming timing;
  try {
    gpu = ApplyInitialStageGpu(n, parameters, device, true, &timing);
  } catch (const std::runtime_error &error) {
    std::cerr << "CUDA unavailable: " << error.what() << '\n';
    return 77;
  }

  int status = 0;
  std::cout << "device: " << timing.device_name << ", n = " << n << ", CPU " << cpu_ms
            << " ms, GPU compute " << timing.compute_ms << " ms\n"
            << "surface\tmax |dX|\trel ||D||\trel min D\trel min G\trel target\tseam GPU\n";
  for (size_t j = 0; j < cpu.surfaces.size(); ++j) {
    const auto &a = cpu.surfaces[j];
    const auto &b = gpu.surfaces[j];
    if (a.points.size() != b.points.size()) {
      std::cerr << "Size mismatch on surface " << j << '\n';
      return 1;
    }
    double position_error = 0.0;
    for (size_t i = 0; i < a.points.size(); ++i)
      position_error = std::max(position_error, (a.points[i] - b.points[i]).norm());
    const double defect = RelativeDifference(a.defect_norm, b.defect_norm);
    const double minimum_defect = RelativeDifference(a.minimum_defect, b.minimum_defect);
    const double minimum_metric = RelativeDifference(a.minimum_metric, b.minimum_metric);
    const double target = std::abs(a.target_error - b.target_error);
    std::cout << j << '\t' << position_error << '\t' << defect << '\t' << minimum_defect
              << '\t' << minimum_metric << '\t' << target << '\t' << b.seam_error << '\n';
    // Position agreement is limited by FMA contraction and libm differences,
    // amplified by the stencil (factor n / 12) in the metrics.
    if (!(position_error < 1e-10 && defect < 1e-6 && minimum_defect < 1e-6 &&
          minimum_metric < 1e-6 && target < 1e-6 && b.seam_error < 1e-12)) {
      std::cerr << "GPU/CPU mismatch on surface " << j << '\n';
      status = 1;
    }
  }

  // Invalid input is rejected like on the CPU.
  StageParameters invalid = parameters;
  invalid.frequencies[3] = 100.0;
  try {
    ApplyInitialStageGpu(8, invalid, device);
    std::cerr << "Expected std::invalid_argument\n";
    status = 1;
  } catch (const std::invalid_argument &) {
  }
  return status;
}
