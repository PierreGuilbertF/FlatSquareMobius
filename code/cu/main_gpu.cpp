#include "configuration.h"
#include "stage_gpu.h"

#include <iomanip>
#include <iostream>

// GPU counterpart of cpp/src/main.cpp: same hyperparameters, same table.
int main() {
  StageParameters parameters;
  parameters.rho = configuration::rho;
  parameters.frequencies = configuration::frequencies;
  parameters.phase_s = configuration::phase_s;
  parameters.mobius_width = configuration::mobius_width;
  parameters.mobius_radius = configuration::mobius_radius;

  try {
    GpuTiming timing;
    const auto result = ApplyInitialStageGpu(configuration::intervals, parameters,
                                             configuration::cuda_device,
                                             /*download_all=*/false, &timing);
    std::cout << "Device " << configuration::cuda_device << ": " << timing.device_name
              << "\nIntervals: " << result.intervals << ", rho = " << parameters.rho
              << ", s = " << parameters.phase_s << ", L = " << parameters.mobius_width
              << ", R = " << parameters.mobius_radius
              << "\nStep\tN\t||D||_inf\tmin eig(D)\tmin eig(G)\ttarget error\tseam error\n";
    for (size_t j = 0; j < result.surfaces.size(); ++j) {
      const auto &surface = result.surfaces[j];
      std::cout << j << '\t';
      if (j == 0)
        std::cout << "-";
      else
        std::cout << parameters.frequencies[j - 1];
      std::cout << std::setprecision(8) << '\t' << surface.defect_norm << '\t'
                << surface.minimum_defect << '\t' << surface.minimum_metric << '\t'
                << surface.target_error << '\t' << surface.seam_error << '\n';
    }
    std::cout << std::fixed << std::setprecision(2) << "GPU compute: " << timing.compute_ms
              << " ms, total with transfers: " << timing.total_ms << " ms\n";
  } catch (const std::exception &error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
