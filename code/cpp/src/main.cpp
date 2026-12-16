#include "configuration.h"
#include "stage.h"

#include <iomanip>
#include <iostream>

int main() {
  StageParameters parameters;
  parameters.rho = configuration::rho;
  parameters.frequencies = configuration::frequencies;
  parameters.phase_s = configuration::phase_s;
  parameters.mobius_width = configuration::mobius_width;
  parameters.mobius_radius = configuration::mobius_radius;

  const auto result = ApplyInitialStage(configuration::intervals, parameters);
  std::cout << "Intervals: " << result.intervals << ", rho = " << parameters.rho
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
}
