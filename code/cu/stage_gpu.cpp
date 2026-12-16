#include "stage_gpu.h"

CorrugationStage ApplyInitialStageGpu(int intervals, const StageParameters &parameters,
                                      int device, bool download_all, GpuTiming *timing) {
  GpuStageParameters gpu;
  gpu.rho = parameters.rho;
  gpu.frequencies = parameters.frequencies;
  gpu.phase_s = parameters.phase_s;
  gpu.mobius_width = parameters.mobius_width;
  gpu.mobius_radius = parameters.mobius_radius;
  gpu.device = device;
  gpu.download_all = download_all;
  const GpuStageResult result = RunInitialStageGpu(intervals, gpu);

  CorrugationStage stage{result.intervals, {}};
  for (size_t j = 0; j < stage.surfaces.size(); ++j) {
    const GpuSurface &source = result.surfaces[j];
    StageSurface &surface = stage.surfaces[j];
    surface.points.resize(source.xyz.size() / 3);
    for (size_t i = 0; i < surface.points.size(); ++i)
      surface.points[i] = Eigen::Vector3d(source.xyz[3 * i], source.xyz[3 * i + 1],
                                          source.xyz[3 * i + 2]);
    surface.defect_norm = source.defect_norm;
    surface.minimum_defect = source.minimum_defect;
    surface.minimum_metric = source.minimum_metric;
    surface.seam_error = source.seam_error;
    surface.target_error = source.target_error;
  }
  if (timing)
    *timing = result.timing;
  return stage;
}
