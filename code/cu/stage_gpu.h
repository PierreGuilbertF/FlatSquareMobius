#pragma once

#include "stage.h"
#include "stage_gpu_core.h"

// Same result type as ApplyInitialStage, computed on the GPU.
// `device` is the CUDA device ordinal. With download_all == false only the
// initial and final surfaces carry points. `timing` is optional.
CorrugationStage ApplyInitialStageGpu(int intervals, const StageParameters &parameters,
                                      int device, bool download_all = true,
                                      GpuTiming *timing = nullptr);
