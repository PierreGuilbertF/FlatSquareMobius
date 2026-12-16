#include "configuration.h"
#include "mobius.h"
#include "stage_gpu_core.h"
#include "stage_jet.h"
#include "stage_point.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

// Checks the pointwise jet stage:
//  1. the jet of the initial band against the analytic Mobius map;
//  2. exact Jacobeans against central differences of the jet positions;
//  3. the seam conditions (positions, d/du flips sign, d/dv preserved);
//  4. the GPU statistics against the grid stage on the same points
//     (low frequencies, so the stencil error is negligible);
//  5. GPU sampled vertices against the host evaluation.
// Returns 77 (CTest "skipped") when no CUDA device is available.
namespace {

int status = 0;

void Expect(bool condition, const char *what, double value) {
  std::cout << (condition ? "ok   " : "FAIL ") << what << ": " << value << '\n';
  if (!condition)
    status = 1;
}

} // namespace

int main() {
  JetStageParameters parameters;
  parameters.rho = configuration::rho;
  parameters.frequencies = {2.0, 4.0, 8.0, 16.5};
  parameters.device = configuration::cuda_device;
  const stage_point::Parameters P{parameters.rho,
                                  {2.0, 4.0, 8.0, 16.5},
                                  parameters.phase_s,
                                  parameters.mobius_width,
                                  parameters.mobius_radius};

  const ::Mobius mobius(parameters.mobius_width, parameters.mobius_radius);
  double band = 0.0;
  for (double u : {0.0, 0.13, 0.5, 0.91, 1.0})
    for (double v : {0.0, 0.21, 0.5, 0.77, 1.0}) {
      jet::Jet<5> X[3];
      stage_point::MobiusJet<5>(P, u, v, X);
      const auto p = mobius.Evaluate(u, v);
      const auto J = mobius.Jacobean(u, v);
      for (int c = 0; c < 3; ++c)
        band = std::max({band, std::abs(X[c].c[0] - p[c]), std::abs(X[c].c[1] - J(c, 0)),
                         std::abs(X[c].c[2] - J(c, 1))});
    }
  Expect(band < 1e-14, "initial band jet vs Mobius", band);

  const double h = 4e-6;
  // Second set: full correction with a margin, psi_3 applied first.
  stage_point::Parameters Q = P;
  Q.rho = 1.0;
  Q.margin = 0.04;
  Q.s = 0.1;
  Q.width = 0.12;
  Q.radius = 0.08;
  const int order[4] = {3, 0, 1, 2};
  const double frequency[4] = {4.5, 8.0, 16.0, 32.0};
  for (int k = 0; k < 4; ++k) {
    Q.order[k] = order[k];
    Q.frequency[k] = frequency[k];
  }

  // Central differences with steps h and h / 2, Richardson-extrapolated
  // (fourth order: the profile harmonics make the second-order error large).
  double jacobean = 0.0;
  for (const auto &R : {P, Q})
  for (double u : {0.13, 0.5, 0.91})
    for (double v : {0.21, 0.5, 0.77}) {
      stage_point::PointSample c, up[2], um[2], vp[2], vm[2];
      bool ok = stage_point::EvaluatePoint(R, u, v, c);
      for (int i = 0; i < 2; ++i) {
        const double step = h / (1 << i);
        ok = ok && stage_point::EvaluatePoint(R, u + step, v, up[i]) &&
             stage_point::EvaluatePoint(R, u - step, v, um[i]) &&
             stage_point::EvaluatePoint(R, u, v + step, vp[i]) &&
             stage_point::EvaluatePoint(R, u, v - step, vm[i]);
      }
      if (!ok) {
        std::cerr << "Host evaluation failed\n";
        return 1;
      }
      for (int s = 0; s < 5; ++s)
        for (int k = 0; k < 3; ++k) {
          double fu[2], fv[2];
          for (int i = 0; i < 2; ++i) {
            const double step = h / (1 << i);
            fu[i] = (up[i].surface[s].position[k] - um[i].surface[s].position[k]) / (2 * step);
            fv[i] = (vp[i].surface[s].position[k] - vm[i].surface[s].position[k]) / (2 * step);
          }
          jacobean = std::max({jacobean, std::abs((4 * fu[1] - fu[0]) / 3 - c.surface[s].ju[k]),
                               std::abs((4 * fv[1] - fv[0]) / 3 - c.surface[s].jv[k])});
        }
    }
  Expect(jacobean < 1e-8, "exact Jacobean vs extrapolated central differences", jacobean);

  double seam = 0.0;
  for (const auto &R : {P, Q})
  for (double u : {0.0, 0.17, 0.5, 0.83, 1.0}) {
    stage_point::PointSample a, b;
    if (!stage_point::EvaluatePoint(R, u, 1.0, a) ||
        !stage_point::EvaluatePoint(R, 1.0 - u, 0.0, b)) {
      std::cerr << "Host evaluation failed on the seam\n";
      return 1;
    }
    for (int s = 0; s < 5; ++s)
      for (int k = 0; k < 3; ++k)
        seam = std::max({seam, std::abs(a.surface[s].position[k] - b.surface[s].position[k]),
                         std::abs(a.surface[s].ju[k] + b.surface[s].ju[k]),
                         std::abs(a.surface[s].jv[k] - b.surface[s].jv[k])});
  }
  Expect(seam < 1e-13, "host seam (position and derivatives)", seam);

  constexpr int n = 2048;
  JetStageStats jets;
  GpuStageResult grid;
  try {
    jets = MeasureStageJet(parameters, JetSampling::Grid(n, n));
    GpuStageParameters grid_parameters;
    grid_parameters.rho = parameters.rho;
    grid_parameters.frequencies = parameters.frequencies;
    grid_parameters.device = parameters.device;
    grid_parameters.download_all = false;
    grid = RunInitialStageGpu(n, grid_parameters);
  } catch (const std::runtime_error &error) {
    std::cerr << "CUDA unavailable: " << error.what() << '\n';
    return 77;
  }
  double statistics = 0.0, gpu_seam = 0.0;
  for (int s = 0; s < 5; ++s) {
    const auto &a = grid.surfaces[s];
    const auto &b = jets.surfaces[s];
    statistics = std::max({statistics, std::abs(a.defect_norm - b.defect_norm),
                           std::abs(a.minimum_defect - b.minimum_defect),
                           std::abs(a.minimum_metric - b.minimum_metric),
                           std::abs(a.target_error - b.target_error)});
    gpu_seam = std::max({gpu_seam, b.seam_error, b.seam_derivative_error});
  }
  Expect(statistics < 1e-6, "GPU jets vs grid stage statistics (n = 2048)", statistics);
  Expect(gpu_seam < 1e-13, "GPU seam (position and derivatives)", gpu_seam);

  constexpr int nu = 16, nv = 48;
  const auto meshes = SampleStageJet(parameters, nu, nv);
  double vertices = 0.0;
  for (int j = 0; j <= nv; j += 7)
    for (int i = 0; i <= nu; i += 3) {
      stage_point::PointSample sample;
      stage_point::EvaluatePoint(P, double(i) / nu, double(j) / nv, sample);
      for (int s = 0; s < 5; ++s)
        for (int c = 0; c < 3; ++c)
          vertices = std::max(vertices, std::abs(double(meshes[s].position[(j * (nu + 1) + i) * 3 + c]) -
                                                 sample.surface[s].position[c]));
    }
  Expect(vertices < 1e-6, "GPU sampled vertices vs host (float)", vertices);

  JetStageParameters invalid = parameters;
  invalid.frequencies[3] = 16.0;
  try {
    MeasureStageJet(invalid, JetSampling::Grid(8, 8));
    std::cerr << "FAIL expected std::invalid_argument\n";
    status = 1;
  } catch (const std::invalid_argument &) {
  }
  return status;
}
