#pragma once

// GPU evaluation of one stage with exact pointwise derivatives (stage_point.h).
// Unlike the grid implementation, there is no stencil: the frequencies are not
// limited by a grid resolution and the metric is exact at every sample.
// Eigen-free so it can be included by nvcc and any host compiler.

#include <array>
#include <string>
#include <vector>

struct JetStageParameters {
  double rho = 1.0 / 400.0; // 0 < rho <= 1 (rho = 1 requires margin > 0)
  // Frequency of the k-th wave applied; the wave carrying psi_3 needs a
  // half-integer frequency.
  std::array<double, 4> frequencies = {1.0, 4.0, 16.0, 100.5};
  // Phase applied as the k-th wave (a permutation of 0..3).
  std::array<int, 4> order = {0, 1, 2, 3};
  // The stage adds rho * (D_0 - margin * I): margin > 0 keeps an isotropic
  // part of the defect for the next stage.
  double margin = 0.0;
  double phase_s = 0.25;
  double mobius_width = 0.1;
  double mobius_radius = 0.1;
  int device = 0;
};

// Statistics over the samples, same definitions as StageSurface (stage.h).
struct JetSurfaceStats {
  double defect_norm = 0.0;     // max ||I - G||
  double mean_defect = 0.0;     // mean ||I - G|| over the samples
  double minimum_defect = 1.0;  // min eigenvalue of I - G
  double minimum_metric = 1.0;  // min eigenvalue of G
  double target_error = 0.0;    // max ||G - prescribed metric||
  double seam_error = 0.0;      // max |phi(u, 1) - phi(1 - u, 0)|
  double seam_derivative_error = 0.0; // same for d/du (sign flip) and d/dv
  double worst_u = 0.0, worst_v = 0.0; // sample reaching defect_norm
};

// Sample points: a regular grid over a window of the unit square, or the
// first `count` points of the R2 low-discrepancy sequence over the whole
// square (to estimate the supremum when the frequencies are too high for a
// grid resolving every period).
struct JetSampling {
  enum class Kind { Grid, Sequence };
  Kind kind = Kind::Grid;
  int samples_u = 512, samples_v = 512; // grid intervals
  double u0 = 0.0, u1 = 1.0, v0 = 0.0, v1 = 1.0;
  size_t count = 0;   // sequence length
  int seam_samples = 4096;

  static JetSampling Grid(int samples_u, int samples_v) {
    JetSampling s;
    s.samples_u = samples_u;
    s.samples_v = samples_v;
    s.seam_samples = samples_u;
    return s;
  }
  static JetSampling Window(int samples_u, int samples_v, double u0, double u1, double v0,
                            double v1) {
    JetSampling s = Grid(samples_u, samples_v);
    s.u0 = u0;
    s.u1 = u1;
    s.v0 = v0;
    s.v1 = v1;
    return s;
  }
  static JetSampling Sequence(size_t count) {
    JetSampling s;
    s.kind = Kind::Sequence;
    s.count = count;
    return s;
  }
};

struct JetStageStats {
  std::array<JetSurfaceStats, 5> surfaces;
  size_t samples = 0;
  double milliseconds = 0.0;
  std::string device_name;
};

// Evaluates the stage at the sample points and at seam_samples + 1 seam pairs.
// Throws std::invalid_argument for invalid input, std::domain_error if a
// sample leaves the admissible region and std::runtime_error on CUDA errors.
JetStageStats MeasureStageJet(const JetStageParameters &parameters, const JetSampling &sampling);

// Segment (u0, v0) + t (du, dv), 0 <= t <= 1, of the parameter square (v on
// the double cover, 0 <= u <= 1); its length for the target metric is
// |(du, dv)|.
struct JetCurve {
  double u0, v0, du, dv;
};
struct JetCurveLength {
  std::array<double, 5> length{};         // length of the image by each surface
  std::array<double, 5> standard_error{}; // of the Monte Carlo estimate
};
// Lengths of the images of the curves by the five surfaces, integrating
// |J (du, dv)| by stratified Monte Carlo: `samples` strata of [0, 1] per
// curve, one uniform point in each. The integrand oscillates at the
// frequencies of the waves, which no fixed quadrature resolves at 1e10; the
// standard error is the plain Monte Carlo one, an upper estimate for
// stratified sampling.
std::vector<JetCurveLength> MeasureCurveLengths(const JetStageParameters &parameters,
                                                const std::vector<JetCurve> &curves,
                                                size_t samples);

// Positions and unit normals (exact) of the five surfaces on a
// (nu + 1) x (nv + 1) grid, u fastest, 3 floats per vertex.
struct JetSurfaceMesh {
  int nu = 0, nv = 0;
  std::vector<float> position;
  std::vector<float> normal;
};
std::array<JetSurfaceMesh, 5> SampleStageJet(const JetStageParameters &parameters, int nu, int nv);
