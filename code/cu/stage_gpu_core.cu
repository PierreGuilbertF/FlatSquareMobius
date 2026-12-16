#include "stage_gpu_core.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

// Every kernel below mirrors a function of the CPU reference:
//   Mobius::Evaluate / Jacobean   -> mobius.cpp
//   EvaluatePhase / ComputeWeights -> phase.cpp
//   ComputeAngularAmplitude / EvaluateProfile -> profile.cpp
//   EvaluateCorrugation           -> corrugation.cpp
//   NumericalJacobean             -> differential.cpp
//   Measure / MeasureSeam / ApplyStage -> stage.cpp
// Coordinates: u across the strip (fast index), v along the loop (row index).

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kBlockX = 32;
constexpr int kBlockY = 8;
constexpr int kBlockSize = kBlockX * kBlockY;
constexpr int kProfileTerms = 24;

// ---------------------------------------------------------------------------
// Error handling
// ---------------------------------------------------------------------------
void Check(cudaError_t status, const char *what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("CUDA error in ") + what + ": " +
                             cudaGetErrorString(status));
}

// Owning device array of doubles.
class Buffer {
public:
  explicit Buffer(size_t count) {
    Check(cudaMalloc(&ptr_, count * sizeof(double)), "cudaMalloc");
  }
  ~Buffer() { cudaFree(ptr_); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  double *get() const { return ptr_; }

private:
  double *ptr_ = nullptr;
};

// ---------------------------------------------------------------------------
// Small fixed-size linear algebra
// ---------------------------------------------------------------------------
struct Vec3 {
  double x, y, z;
};
__host__ __device__ inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__host__ __device__ inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__host__ __device__ inline Vec3 operator*(double s, Vec3 a) { return {s * a.x, s * a.y, s * a.z}; }
__host__ __device__ inline double Dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ inline Vec3 Cross(Vec3 a, Vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// Jacobean of a surface: columns d/du and d/dv.
struct Jac {
  Vec3 u, v;
};

// Symmetric 2x2 matrix, indices (u, v).
struct Sym2 {
  double uu, uv, vv;
};

__host__ __device__ inline Sym2 PullbackMetric(const Jac &J) {
  return {Dot(J.u, J.u), Dot(J.u, J.v), Dot(J.v, J.v)};
}

// Structure-of-arrays vector field over the grid.
struct Field3 {
  double *x, *y, *z;
};

struct StageConstants {
  int n;
  int side;
  size_t count;
  double rho;
  double s;
  double frequency[4];
  double width;
  double radius;
};

// Per-block reduction of the metric diagnostics.
struct Stats {
  double defect_norm;   // max
  double minimum_defect; // min
  double minimum_metric; // min
  double target_error;  // max
};

// 5-point stencils for the fourth-order Jacobean, shifted at the free edges.
__constant__ int kStencil[5][5] = {{-25, 48, -36, 16, -3},
                                   {-3, -10, 18, -6, 1},
                                   {1, -8, 0, 8, -1},
                                   {-1, 6, -18, 10, 3},
                                   {3, -16, 36, -48, 25}};

// ---------------------------------------------------------------------------
// Device functions
// ---------------------------------------------------------------------------
__device__ inline Vec3 Load(const Field3 &f, size_t i) { return {f.x[i], f.y[i], f.z[i]}; }
__device__ inline void Store(const Field3 &f, size_t i, Vec3 a) {
  f.x[i] = a.x;
  f.y[i] = a.y;
  f.z[i] = a.z;
}

__device__ Vec3 MobiusEvaluate(double width, double radius, double u, double v) {
  const double l = (u - 0.5) * width;
  const double theta = v * 2.0 * kPi;
  const Vec3 circle = {radius * cos(theta), radius * sin(theta), 0.0};
  const Vec3 band = l * Vec3{cos(theta / 2.0) * cos(theta), cos(theta / 2.0) * sin(theta),
                             sin(theta / 2.0)};
  return circle + band;
}

__device__ Jac MobiusJacobean(double width, double radius, double u, double v) {
  const double l = (u - 0.5) * width;
  const double theta = v * 2.0 * kPi;
  const Vec3 partial_u = {cos(theta / 2.0) * cos(theta), cos(theta / 2.0) * sin(theta),
                          sin(theta / 2.0)};
  const double a = -radius * sin(theta) -
                   l * (0.5 * sin(theta / 2.0) * cos(theta) + cos(theta / 2.0) * sin(theta));
  const double b = radius * cos(theta) +
                   l * (-0.5 * sin(theta / 2.0) * sin(theta) + cos(theta / 2.0) * cos(theta));
  const double c = 0.5 * l * cos(theta / 2.0);
  return {width * partial_u, 2.0 * kPi * Vec3{a, b, c}};
}

struct PhaseValue {
  double value;
  double gu, gv;
};

__device__ inline double PhaseAngle(int j, double v) { return kPi * v + 2.0 * kPi * j / 3.0; }

__device__ PhaseValue EvaluatePhase(int j, double u, double v, double s) {
  if (j == 3)
    return {v, 0.0, 1.0};
  const double angle = PhaseAngle(j, v);
  return {u - 0.5 + (s / kPi) * sin(angle), 1.0, s * cos(angle)};
}

// Weights of the four phase gradients for the defect I - target (Eq. 20).
__device__ void ComputeWeights(const Sym2 &target, double v, double s, double w[4]) {
  const double A = 1.0 - target.vv;
  const double B = -target.uv;
  const double C = 1.0 - target.uu;
  for (int j = 0; j < 3; ++j)
    w[j] = C / 3.0 + 2.0 * B * cos(PhaseAngle(j, v)) / (3.0 * s);
  w[3] = A - 0.5 * s * (s * C + B * cos(3.0 * kPi * v));
}

// Inverts J0(angle) = 1 / sqrt(1 + (amplitude * gradient_norm)^2) on [0, j_{0,1}].
// Same bisection as ComputeAngularAmplitude.
__device__ double AngularAmplitude(double amplitude, double gradient_norm) {
  const double x = amplitude * gradient_norm;
  if (x == 0.0)
    return 0.0;
  const double scale = hypot(1.0, x);
  const double mean = 1.0 / scale;
  double low = 0.0;
  double high = 2.404825557695773;
  const bool small = x < 0.01;
  if (small)
    high = 2.0 * x;
  for (int i = 0; i < 54; ++i) {
    const double mid = (low + high) * 0.5;
    bool increase;
    if (small) {
      const double z = mid * mid / 4.0;
      const double ratio = mid / x;
      const double deficit =
          ratio * ratio / 4.0 * (1.0 - z / 4.0 + z * z / 36.0 - z * z * z / 576.0);
      increase = deficit < mean / (scale + 1.0);
    } else {
      increase = j0(mid) > mean;
    }
    if (increase)
      low = mid;
    else
      high = mid;
  }
  return (low + high) * 0.5;
}

// J_k(alpha) for k = 0..24 and 0 <= alpha <= j_{0,1}.
// CUDA's jn() loses about 4 digits for small orders, so use Miller's backward
// recurrence normalized by J0 + 2 * sum J_2m = 1 (stable for alpha < 40).
__device__ void BesselSeries(double alpha, double J[kProfileTerms + 1]) {
  for (int k = 0; k <= kProfileTerms; ++k)
    J[k] = 0.0;
  if (alpha < 1e-8) {
    // Leading Taylor terms: relative error O(alpha^2).
    J[0] = 1.0;
    const double half = 0.5 * alpha;
    double term = 1.0;
    for (int k = 1; k <= kProfileTerms; ++k) {
      term *= half / k;
      J[k] = term;
    }
    return;
  }
  constexpr int start = 40;
  const double inverse = 2.0 / alpha;
  double upper = 0.0;   // b_{k+1}
  double current = 1e-30; // b_k
  double sum = 2.0 * current; // start is even
  for (int k = start; k >= 1; --k) {
    const double lower = k * inverse * current - upper; // b_{k-1}
    upper = current;
    current = lower;
    const int index = k - 1;
    if (index <= kProfileTerms)
      J[index] = current;
    if (index == 0)
      sum += current;
    else if (index % 2 == 0)
      sum += 2.0 * current;
    if (fabs(current) > 1e100) {
      current *= 1e-100;
      upper *= 1e-100;
      sum *= 1e-100;
      for (int i = index; i <= kProfileTerms; ++i)
        J[i] *= 1e-100;
    }
  }
  const double normalization = 1.0 / sum;
  for (int k = 0; k <= kProfileTerms; ++k)
    J[k] *= normalization;
}

__device__ inline bool Finite(double a) { return isfinite(a); }

// Pointwise EvaluateCorrugation. Returns false when the CPU code would throw.
__device__ bool Corrugate(Vec3 position, const Jac &J, const PhaseValue &phase,
                          double amplitude, double frequency, Vec3 &result) {
  const double t = frequency * phase.value;
  const Sym2 g = PullbackMetric(J);
  // LLT of a 2x2 matrix: both pivots must be positive.
  const double pivot = g.vv - g.uv * g.uv / g.uu;
  if (!(g.uu > 0.0) || !(pivot > 0.0) || !Finite(g.uu) || !Finite(g.uv) || !Finite(g.vv) ||
      !Finite(t) || !Finite(phase.gu) || !Finite(phase.gv) ||
      (phase.gu == 0.0 && phase.gv == 0.0) || !Finite(amplitude) || amplitude < 0.0)
    return false;

  // dual = g^{-1} * gradient.
  const double det = g.uu * g.vv - g.uv * g.uv;
  const double du = (g.vv * phase.gu - g.uv * phase.gv) / det;
  const double dv = (-g.uv * phase.gu + g.uu * phase.gv) / det;
  const double gradient_norm = sqrt(phase.gu * du + phase.gv * dv);
  if (!(gradient_norm > 0.0) || !Finite(gradient_norm))
    return false;
  const Vec3 tangent = (1.0 / gradient_norm) * (du * J.u + dv * J.v);
  const Vec3 cross = Cross(J.u, J.v);
  const Vec3 normal = (1.0 / sqrt(Dot(cross, cross))) * cross;

  // Corrugation profile (CorrugationProfile::EvaluateProfile).
  const double angle = AngularAmplitude(amplitude, gradient_norm);
  const double radius = hypot(amplitude, 1.0 / gradient_norm);
  double bessel[kProfileTerms + 1];
  BesselSeries(angle, bessel);
  const double phase_angle = 2.0 * kPi * remainder(t, 1.0);
  double primitive[2] = {0.0, 0.0};
  for (int k = 1; k <= kProfileTerms; ++k) {
    const double sign = (k / 2) % 2 == 0 ? 1.0 : -1.0;
    primitive[k % 2] += sign * bessel[k] * sin(k * phase_angle) / (kPi * k);
  }
  const double tangential = radius * primitive[0];
  const double normal_part = radius * primitive[1];
  result = position + (1.0 / frequency) * (tangential * tangent + normal_part * normal);
  return Finite(result.x) && Finite(result.y) && Finite(result.z);
}

__device__ Stats IdentityStats() {
  return {0.0, INFINITY, INFINITY, 0.0};
}

__device__ Stats PointStats(const Sym2 &m, const Sym2 &target) {
  const double mid = 0.5 * (m.uu + m.vv);
  const double gap = hypot(0.5 * (m.uu - m.vv), m.uv);
  const double e_uu = m.uu - target.uu, e_uv = m.uv - target.uv, e_vv = m.vv - target.vv;
  return {fabs(1.0 - mid) + gap, 1.0 - mid - gap, mid - gap,
          fabs(0.5 * (e_uu + e_vv)) + hypot(0.5 * (e_uu - e_vv), e_uv)};
}

// Block-wide reduction of Stats; every thread of the block must call it.
__device__ void ReduceStats(Stats local, Stats *blocks) {
  __shared__ Stats shared[kBlockSize];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  shared[tid] = local;
  __syncthreads();
  for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      Stats &a = shared[tid];
      const Stats &b = shared[tid + stride];
      a.defect_norm = fmax(a.defect_norm, b.defect_norm);
      a.minimum_defect = fmin(a.minimum_defect, b.minimum_defect);
      a.minimum_metric = fmin(a.minimum_metric, b.minimum_metric);
      a.target_error = fmax(a.target_error, b.target_error);
    }
    __syncthreads();
  }
  if (tid == 0)
    blocks[blockIdx.y * gridDim.x + blockIdx.x] = shared[0];
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
enum Flags : int { kBadWeights = 1, kBadCorrugation = 2, kNonFinite = 4 };

struct TargetField {
  double *uu, *uv, *vv;
};

// Initial surface, analytic Jacobean, frozen amplitudes and statistics.
__global__ void InitKernel(StageConstants c, Field3 position, Field3 ju, Field3 jv,
                           TargetField target, double *amplitude, Stats *blocks, int *flags) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  Stats local = IdentityStats();
  if (col < c.side && row < c.side) {
    const size_t index = size_t(row) * c.side + col;
    const double u = double(col) / c.n, v = double(row) / c.n;
    const Vec3 p = MobiusEvaluate(c.width, c.radius, u, v);
    const Jac J = MobiusJacobean(c.width, c.radius, u, v);
    const Sym2 g = PullbackMetric(J);
    Store(position, index, p);
    Store(ju, index, J.u);
    Store(jv, index, J.v);
    target.uu[index] = g.uu;
    target.uv[index] = g.uv;
    target.vv[index] = g.vv;
    double w[4];
    ComputeWeights(g, v, c.s, w);
    bool good = Finite(p.x) && Finite(p.y) && Finite(p.z);
    for (int j = 0; j < 4; ++j) {
      good = good && w[j] > 0.0;
      amplitude[j * c.count + index] = sqrt(c.rho * w[j]);
    }
    if (!good)
      atomicOr(flags, kBadWeights);
    local = PointStats(g, g);
    if (!Finite(local.defect_norm) || !Finite(local.minimum_metric))
      atomicOr(flags, kNonFinite);
  }
  ReduceStats(local, blocks);
}

// Apply corrugation `phase_index` and update the prescribed metric.
__global__ void CorrugationKernel(StageConstants c, int phase_index, Field3 current, Field3 next,
                                  Field3 ju, Field3 jv, TargetField target,
                                  const double *amplitude, int *flags) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= c.side || row >= c.side)
    return;
  const size_t index = size_t(row) * c.side + col;
  const PhaseValue phase =
      EvaluatePhase(phase_index, double(col) / c.n, double(row) / c.n, c.s);
  const double a = amplitude[phase_index * c.count + index];
  Vec3 result;
  if (!Corrugate(Load(current, index), Jac{Load(ju, index), Load(jv, index)}, phase, a,
                 c.frequency[phase_index], result)) {
    atomicOr(flags, kBadCorrugation);
    result = Load(current, index);
  }
  Store(next, index, result);
  target.uu[index] += a * a * phase.gu * phase.gu;
  target.uv[index] += a * a * phase.gu * phase.gv;
  target.vv[index] += a * a * phase.gv * phase.gv;
}

// Fourth-order Jacobean of `position` (NumericalJacobean), then statistics
// against the prescribed metric. Writes the Jacobean in place.
__global__ void JacobeanKernel(StageConstants c, Field3 position, Field3 ju, Field3 jv,
                               TargetField target, Stats *blocks, int *flags) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  Stats local = IdentityStats();
  if (col < c.side && row < c.side) {
    const size_t index = size_t(row) * c.side + col;
    const int n = c.n;
    Vec3 du = {0.0, 0.0, 0.0}, dv = {0.0, 0.0, 0.0};

    const int first = min(max(col - 2, 0), n - 4);
    for (int k = 0; k < 5; ++k) {
      const int weight = kStencil[col - first][k];
      if (weight != 0)
        du = du + double(weight) * Load(position, size_t(row) * c.side + first + k);
    }

    // Crossing the seam reverses the transverse coordinate.
    for (int offset = -2; offset <= 2; ++offset) {
      if (offset == 0)
        continue;
      int r = row + offset;
      int cc = col;
      if (r < 0 || r > n) {
        r += r < 0 ? n : -n;
        cc = n - col;
      }
      dv = dv + double(kStencil[2][offset + 2]) * Load(position, size_t(r) * c.side + cc);
    }
    du = (n / 12.0) * du;
    dv = (n / 12.0) * dv;
    Store(ju, index, du);
    Store(jv, index, dv);

    const Sym2 metric = PullbackMetric(Jac{du, dv});
    const Sym2 want = {target.uu[index], target.uv[index], target.vv[index]};
    local = PointStats(metric, want);
    if (!Finite(local.defect_norm) || !Finite(local.minimum_metric) ||
        !Finite(local.target_error))
      atomicOr(flags, kNonFinite);
  }
  ReduceStats(local, blocks);
}

// Largest distance between the two copies of the seam (one block).
__global__ void SeamKernel(int n, int side, Field3 position, double *result) {
  __shared__ double shared[256];
  const size_t last = size_t(n) * side;
  double local = 0.0;
  for (int col = threadIdx.x; col <= n; col += blockDim.x) {
    const Vec3 d = Load(position, last + col) - Load(position, n - col);
    local = fmax(local, sqrt(Dot(d, d)));
  }
  shared[threadIdx.x] = local;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      shared[threadIdx.x] = fmax(shared[threadIdx.x], shared[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    *result = shared[0];
}

// ---------------------------------------------------------------------------
// Host orchestration
// ---------------------------------------------------------------------------
struct DeviceSurface {
  explicit DeviceSurface(size_t count) : x(count), y(count), z(count) {}
  Field3 field() const { return {x.get(), y.get(), z.get()}; }
  Buffer x, y, z;
};

void Download(const DeviceSurface &surface, size_t count, std::vector<double> &xyz) {
  std::vector<double> x(count), y(count), z(count);
  Check(cudaMemcpy(x.data(), surface.x.get(), count * sizeof(double), cudaMemcpyDeviceToHost),
        "download x");
  Check(cudaMemcpy(y.data(), surface.y.get(), count * sizeof(double), cudaMemcpyDeviceToHost),
        "download y");
  Check(cudaMemcpy(z.data(), surface.z.get(), count * sizeof(double), cudaMemcpyDeviceToHost),
        "download z");
  xyz.resize(3 * count);
  for (size_t i = 0; i < count; ++i) {
    xyz[3 * i] = x[i];
    xyz[3 * i + 1] = y[i];
    xyz[3 * i + 2] = z[i];
  }
}

} // namespace

GpuStageResult RunInitialStageGpu(int n, const GpuStageParameters &parameters) {
  const auto wall_start = std::chrono::steady_clock::now();
  if (n < 4 || !(parameters.rho > 0.0 && parameters.rho < 1.0) ||
      !(std::isfinite(parameters.phase_s) && parameters.phase_s > 0.0) ||
      !(std::isfinite(parameters.mobius_width) && parameters.mobius_width > 0.0) ||
      !(std::isfinite(parameters.mobius_radius) && parameters.mobius_radius > 0.0))
    throw std::invalid_argument("Invalid stage input");
  for (double frequency : parameters.frequencies)
    if (!std::isfinite(frequency) || frequency <= 0.0)
      throw std::invalid_argument("Expected positive finite frequencies");
  if (std::fmod(parameters.frequencies[3], 1.0) != 0.5)
    throw std::invalid_argument("Phase 3 requires a half-integer frequency");

  Check(cudaSetDevice(parameters.device), "cudaSetDevice");
  cudaDeviceProp properties;
  Check(cudaGetDeviceProperties(&properties, parameters.device), "cudaGetDeviceProperties");
  Check(cudaFree(nullptr), "context creation");

  StageConstants c{};
  c.n = n;
  c.side = n + 1;
  c.count = size_t(c.side) * c.side;
  c.rho = parameters.rho;
  c.s = parameters.phase_s;
  for (int j = 0; j < 4; ++j)
    c.frequency[j] = parameters.frequencies[j];
  c.width = parameters.mobius_width;
  c.radius = parameters.mobius_radius;

  std::vector<std::unique_ptr<DeviceSurface>> surfaces;
  for (int j = 0; j < 5; ++j)
    surfaces.push_back(std::make_unique<DeviceSurface>(c.count));
  DeviceSurface ju(c.count), jv(c.count);
  Buffer target_uu(c.count), target_uv(c.count), target_vv(c.count);
  Buffer amplitude(4 * c.count), seam(1);
  const TargetField target = {target_uu.get(), target_uv.get(), target_vv.get()};

  const dim3 block(kBlockX, kBlockY);
  const dim3 grid((c.side + kBlockX - 1) / kBlockX, (c.side + kBlockY - 1) / kBlockY);
  const size_t block_count = size_t(grid.x) * grid.y;
  Stats *d_blocks = nullptr;
  int *d_flags = nullptr;
  Check(cudaMalloc(&d_blocks, block_count * sizeof(Stats)), "cudaMalloc blocks");
  Check(cudaMalloc(&d_flags, sizeof(int)), "cudaMalloc flags");
  struct Cleanup {
    Stats *blocks;
    int *flags;
    ~Cleanup() {
      cudaFree(blocks);
      cudaFree(flags);
    }
  } cleanup{d_blocks, d_flags};
  Check(cudaMemset(d_flags, 0, sizeof(int)), "cudaMemset flags");
  std::vector<Stats> host_blocks(block_count);

  GpuStageResult result;
  result.intervals = n;
  result.timing.device_name = properties.name;

  // Reduce the per-block statistics and the seam error of one surface.
  auto collect = [&](GpuSurface &out, const DeviceSurface &surface) {
    Check(cudaGetLastError(), "kernel launch");
    SeamKernel<<<1, 256>>>(n, c.side, surface.field(), seam.get());
    Check(cudaGetLastError(), "seam kernel launch");
    Check(cudaMemcpy(host_blocks.data(), d_blocks, block_count * sizeof(Stats),
                     cudaMemcpyDeviceToHost),
          "download statistics");
    double seam_error = 0.0;
    Check(cudaMemcpy(&seam_error, seam.get(), sizeof(double), cudaMemcpyDeviceToHost),
          "download seam error");
    int flags = 0;
    Check(cudaMemcpy(&flags, d_flags, sizeof(int), cudaMemcpyDeviceToHost), "download flags");
    if (flags & kNonFinite)
      throw std::domain_error("Non-finite stage metric");
    if (flags & kBadWeights)
      throw std::domain_error("Expected finite positions and positive phase weights");
    if (flags & kBadCorrugation)
      throw std::domain_error("Expected an immersion and a regular phase");
    for (const Stats &s : host_blocks) {
      out.defect_norm = std::max(out.defect_norm, s.defect_norm);
      out.minimum_defect = std::min(out.minimum_defect, s.minimum_defect);
      out.minimum_metric = std::min(out.minimum_metric, s.minimum_metric);
      out.target_error = std::max(out.target_error, s.target_error);
    }
    out.seam_error = seam_error;
  };

  const auto compute_start = std::chrono::steady_clock::now();
  InitKernel<<<grid, block>>>(c, surfaces[0]->field(), ju.field(), jv.field(), target,
                              amplitude.get(), d_blocks, d_flags);
  collect(result.surfaces[0], *surfaces[0]);
  if (result.surfaces[0].minimum_metric <= 0.0 || result.surfaces[0].minimum_defect <= 0.0)
    throw std::domain_error("Expected a strictly short immersion");

  for (int j = 0; j < 4; ++j) {
    CorrugationKernel<<<grid, block>>>(c, j, surfaces[j]->field(), surfaces[j + 1]->field(),
                                       ju.field(), jv.field(), target, amplitude.get(), d_flags);
    // The Jacobean of the corrected grid needs the whole grid: separate launch.
    JacobeanKernel<<<grid, block>>>(c, surfaces[j + 1]->field(), ju.field(), jv.field(), target,
                                    d_blocks, d_flags);
    collect(result.surfaces[j + 1], *surfaces[j + 1]);
  }
  Check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  const auto compute_end = std::chrono::steady_clock::now();

  for (int j = 0; j < 5; ++j)
    if (parameters.download_all || j == 0 || j == 4)
      Download(*surfaces[j], c.count, result.surfaces[j].xyz);

  const auto wall_end = std::chrono::steady_clock::now();
  result.timing.compute_ms =
      std::chrono::duration<double, std::milli>(compute_end - compute_start).count();
  result.timing.total_ms =
      std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
  return result;
}
