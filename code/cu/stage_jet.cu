#include "stage_jet.h"
#include "stage_point.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

constexpr int kThreads = 128;

void Check(cudaError_t status, const char *what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("CUDA error in ") + what + ": " +
                             cudaGetErrorString(status));
}

template <class T> class DeviceArray {
public:
  explicit DeviceArray(size_t count) : count_(count) {
    Check(cudaMalloc(&ptr_, std::max<size_t>(count, 1) * sizeof(T)), "cudaMalloc");
  }
  ~DeviceArray() { cudaFree(ptr_); }
  DeviceArray(const DeviceArray &) = delete;
  DeviceArray &operator=(const DeviceArray &) = delete;
  T *get() const { return ptr_; }
  std::vector<T> Download() const {
    std::vector<T> host(count_);
    Check(cudaMemcpy(host.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
  }

private:
  T *ptr_ = nullptr;
  size_t count_;
};

struct Stats {
  double defect_norm, defect_sum, minimum_defect, minimum_metric, target_error, worst_u, worst_v;
};

struct Points {
  bool sequence;
  int mu, mv;
  double u0, du, v0, dv;
  size_t count;

  __device__ void At(size_t index, double &u, double &v) const {
    if (sequence) {
      // R2 sequence: 1 / phi_2 and 1 / phi_2^2, phi_2 the plastic number.
      const double a = 0.7548776662466927, b = 0.5698402909980532;
      const double i = double(index);
      u = 0.5 + i * a;
      v = 0.5 + i * b;
      u -= floor(u);
      v -= floor(v);
    } else {
      u = u0 + du * double(index % (mu + 1));
      v = v0 + dv * double(index / (mu + 1));
    }
  }
};

__device__ void Accumulate(Stats &s, const stage_point::SurfaceSample &x, double u, double v) {
  const double guu = x.ju[0] * x.ju[0] + x.ju[1] * x.ju[1] + x.ju[2] * x.ju[2];
  const double guv = x.ju[0] * x.jv[0] + x.ju[1] * x.jv[1] + x.ju[2] * x.jv[2];
  const double gvv = x.jv[0] * x.jv[0] + x.jv[1] * x.jv[1] + x.jv[2] * x.jv[2];
  const double mid = 0.5 * (guu + gvv);
  const double gap = hypot(0.5 * (guu - gvv), guv);
  const double e_uu = guu - x.target_uu, e_uv = guv - x.target_uv, e_vv = gvv - x.target_vv;
  const double norm = fabs(1.0 - mid) + gap;
  s.defect_sum += norm;
  if (norm > s.defect_norm) {
    s.defect_norm = norm;
    s.worst_u = u;
    s.worst_v = v;
  }
  s.minimum_defect = fmin(s.minimum_defect, 1.0 - mid - gap);
  s.minimum_metric = fmin(s.minimum_metric, mid - gap);
  s.target_error =
      fmax(s.target_error, fabs(0.5 * (e_uu + e_vv)) + hypot(0.5 * (e_uu - e_vv), e_uv));
}

__global__ void __launch_bounds__(kThreads)
    MeasureKernel(stage_point::Parameters P, Points points, Stats *blocks, int *flags) {
  Stats local[5];
  for (int s = 0; s < 5; ++s)
    local[s] = {0.0, 0.0, INFINITY, INFINITY, 0.0, 0.0, 0.0};
  for (size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < points.count;
       index += size_t(gridDim.x) * blockDim.x) {
    double u, v;
    points.At(index, u, v);
    stage_point::PointSample sample;
    if (!stage_point::EvaluatePoint(P, u, v, sample)) {
      atomicOr(flags, 1);
      continue;
    }
    for (int s = 0; s < 5; ++s)
      Accumulate(local[s], sample.surface[s], u, v);
  }

  __shared__ Stats shared[kThreads];
  for (int s = 0; s < 5; ++s) {
    shared[threadIdx.x] = local[s];
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        Stats &a = shared[threadIdx.x];
        const Stats &b = shared[threadIdx.x + stride];
        if (b.defect_norm > a.defect_norm) {
          a.defect_norm = b.defect_norm;
          a.worst_u = b.worst_u;
          a.worst_v = b.worst_v;
        }
        a.defect_sum += b.defect_sum;
        a.minimum_defect = fmin(a.minimum_defect, b.minimum_defect);
        a.minimum_metric = fmin(a.minimum_metric, b.minimum_metric);
        a.target_error = fmax(a.target_error, b.target_error);
      }
      __syncthreads();
    }
    if (threadIdx.x == 0)
      blocks[size_t(blockIdx.x) * 5 + s] = shared[0];
    __syncthreads();
  }
}

// Seam pairs (u, 1) ~ (1 - u, 0): positions agree, d/du flips, d/dv agrees.
__global__ void __launch_bounds__(kThreads)
    SeamKernel(stage_point::Parameters P, int mu, double *errors, int *flags) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i > mu)
    return;
  const double u = double(i) / mu;
  stage_point::PointSample end, start;
  if (!stage_point::EvaluatePoint(P, u, 1.0, end) ||
      !stage_point::EvaluatePoint(P, 1.0 - u, 0.0, start)) {
    atomicOr(flags, 1);
    return;
  }
  for (int s = 0; s < 5; ++s) {
    double position = 0.0, derivative = 0.0;
    for (int c = 0; c < 3; ++c) {
      position = fmax(position, fabs(end.surface[s].position[c] - start.surface[s].position[c]));
      derivative = fmax(derivative, fabs(end.surface[s].ju[c] + start.surface[s].ju[c]));
      derivative = fmax(derivative, fabs(end.surface[s].jv[c] - start.surface[s].jv[c]));
    }
    errors[(size_t(i) * 5 + s) * 2] = position;
    errors[(size_t(i) * 5 + s) * 2 + 1] = derivative;
  }
}

struct Segment {
  double u0, v0, du, dv;
};

// Uniform double in [0, 1) from SplitMix64.
__device__ double Uniform(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  x ^= x >> 31;
  return double(x >> 11) * 0x1.0p-53;
}

// Block b of curve blockIdx.y: sums of |J (du, dv)| and of its square over
// its strata, for each surface.
__global__ void __launch_bounds__(kThreads)
    CurveKernel(stage_point::Parameters P, const Segment *curves, size_t samples, double *sums,
                int *flags) {
  const Segment curve = curves[blockIdx.y];
  double local[10] = {};
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < samples;
       i += size_t(gridDim.x) * blockDim.x) {
    const double t = (double(i) + Uniform((size_t(blockIdx.y) << 40) + i)) / double(samples);
    const double u = fmin(fmax(curve.u0 + t * curve.du, 0.0), 1.0);
    stage_point::PointSample sample;
    if (!stage_point::EvaluatePoint(P, u, curve.v0 + t * curve.dv, sample)) {
      atomicOr(flags, 1);
      continue;
    }
    for (int s = 0; s < 5; ++s) {
      const auto &x = sample.surface[s];
      double speed2 = 0.0;
      for (int c = 0; c < 3; ++c) {
        const double d = x.ju[c] * curve.du + x.jv[c] * curve.dv;
        speed2 += d * d;
      }
      local[2 * s] += sqrt(speed2);
      local[2 * s + 1] += speed2;
    }
  }
  __shared__ double shared[kThreads];
  for (int k = 0; k < 10; ++k) {
    shared[threadIdx.x] = local[k];
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride)
        shared[threadIdx.x] += shared[threadIdx.x + stride];
      __syncthreads();
    }
    if (threadIdx.x == 0)
      sums[(size_t(blockIdx.y) * gridDim.x + blockIdx.x) * 10 + k] = shared[0];
    __syncthreads();
  }
}

__global__ void __launch_bounds__(kThreads)
    SampleKernel(stage_point::Parameters P, int nu, int nv, float *position, float *normal,
                 int *flags) {
  const size_t count = size_t(nu + 1) * (nv + 1);
  const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  const double u = double(index % (nu + 1)) / nu, v = double(index / (nu + 1)) / nv;
  stage_point::PointSample sample;
  if (!stage_point::EvaluatePoint(P, u, v, sample)) {
    atomicOr(flags, 1);
    return;
  }
  for (int s = 0; s < 5; ++s) {
    const auto &x = sample.surface[s];
    const double n[3] = {x.ju[1] * x.jv[2] - x.ju[2] * x.jv[1],
                         x.ju[2] * x.jv[0] - x.ju[0] * x.jv[2],
                         x.ju[0] * x.jv[1] - x.ju[1] * x.jv[0]};
    const double inverse = 1.0 / sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    float *p = position + (size_t(s) * count + index) * 3;
    float *q = normal + (size_t(s) * count + index) * 3;
    for (int c = 0; c < 3; ++c) {
      p[c] = float(x.position[c]);
      q[c] = float(n[c] * inverse);
    }
  }
}

stage_point::Parameters Validate(const JetStageParameters &parameters, std::string *device_name) {
  if (!(parameters.rho > 0.0 && parameters.rho <= 1.0) ||
      (parameters.rho == 1.0 && !(parameters.margin > 0.0)) ||
      !(std::isfinite(parameters.phase_s) && parameters.phase_s > 0.0) ||
      !(std::isfinite(parameters.mobius_width) && parameters.mobius_width > 0.0) ||
      !(std::isfinite(parameters.mobius_radius) && parameters.mobius_radius > 0.0))
    throw std::invalid_argument("Invalid stage input");
  for (double frequency : parameters.frequencies)
    if (!std::isfinite(frequency) || frequency <= 0.0)
      throw std::invalid_argument("Expected positive finite frequencies");
  if (!(std::isfinite(parameters.margin) && parameters.margin >= 0.0 && parameters.margin < 1.0))
    throw std::invalid_argument("Expected 0 <= margin < 1");
  bool used[4] = {false, false, false, false};
  for (int k = 0; k < 4; ++k) {
    const int j = parameters.order[k];
    if (j < 0 || j > 3 || used[j])
      throw std::invalid_argument("The wave order must be a permutation of 0..3");
    used[j] = true;
    if (j == 3 && std::fmod(parameters.frequencies[k], 1.0) != 0.5)
      throw std::invalid_argument("Phase 3 requires a half-integer frequency");
  }

  Check(cudaSetDevice(parameters.device), "cudaSetDevice");
  cudaDeviceProp properties;
  Check(cudaGetDeviceProperties(&properties, parameters.device), "cudaGetDeviceProperties");
  if (device_name)
    *device_name = properties.name;
  Check(cudaFree(nullptr), "context creation");

  stage_point::Parameters P{};
  P.rho = parameters.rho;
  for (int j = 0; j < 4; ++j)
    P.frequency[j] = parameters.frequencies[j];
  P.s = parameters.phase_s;
  P.width = parameters.mobius_width;
  P.radius = parameters.mobius_radius;
  P.margin = parameters.margin;
  for (int k = 0; k < 4; ++k)
    P.order[k] = parameters.order[k];
  return P;
}

void CheckFlags(const DeviceArray<int> &flags) {
  if (flags.Download()[0])
    throw std::domain_error(
        "A sample left the admissible region (non-positive weight or degenerate frame)");
}

} // namespace

JetStageStats MeasureStageJet(const JetStageParameters &parameters, const JetSampling &sampling) {
  Points points{};
  if (sampling.kind == JetSampling::Kind::Sequence) {
    if (sampling.count < 1)
      throw std::invalid_argument("Expected at least one sample");
    points.sequence = true;
    points.count = sampling.count;
  } else {
    if (sampling.samples_u < 1 || sampling.samples_v < 1 ||
        !(sampling.u0 <= sampling.u1 && sampling.v0 <= sampling.v1))
      throw std::invalid_argument("Invalid sample grid");
    points.mu = sampling.samples_u;
    points.mv = sampling.samples_v;
    points.u0 = sampling.u0;
    points.v0 = sampling.v0;
    points.du = (sampling.u1 - sampling.u0) / sampling.samples_u;
    points.dv = (sampling.v1 - sampling.v0) / sampling.samples_v;
    points.count = size_t(points.mu + 1) * (points.mv + 1);
  }
  const int mu = sampling.seam_samples;
  if (mu < 1)
    throw std::invalid_argument("Expected at least one seam interval");

  JetStageStats result;
  const stage_point::Parameters P = Validate(parameters, &result.device_name);
  const auto start = std::chrono::steady_clock::now();

  int sm_count = 0;
  Check(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, parameters.device),
        "device attribute");
  const size_t count = points.count;
  const int blocks = int(std::min<size_t>((count + kThreads - 1) / kThreads, size_t(sm_count) * 32));
  DeviceArray<Stats> block_stats(size_t(blocks) * 5);
  DeviceArray<double> seam(size_t(mu + 1) * 10);
  DeviceArray<int> flags(1);
  Check(cudaMemset(flags.get(), 0, sizeof(int)), "cudaMemset");

  MeasureKernel<<<blocks, kThreads>>>(P, points, block_stats.get(), flags.get());
  Check(cudaGetLastError(), "MeasureKernel launch");
  SeamKernel<<<(mu + kThreads) / kThreads, kThreads>>>(P, mu, seam.get(), flags.get());
  Check(cudaGetLastError(), "SeamKernel launch");
  Check(cudaDeviceSynchronize(), "kernels");
  CheckFlags(flags);

  const auto stats = block_stats.Download();
  for (int b = 0; b < blocks; ++b)
    for (int s = 0; s < 5; ++s) {
      const Stats &x = stats[size_t(b) * 5 + s];
      auto &out = result.surfaces[s];
      if (x.defect_norm > out.defect_norm) {
        out.defect_norm = x.defect_norm;
        out.worst_u = x.worst_u;
        out.worst_v = x.worst_v;
      }
      out.mean_defect += x.defect_sum;
      out.minimum_defect = std::min(out.minimum_defect, x.minimum_defect);
      out.minimum_metric = std::min(out.minimum_metric, x.minimum_metric);
      out.target_error = std::max(out.target_error, x.target_error);
    }
  const auto seam_errors = seam.Download();
  for (int i = 0; i <= mu; ++i)
    for (int s = 0; s < 5; ++s) {
      auto &out = result.surfaces[s];
      out.seam_error = std::max(out.seam_error, seam_errors[(size_t(i) * 5 + s) * 2]);
      out.seam_derivative_error =
          std::max(out.seam_derivative_error, seam_errors[(size_t(i) * 5 + s) * 2 + 1]);
    }
  for (auto &surface : result.surfaces)
    surface.mean_defect /= double(count);
  result.samples = count;
  result.milliseconds =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return result;
}

std::array<JetSurfaceMesh, 5> SampleStageJet(const JetStageParameters &parameters, int nu, int nv) {
  if (nu < 1 || nv < 1)
    throw std::invalid_argument("Expected at least one interval per direction");
  const stage_point::Parameters P = Validate(parameters, nullptr);
  const size_t count = size_t(nu + 1) * (nv + 1);
  DeviceArray<float> position(5 * count * 3), normal(5 * count * 3);
  DeviceArray<int> flags(1);
  Check(cudaMemset(flags.get(), 0, sizeof(int)), "cudaMemset");
  SampleKernel<<<unsigned((count + kThreads - 1) / kThreads), kThreads>>>(
      P, nu, nv, position.get(), normal.get(), flags.get());
  Check(cudaGetLastError(), "SampleKernel launch");
  Check(cudaDeviceSynchronize(), "SampleKernel");
  CheckFlags(flags);

  const auto host_position = position.Download();
  const auto host_normal = normal.Download();
  std::array<JetSurfaceMesh, 5> meshes;
  for (int s = 0; s < 5; ++s) {
    meshes[s].nu = nu;
    meshes[s].nv = nv;
    meshes[s].position.assign(host_position.begin() + s * count * 3,
                              host_position.begin() + (s + 1) * count * 3);
    meshes[s].normal.assign(host_normal.begin() + s * count * 3,
                            host_normal.begin() + (s + 1) * count * 3);
  }
  return meshes;
}

std::vector<JetCurveLength> MeasureCurveLengths(const JetStageParameters &parameters,
                                                const std::vector<JetCurve> &curves,
                                                size_t samples) {
  if (curves.empty() || samples < 2)
    throw std::invalid_argument("Expected curves and at least two samples per curve");
  std::vector<Segment> segments;
  for (const JetCurve &c : curves) {
    if (!(c.u0 >= 0.0 && c.u0 <= 1.0 && c.u0 + c.du >= 0.0 && c.u0 + c.du <= 1.0) ||
        !std::isfinite(c.v0) || !std::isfinite(c.dv))
      throw std::invalid_argument("Curves must stay in 0 <= u <= 1");
    segments.push_back({c.u0, c.v0, c.du, c.dv});
  }
  const stage_point::Parameters P = Validate(parameters, nullptr);
  int sm_count = 0;
  Check(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, parameters.device),
        "device attribute");
  const int blocks = int(std::min<size_t>((samples + kThreads - 1) / kThreads,
                                          std::max<size_t>(1, size_t(sm_count) * 32 / curves.size())));
  DeviceArray<Segment> device_curves(segments.size());
  Check(cudaMemcpy(device_curves.get(), segments.data(), segments.size() * sizeof(Segment),
                   cudaMemcpyHostToDevice),
        "upload");
  DeviceArray<double> sums(curves.size() * size_t(blocks) * 10);
  DeviceArray<int> flags(1);
  Check(cudaMemset(flags.get(), 0, sizeof(int)), "cudaMemset");
  CurveKernel<<<dim3(blocks, unsigned(curves.size())), kThreads>>>(P, device_curves.get(), samples,
                                                                    sums.get(), flags.get());
  Check(cudaGetLastError(), "CurveKernel launch");
  Check(cudaDeviceSynchronize(), "CurveKernel");
  CheckFlags(flags);

  const auto host = sums.Download();
  std::vector<JetCurveLength> result(curves.size());
  for (size_t c = 0; c < curves.size(); ++c)
    for (int s = 0; s < 5; ++s) {
      double sum = 0.0, square = 0.0;
      for (int b = 0; b < blocks; ++b) {
        sum += host[(c * blocks + b) * 10 + 2 * s];
        square += host[(c * blocks + b) * 10 + 2 * s + 1];
      }
      const double mean = sum / double(samples);
      const double variance = std::max(0.0, square / double(samples) - mean * mean);
      result[c].length[s] = mean;
      result[c].standard_error[s] = std::sqrt(variance / double(samples));
    }
  return result;
}
