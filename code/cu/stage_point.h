#pragma once

// Pointwise evaluation of one corrugation stage with exact derivatives.
//
// Every wave needs the Jacobean of the previous surface to build its frame,
// so the initial band is expanded to order 5 and each wave lowers the order
// by one: phi_0 (order 5) -> phi_1 (4) -> phi_2 (3) -> phi_3 (2) -> phi_4 (1).
// The final Jacobean is therefore exact (up to rounding) and every point is
// independent of the others: no grid, no finite differences, any frequency.
//
// Same formulas as the CPU reference (mobius.cpp, phase.cpp, profile.cpp,
// corrugation.cpp, stage.cpp). Coordinates: u across the strip, v along it.
// Usable from host code and from CUDA device code.

#include "jet.h"

namespace stage_point {

using jet::Jet;

constexpr double kPi = 3.14159265358979323846;
constexpr int kProfileTerms = 24;
// Bessel values needed: orders up to kProfileTerms + 4 (derivatives).
constexpr int kBesselTerms = 32;

struct Parameters {
  double rho;
  double frequency[4]; // frequency of the k-th wave applied
  double s;
  double width;
  double radius;
  // The stage adds rho * (D_0 - margin * I) to the metric, leaving roughly
  // (1 - rho) D_0 + rho * margin * I for the next stage.
  double margin = 0.0;
  // Phase psi_order[k] is applied as the k-th wave.
  int order[4] = {0, 1, 2, 3};
};

struct SurfaceSample {
  double position[3];
  double ju[3], jv[3];          // exact Jacobean columns
  double target_uu, target_uv, target_vv; // prescribed metric
};

struct PointSample {
  SurfaceSample surface[5]; // initial surface, then after each corrugation
};

// ---------------------------------------------------------------------------
// Scalar special functions
// ---------------------------------------------------------------------------

// J_n(alpha) for n = 0..kBesselTerms and 0 <= alpha <= j_{0,1}, by Miller's
// backward recurrence normalized with J0 + 2 sum J_2m = 1.
FM_HD inline void BesselSeries(double alpha, double J[kBesselTerms + 1]) {
  for (int k = 0; k <= kBesselTerms; ++k)
    J[k] = 0.0;
  if (alpha < 1e-8) {
    J[0] = 1.0;
    double term = 1.0;
    for (int k = 1; k <= kBesselTerms; ++k) {
      term *= 0.5 * alpha / k;
      J[k] = term;
    }
    return;
  }
  constexpr int start = 60;
  const double inverse = 2.0 / alpha;
  double upper = 0.0, current = 1e-30, sum = 2.0 * current;
  for (int k = start; k >= 1; --k) {
    const double lower = k * inverse * current - upper;
    upper = current;
    current = lower;
    const int index = k - 1;
    if (index <= kBesselTerms)
      J[index] = current;
    if (index == 0)
      sum += current;
    else if (index % 2 == 0)
      sum += 2.0 * current;
    if (fabs(current) > 1e100) {
      current *= 1e-100;
      upper *= 1e-100;
      sum *= 1e-100;
      for (int i = index; i <= kBesselTerms; ++i)
        J[i] *= 1e-100;
    }
  }
  for (int k = 0; k <= kBesselTerms; ++k)
    J[k] /= sum;
}

FM_HD inline double BesselAt(const double *J, int n) {
  if (n >= 0)
    return J[n];
  return (n % 2 == 0) ? J[-n] : -J[-n]; // J_{-n} = (-1)^n J_n
}

// m-th derivative of J_n: 2^{-m} sum_i (-1)^i C(m, i) J_{n - m + 2i}.
FM_HD inline double BesselDerivative(const double *J, int n, int m) {
  double sum = 0.0, binomial = 1.0;
  for (int i = 0; i <= m; ++i) {
    sum += ((i % 2) ? -binomial : binomial) * BesselAt(J, n - m + 2 * i);
    binomial = binomial * (m - i) / (i + 1);
  }
  return ldexp(sum, -m);
}

// Same bisection as ComputeAngularAmplitude (profile.cpp).
FM_HD inline double AngularAmplitude(double amplitude, double gradient_norm) {
  const double x = amplitude * gradient_norm;
  if (x == 0.0)
    return 0.0;
  const double scale = hypot(1.0, x);
  const double mean = 1.0 / scale;
  double low = 0.0, high = 2.404825557695773;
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

// ---------------------------------------------------------------------------
// Geometry as jets
// ---------------------------------------------------------------------------

template <int K>
FM_HD inline void MobiusJet(const Parameters &P, double u, double v, Jet<K> X[3]) {
  const Jet<K> l = P.width * (jet::VariableU<K>(u) + (-0.5));
  const Jet<K> theta = (2.0 * kPi) * jet::VariableV<K>(v);
  Jet<K> s, c, sh, ch;
  jet::SinCos(theta, s, c);
  jet::SinCos(0.5 * theta, sh, ch);
  X[0] = P.radius * c + l * (ch * c);
  X[1] = P.radius * s + l * (ch * s);
  X[2] = l * sh;
}

template <int K> FM_HD inline Jet<K> Phase(int j, double u, double v, double s) {
  const Jet<K> V = jet::VariableV<K>(v);
  if (j == 3)
    return V;
  Jet<K> sine, cosine;
  jet::SinCos(kPi * V + 2.0 * kPi * j / 3.0, sine, cosine);
  return jet::VariableU<K>(u) + (-0.5) + (s / kPi) * sine;
}

// One corrugation (EvaluateCorrugation) applied to a surface known to order
// K + 1; returns the corrected surface to order K. `gradient` receives the
// phase gradient at the point. Returns false where the CPU code would throw.
template <int K>
FM_HD inline bool Wave(const Jet<K + 1> X[3], const Jet<K> &amplitude, const Jet<K + 1> &psi,
                       double frequency, Jet<K> Y[3], double gradient[2]) {
  using jet::Pow;
  Jet<K> ju[3], jv[3];
  for (int c = 0; c < 3; ++c) {
    ju[c] = jet::Du<K>(X[c]);
    jv[c] = jet::Dv<K>(X[c]);
  }
  const Jet<K> gu = jet::Du<K>(psi), gv = jet::Dv<K>(psi);
  gradient[0] = gu.c[0];
  gradient[1] = gv.c[0];

  // Metric and Riemannian gradient of the phase.
  const Jet<K> guu = jet::Dot3(ju, ju), guv = jet::Dot3(ju, jv), gvv = jet::Dot3(jv, jv);
  const Jet<K> det = guu * gvv - guv * guv;
  if (!(guu.c[0] > 0.0) || !(det.c[0] > 0.0))
    return false;
  const Jet<K> inverse_det = Pow(det, -1.0);
  const Jet<K> du = (gvv * gu - guv * gv) * inverse_det;
  const Jet<K> dv = (guu * gv - guv * gu) * inverse_det;
  const Jet<K> norm2 = gu * du + gv * dv;
  if (!(norm2.c[0] > 0.0))
    return false;
  const Jet<K> inverse_norm = Pow(norm2, -0.5);
  const Jet<K> norm = norm2 * inverse_norm;

  // Moving frame: unit tangent along the gradient and unit normal.
  Jet<K> tangent[3], cross[3], normal[3];
  for (int c = 0; c < 3; ++c)
    tangent[c] = (ju[c] * du + jv[c] * dv) * inverse_norm;
  cross[0] = ju[1] * jv[2] - ju[2] * jv[1];
  cross[1] = ju[2] * jv[0] - ju[0] * jv[2];
  cross[2] = ju[0] * jv[1] - ju[1] * jv[0];
  const Jet<K> inverse_length = Pow(jet::Dot3(cross, cross), -0.5);
  for (int c = 0; c < 3; ++c)
    normal[c] = cross[c] * inverse_length;

  // Angular amplitude A with J0(A) = 1 / sqrt(1 + x^2), x = a |grad psi|_g.
  if (!(amplitude.c[0] > 0.0))
    return false;
  const Jet<K> x = amplitude * norm;
  const Jet<K> target = Pow(x * x + 1.0, -0.5);
  const double A0 = AngularAmplitude(amplitude.c[0], norm.c[0]);
  double bessel[kBesselTerms + 1];
  BesselSeries(A0, bessel);
  double f0[K + 1];
  for (int m = 0; m <= K; ++m)
    f0[m] = BesselDerivative(bessel, 0, m);
  // Each fixed-slope Newton step fixes one more order of the expansion.
  Jet<K> A = jet::Constant<K>(A0);
  for (int iteration = 0; iteration < K; ++iteration) {
    const Jet<K> residual = jet::Combine(f0, jet::MakePowers(A)) - target;
    A = A - (1.0 / f0[1]) * residual;
  }
  const Jet<K> radius = Pow(amplitude * amplitude + inverse_norm * inverse_norm, 0.5);

  // Fast variable theta = 2 pi (N psi mod 1); the reduction only shifts the
  // constant term, which keeps full precision for large N.
  const Jet<K> psi_k = jet::Truncate<K>(psi);
  Jet<K> theta = (2.0 * kPi * frequency) * psi_k;
  theta.c[0] = 2.0 * kPi * remainder(frequency * psi_k.c[0], 1.0);
  const jet::Powers<K> powers_theta = jet::MakePowers(theta);
  const jet::Powers<K> powers_A = jet::MakePowers(A);

  // Integrated Fourier-Bessel series of the profile (EvaluateProfile).
  Jet<K> primitive[2] = {jet::Constant<K>(0.0), jet::Constant<K>(0.0)};
  for (int k = 1; k <= kProfileTerms; ++k) {
    const double angle = k * theta.c[0];
    const double sv = sin(angle), cv = cos(angle);
    const double cycle[4] = {sv, cv, -sv, -cv};
    double fs[K + 1], fb[K + 1];
    double kpow = 1.0;
    for (int m = 0; m <= K; ++m) {
      fs[m] = kpow * cycle[m % 4];
      fb[m] = BesselDerivative(bessel, k, m);
      kpow *= k;
    }
    const Jet<K> sine = jet::Combine(fs, powers_theta);
    const Jet<K> bessel_k = jet::Combine(fb, powers_A);
    const double sign = (k / 2) % 2 == 0 ? 1.0 : -1.0;
    primitive[k % 2] = primitive[k % 2] + (sign / (kPi * k)) * (bessel_k * sine);
  }

  const Jet<K> scale = (1.0 / frequency) * radius;
  for (int c = 0; c < 3; ++c)
    Y[c] = jet::Truncate<K>(X[c]) + scale * (primitive[0] * tangent[c] + primitive[1] * normal[c]);
  for (int c = 0; c < 3; ++c)
    if (!isfinite(Y[c].c[0]))
      return false;
  return true;
}

template <int K> FM_HD inline void Record(const Jet<K> X[3], SurfaceSample &out) {
  static_assert(K >= 1, "Need first derivatives");
  for (int c = 0; c < 3; ++c) {
    out.position[c] = X[c].c[0];
    out.ju[c] = X[c].c[jet::Index(1, 0)];
    out.jv[c] = X[c].c[jet::Index(0, 1)];
  }
}

FM_HD inline void AddPrimitive(SurfaceSample &next, const SurfaceSample &previous, double a,
                               const double gradient[2]) {
  next.target_uu = previous.target_uu + a * a * gradient[0] * gradient[0];
  next.target_uv = previous.target_uv + a * a * gradient[0] * gradient[1];
  next.target_vv = previous.target_vv + a * a * gradient[1] * gradient[1];
}

// Evaluates the initial band and the four cumulative corrugations at (u, v).
// Returns false outside the admissible region (non-positive weights or a
// degenerate frame), like the exceptions of the CPU code.
FM_HD inline bool EvaluatePoint(const Parameters &P, double u, double v, PointSample &out) {
  using jet::Truncate;
  Jet<5> X0[3];
  MobiusJet<5>(P, u, v, X0);

  // Initial metric and defect, and the frozen amplitudes sqrt(rho * w_j).
  Jet<4> ju[3], jv[3];
  for (int c = 0; c < 3; ++c) {
    ju[c] = jet::Du<4>(X0[c]);
    jv[c] = jet::Dv<4>(X0[c]);
  }
  const Jet<4> guu = jet::Dot3(ju, ju), guv = jet::Dot3(ju, jv), gvv = jet::Dot3(jv, jv);
  const Jet<4> A = (1.0 - P.margin) + (-1.0) * gvv, B = -guv,
               C = (1.0 - P.margin) + (-1.0) * guu;
  const Jet<4> V = jet::VariableV<4>(v);
  Jet<4> amplitude[4]; // indexed by phase
  for (int j = 0; j < 3; ++j) {
    Jet<4> sine, cosine;
    jet::SinCos(kPi * V + 2.0 * kPi * j / 3.0, sine, cosine);
    const Jet<4> w = (1.0 / 3.0) * C + (2.0 / (3.0 * P.s)) * (B * cosine);
    if (!(w.c[0] > 0.0))
      return false;
    amplitude[j] = jet::Pow(P.rho * w, 0.5);
  }
  {
    Jet<4> sine, cosine;
    jet::SinCos((3.0 * kPi) * V, sine, cosine);
    const Jet<4> w = A - (0.5 * P.s) * (P.s * C + B * cosine);
    if (!(w.c[0] > 0.0))
      return false;
    amplitude[3] = jet::Pow(P.rho * w, 0.5);
  }

  Record<5>(X0, out.surface[0]);
  out.surface[0].target_uu = guu.c[0];
  out.surface[0].target_uv = guv.c[0];
  out.surface[0].target_vv = gvv.c[0];

  double gradient[2];
  const int *o = P.order;
  Jet<4> X1[3];
  if (!Wave<4>(X0, amplitude[o[0]], Phase<5>(o[0], u, v, P.s), P.frequency[0], X1, gradient))
    return false;
  Record<4>(X1, out.surface[1]);
  AddPrimitive(out.surface[1], out.surface[0], amplitude[o[0]].c[0], gradient);

  Jet<3> X2[3];
  if (!Wave<3>(X1, Truncate<3>(amplitude[o[1]]), Phase<4>(o[1], u, v, P.s), P.frequency[1], X2,
               gradient))
    return false;
  Record<3>(X2, out.surface[2]);
  AddPrimitive(out.surface[2], out.surface[1], amplitude[o[1]].c[0], gradient);

  Jet<2> X3[3];
  if (!Wave<2>(X2, Truncate<2>(amplitude[o[2]]), Phase<3>(o[2], u, v, P.s), P.frequency[2], X3,
               gradient))
    return false;
  Record<2>(X3, out.surface[3]);
  AddPrimitive(out.surface[3], out.surface[2], amplitude[o[2]].c[0], gradient);

  Jet<1> X4[3];
  if (!Wave<1>(X3, Truncate<1>(amplitude[o[3]]), Phase<2>(o[3], u, v, P.s), P.frequency[3], X4,
               gradient))
    return false;
  Record<1>(X4, out.surface[4]);
  AddPrimitive(out.surface[4], out.surface[3], amplitude[o[3]].c[0], gradient);
  return true;
}

} // namespace stage_point
