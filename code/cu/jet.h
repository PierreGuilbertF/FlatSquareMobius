#pragma once

// Truncated bivariate Taylor polynomials ("jets") for exact pointwise
// derivatives. A Jet<K> at p0 = (u0, v0) stores the coefficients c_ij of
//   f(u0 + du, v0 + dv) = sum_{i + j <= K} c_ij du^i dv^j + O(|d|^{K+1}),
// so c_10 = df/du, c_01 = df/dv, c_20 = (1/2) d2f/du2, ...
// Coefficients are ordered by total degree, then by the dv exponent, so
// truncating to a lower order keeps a prefix of the array.
//
// Usable from host code and from CUDA device code.

#include <math.h>

#if defined(__CUDACC__)
#define FM_HD __host__ __device__
#define FM_UNROLL _Pragma("unroll")
#else
#define FM_HD
#define FM_UNROLL
#endif

namespace jet {

FM_HD constexpr int Size(int order) { return (order + 1) * (order + 2) / 2; }
FM_HD constexpr int Index(int i, int j) { return (i + j) * (i + j + 1) / 2 + j; }

template <int K> struct Jet {
  static constexpr int kSize = Size(K);
  double c[kSize];
};

template <int K> FM_HD inline Jet<K> Constant(double value) {
  Jet<K> r;
  FM_UNROLL
  for (int k = 0; k < Jet<K>::kSize; ++k)
    r.c[k] = 0.0;
  r.c[0] = value;
  return r;
}

// The coordinate functions u and v at the expansion point.
template <int K> FM_HD inline Jet<K> VariableU(double u) {
  Jet<K> r = Constant<K>(u);
  if constexpr (K >= 1)
    r.c[Index(1, 0)] = 1.0;
  return r;
}
template <int K> FM_HD inline Jet<K> VariableV(double v) {
  Jet<K> r = Constant<K>(v);
  if constexpr (K >= 1)
    r.c[Index(0, 1)] = 1.0;
  return r;
}

template <int K> FM_HD inline Jet<K> operator+(const Jet<K> &a, const Jet<K> &b) {
  Jet<K> r;
  FM_UNROLL
  for (int k = 0; k < Jet<K>::kSize; ++k)
    r.c[k] = a.c[k] + b.c[k];
  return r;
}
template <int K> FM_HD inline Jet<K> operator-(const Jet<K> &a, const Jet<K> &b) {
  Jet<K> r;
  FM_UNROLL
  for (int k = 0; k < Jet<K>::kSize; ++k)
    r.c[k] = a.c[k] - b.c[k];
  return r;
}
template <int K> FM_HD inline Jet<K> operator-(const Jet<K> &a) {
  Jet<K> r;
  FM_UNROLL
  for (int k = 0; k < Jet<K>::kSize; ++k)
    r.c[k] = -a.c[k];
  return r;
}
template <int K> FM_HD inline Jet<K> operator*(double s, const Jet<K> &a) {
  Jet<K> r;
  FM_UNROLL
  for (int k = 0; k < Jet<K>::kSize; ++k)
    r.c[k] = s * a.c[k];
  return r;
}
template <int K> FM_HD inline Jet<K> operator+(const Jet<K> &a, double s) {
  Jet<K> r = a;
  r.c[0] += s;
  return r;
}
template <int K> FM_HD inline Jet<K> operator+(double s, const Jet<K> &a) { return a + s; }

// Truncated product of the two polynomials.
template <int K> FM_HD inline Jet<K> operator*(const Jet<K> &a, const Jet<K> &b) {
  Jet<K> r;
  FM_UNROLL
  for (int d = 0; d <= K; ++d) {
    FM_UNROLL
    for (int j = 0; j <= d; ++j) {
      const int i = d - j;
      double s = 0.0;
      FM_UNROLL
      for (int i1 = 0; i1 <= i; ++i1) {
        FM_UNROLL
        for (int j1 = 0; j1 <= j; ++j1)
          s += a.c[Index(i1, j1)] * b.c[Index(i - i1, j - j1)];
      }
      r.c[Index(i, j)] = s;
    }
  }
  return r;
}

// Partial derivatives lose one order.
template <int K> FM_HD inline Jet<K> Du(const Jet<K + 1> &a) {
  Jet<K> r;
  FM_UNROLL
  for (int d = 0; d <= K; ++d) {
    FM_UNROLL
    for (int j = 0; j <= d; ++j) {
      const int i = d - j;
      r.c[Index(i, j)] = (i + 1) * a.c[Index(i + 1, j)];
    }
  }
  return r;
}
template <int K> FM_HD inline Jet<K> Dv(const Jet<K + 1> &a) {
  Jet<K> r;
  FM_UNROLL
  for (int d = 0; d <= K; ++d) {
    FM_UNROLL
    for (int j = 0; j <= d; ++j) {
      const int i = d - j;
      r.c[Index(i, j)] = (j + 1) * a.c[Index(i, j + 1)];
    }
  }
  return r;
}

template <int K, int L> FM_HD inline Jet<K> Truncate(const Jet<L> &a) {
  static_assert(K <= L, "Truncate can only lower the order");
  Jet<K> r;
  FM_UNROLL
  for (int k = 0; k < Jet<K>::kSize; ++k)
    r.c[k] = a.c[k];
  return r;
}

// p[m] = (x - x0)^m / m!, used to compose scalar functions with a jet.
template <int K> struct Powers {
  Jet<K> p[K + 1];
};

template <int K> FM_HD inline Powers<K> MakePowers(const Jet<K> &x) {
  Powers<K> P;
  Jet<K> delta = x;
  delta.c[0] = 0.0;
  P.p[0] = Constant<K>(1.0);
  FM_UNROLL
  for (int m = 1; m <= K; ++m)
    P.p[m] = (1.0 / m) * (P.p[m - 1] * delta);
  return P;
}

// f(x) from the derivatives f[m] = f^(m)(x0), m = 0..K.
template <int K> FM_HD inline Jet<K> Combine(const double *f, const Powers<K> &P) {
  Jet<K> r = Constant<K>(f[0]);
  FM_UNROLL
  for (int m = 1; m <= K; ++m) {
    FM_UNROLL
    for (int k = 0; k < Jet<K>::kSize; ++k)
      r.c[k] += f[m] * P.p[m].c[k];
  }
  return r;
}

// x^alpha for x0 > 0.
template <int K> FM_HD inline Jet<K> Pow(const Jet<K> &x, double alpha) {
  double f[K + 1];
  double falling = 1.0;
  FM_UNROLL
  for (int m = 0; m <= K; ++m) {
    f[m] = falling * pow(x.c[0], alpha - m);
    falling *= alpha - m;
  }
  return Combine(f, MakePowers(x));
}

template <int K> FM_HD inline void SinCos(const Jet<K> &x, Jet<K> &s, Jet<K> &c) {
  const double sv = sin(x.c[0]), cv = cos(x.c[0]);
  const double cycle_s[4] = {sv, cv, -sv, -cv};
  const double cycle_c[4] = {cv, -sv, -cv, sv};
  double fs[K + 1], fc[K + 1];
  FM_UNROLL
  for (int m = 0; m <= K; ++m) {
    fs[m] = cycle_s[m % 4];
    fc[m] = cycle_c[m % 4];
  }
  const Powers<K> P = MakePowers(x);
  s = Combine(fs, P);
  c = Combine(fc, P);
}

template <int K> FM_HD inline Jet<K> Dot3(const Jet<K> *a, const Jet<K> *b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

} // namespace jet
