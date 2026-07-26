// cumock/fft_core.h — the DFT/FFT math shared by the native cufft.h shim and
// the appliance's mock libcufft. Iterative radix-2 Cooley-Tukey for power-of-2
// lengths, exact O(n^2) DFT otherwise (correctness over speed). cuFFT
// conventions: forward = -1, inverse = +1, and the inverse is UNNORMALIZED
// (divide by n yourself), matching NVIDIA/FFTW.
#pragma once

#include <cmath>
#include <cstddef>

namespace cumock_fft {

template <class T>
struct Cplx {
  T x, y;
};

template <class T>
inline Cplx<T> cmul(Cplx<T> a, Cplx<T> b) {
  return Cplx<T>{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

inline bool is_pow2(int n) { return n > 0 && (n & (n - 1)) == 0; }

// In-place iterative radix-2 FFT (n must be a power of two).
template <class T>
inline void fft_radix2(Cplx<T>* a, int n, int sign) {
  for (int i = 1, j = 0; i < n; i++) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      Cplx<T> t = a[i];
      a[i] = a[j];
      a[j] = t;
    }
  }
  const double PI = 3.14159265358979323846;
  for (int len = 2; len <= n; len <<= 1) {
    double ang = sign * 2.0 * PI / len;
    Cplx<T> wlen{(T)std::cos(ang), (T)std::sin(ang)};
    for (int i = 0; i < n; i += len) {
      Cplx<T> w{(T)1, (T)0};
      for (int k = 0; k < len / 2; k++) {
        Cplx<T> u = a[i + k];
        Cplx<T> v = cmul(a[i + k + len / 2], w);
        a[i + k] = Cplx<T>{u.x + v.x, u.y + v.y};
        a[i + k + len / 2] = Cplx<T>{u.x - v.x, u.y - v.y};
        w = cmul(w, wlen);
      }
    }
  }
}

// out[k] = sum_j in[j] * exp(sign * 2*pi*i * j*k / n). out may equal a scratch,
// must differ from in.
template <class T>
inline void dft(Cplx<T>* out, const Cplx<T>* in, int n, int sign) {
  const double PI = 3.14159265358979323846;
  for (int k = 0; k < n; k++) {
    double re = 0, im = 0;
    for (int j = 0; j < n; j++) {
      double ang = sign * 2.0 * PI * ((double)((long long)j * k % n)) / n;
      double c = std::cos(ang), s = std::sin(ang);
      re += in[j].x * c - in[j].y * s;
      im += in[j].x * s + in[j].y * c;
    }
    out[k] = Cplx<T>{(T)re, (T)im};
  }
}

// Complex-to-complex, one transform of length n. In-place (out == in) is fine.
template <class T>
inline void exec_c2c(Cplx<T>* out, const Cplx<T>* in, int n, int sign) {
  if (is_pow2(n)) {
    if (out != in)
      for (int i = 0; i < n; i++) out[i] = in[i];
    fft_radix2(out, n, sign);
  } else if (out == in) {
    // DFT reads all of `in` while writing `out`; with a shared buffer it would
    // corrupt itself, so transform through a scratch copy.
    Cplx<T>* tmp = new Cplx<T>[n];
    for (int i = 0; i < n; i++) tmp[i] = in[i];
    dft(out, tmp, n, sign);
    delete[] tmp;
  } else {
    dft(out, in, n, sign);
  }
}

// Batched C2C: `batch` transforms of length n, contiguous.
template <class T>
inline void exec_c2c_batched(Cplx<T>* out, const Cplx<T>* in, int n, int batch, int sign) {
  for (int b = 0; b < batch; b++) exec_c2c(out + (size_t)b * n, in + (size_t)b * n, n, sign);
}

// Real-to-complex forward: n reals -> (n/2+1) complex (non-redundant half).
template <class T>
inline void exec_r2c(Cplx<T>* out, const T* in, int n) {
  Cplx<T>* full = new Cplx<T>[n];
  for (int i = 0; i < n; i++) full[i] = Cplx<T>{in[i], (T)0};
  Cplx<T>* spec = new Cplx<T>[n];
  exec_c2c(spec, full, n, -1);
  for (int k = 0; k < n / 2 + 1; k++) out[k] = spec[k];
  delete[] full;
  delete[] spec;
}

// Complex-to-real inverse: (n/2+1) complex (Hermitian) -> n reals, UNNORMALIZED.
template <class T>
inline void exec_c2r(T* out, const Cplx<T>* in, int n) {
  Cplx<T>* full = new Cplx<T>[n];
  for (int k = 0; k < n / 2 + 1; k++) full[k] = in[k];
  for (int k = n / 2 + 1; k < n; k++) full[k] = Cplx<T>{in[n - k].x, -in[n - k].y};
  Cplx<T>* rec = new Cplx<T>[n];
  exec_c2c(rec, full, n, +1);
  for (int i = 0; i < n; i++) out[i] = rec[i].x;
  delete[] full;
  delete[] rec;
}

}  // namespace cumock_fft
