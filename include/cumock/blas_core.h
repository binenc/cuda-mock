// cumock/blas_core.h — the BLAS math shared by the native cublas_v2.h shim
// and the appliance's mock libcublas.so.12. Column-major, BLAS conventions
// (beta == 0 must not read C; negative increments walk backwards).
#pragma once

#include <cmath>
#include <cstddef>

namespace cumock_blas {

template <class T>
inline T elem(const T* M, int ld, int r, int c, int trans) {
  return trans ? M[(size_t)r * ld + c] : M[(size_t)c * ld + r];
}

template <class T>
inline size_t sidx(int i, int n, int inc) {
  return inc >= 0 ? (size_t)i * inc : (size_t)(n - 1 - i) * (size_t)(-inc);
}

template <class T>
inline void gemm(int transa, int transb, int m, int n, int k, T alpha, const T* A, int lda,
                 const T* B, int ldb, T beta, T* C, int ldc) {
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < m; ++i) {
      T acc = T(0);
      for (int l = 0; l < k; ++l)
        acc += elem(A, lda, i, l, transa) * elem(B, ldb, l, j, transb);
      T prev = (beta == T(0)) ? T(0) : beta * C[(size_t)j * ldc + i];
      C[(size_t)j * ldc + i] = alpha * acc + prev;
    }
  }
}

template <class T>
inline void gemv(int trans, int m, int n, T alpha, const T* A, int lda, const T* x, int incx,
                 T beta, T* y, int incy) {
  int ylen = trans ? n : m;
  int xlen = trans ? m : n;
  for (int i = 0; i < ylen; ++i) {
    T acc = T(0);
    for (int j = 0; j < xlen; ++j)
      acc += elem(A, lda, i, j, trans) * x[sidx<T>(j, xlen, incx)];
    size_t yi = sidx<T>(i, ylen, incy);
    y[yi] = alpha * acc + ((beta == T(0)) ? T(0) : beta * y[yi]);
  }
}

template <class T>
inline void axpy(int n, T alpha, const T* x, int incx, T* y, int incy) {
  for (int i = 0; i < n; ++i) y[sidx<T>(i, n, incy)] += alpha * x[sidx<T>(i, n, incx)];
}

template <class T>
inline T dot(int n, const T* x, int incx, const T* y, int incy) {
  T acc = T(0);
  for (int i = 0; i < n; ++i) acc += x[sidx<T>(i, n, incx)] * y[sidx<T>(i, n, incy)];
  return acc;
}

template <class T>
inline void scal(int n, T alpha, T* x, int incx) {
  for (int i = 0; i < n; ++i) x[sidx<T>(i, n, incx)] *= alpha;
}

template <class T>
inline T nrm2(int n, const T* x, int incx) {
  T acc = T(0);
  for (int i = 0; i < n; ++i) {
    T v = x[sidx<T>(i, n, incx)];
    acc += v * v;
  }
  return std::sqrt(acc);
}

template <class T>
inline T asum(int n, const T* x, int incx) {
  T acc = T(0);
  for (int i = 0; i < n; ++i) acc += std::fabs(x[sidx<T>(i, n, incx)]);
  return acc;
}

template <class T>
inline void copy(int n, const T* x, int incx, T* y, int incy) {
  for (int i = 0; i < n; ++i) y[sidx<T>(i, n, incy)] = x[sidx<T>(i, n, incx)];
}

// C = alpha*op(A) + beta*op(B), all m x n (Level-3-ish; used for transpose/add).
template <class T>
inline void geam(int transa, int transb, int m, int n, T alpha, const T* A, int lda, T beta,
                 const T* B, int ldb, T* C, int ldc) {
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i)
      C[(size_t)j * ldc + i] = alpha * elem(A, lda, i, j, transa) + beta * elem(B, ldb, i, j, transb);
}

// Rank-1 update: A(m,n) += alpha * x * y^T.
template <class T>
inline void ger(int m, int n, T alpha, const T* x, int incx, const T* y, int incy, T* A,
                int lda) {
  for (int j = 0; j < n; ++j) {
    T yj = y[sidx<T>(j, n, incy)];
    for (int i = 0; i < m; ++i) A[(size_t)j * lda + i] += alpha * x[sidx<T>(i, m, incx)] * yj;
  }
}

// Symmetric rank-k: C = alpha*op(A)*op(A)^T + beta*C, C is n x n, op(A) is n x k.
// lower != 0 fills the lower triangle, else the upper. trans: 0 => A is n x k.
template <class T>
inline void syrk(int lower, int trans, int n, int k, T alpha, const T* A, int lda, T beta, T* C,
                 int ldc) {
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      if (lower ? (i < j) : (i > j)) continue;  // only the requested triangle
      T acc = T(0);
      for (int l = 0; l < k; ++l)
        acc += elem(A, lda, i, l, trans) * elem(A, lda, j, l, trans);
      T prev = (beta == T(0)) ? T(0) : beta * C[(size_t)j * ldc + i];
      C[(size_t)j * ldc + i] = alpha * acc + prev;
    }
}

// Triangular solve. side_left: op(A) X = alpha B (A is m x m); else X op(A) = alpha B (A n x n).
// lower/trans/unit describe A; the solution overwrites B (m x n). Column-major.
template <class T>
inline void trsm(int side_left, int lower, int trans, int unit, int m, int n, T alpha,
                 const T* A, int lda, T* B, int ldb) {
  auto Aop = [&](int r, int c) -> T { return trans ? A[(size_t)r * lda + c] : A[(size_t)c * lda + r]; };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) B[(size_t)j * ldb + i] *= alpha;

  bool eff_lower = trans ? !lower : lower;
  if (side_left) {
    for (int j = 0; j < n; ++j) {
      if (eff_lower) {
        for (int i = 0; i < m; ++i) {
          T s = B[(size_t)j * ldb + i];
          for (int k = 0; k < i; ++k) s -= Aop(i, k) * B[(size_t)j * ldb + k];
          B[(size_t)j * ldb + i] = unit ? s : s / Aop(i, i);
        }
      } else {
        for (int i = m - 1; i >= 0; --i) {
          T s = B[(size_t)j * ldb + i];
          for (int k = i + 1; k < m; ++k) s -= Aop(i, k) * B[(size_t)j * ldb + k];
          B[(size_t)j * ldb + i] = unit ? s : s / Aop(i, i);
        }
      }
    }
  } else {  // X op(A) = alpha B, op(A) is n x n
    auto col_solve = [&](int j) {
      for (int i = 0; i < m; ++i) {
        T s = B[(size_t)j * ldb + i];
        if (eff_lower) {
          for (int k = j + 1; k < n; ++k) s -= B[(size_t)k * ldb + i] * Aop(k, j);
        } else {
          for (int k = 0; k < j; ++k) s -= B[(size_t)k * ldb + i] * Aop(k, j);
        }
        B[(size_t)j * ldb + i] = unit ? s : s / Aop(j, j);
      }
    };
    if (eff_lower)
      for (int j = n - 1; j >= 0; --j) col_solve(j);
    else
      for (int j = 0; j < n; ++j) col_solve(j);
  }
}

}  // namespace cumock_blas
