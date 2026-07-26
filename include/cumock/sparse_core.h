// cumock/sparse_core.h — CSR sparse math shared by the native cusparse.h shim
// and the appliance's mock libcusparse. Row-major CSR (the cuSPARSE generic-API
// layout): row_offsets[m+1], col_ind[nnz], values[nnz].
#pragma once

#include <cstddef>
#include <cstdint>

namespace cumock_sparse {

// y = alpha * A * x + beta * y, A is m x n in CSR. Idx is int32_t or int64_t.
template <class T, class Idx>
inline void csr_spmv(int64_t m, T alpha, const Idx* row_offsets, const Idx* col_ind,
                     const T* values, const T* x, T beta, T* y, int idx_base) {
  for (int64_t i = 0; i < m; ++i) {
    T acc = T(0);
    Idx start = row_offsets[i] - (Idx)idx_base;
    Idx end = row_offsets[i + 1] - (Idx)idx_base;
    for (Idx k = start; k < end; ++k) acc += values[k] * x[col_ind[k] - (Idx)idx_base];
    y[i] = (beta == T(0)) ? alpha * acc : alpha * acc + beta * y[i];
  }
}

// y = alpha * A^T * x + beta * y (transpose SpMV): scatter-accumulate.
template <class T, class Idx>
inline void csr_spmv_transpose(int64_t m, int64_t n, T alpha, const Idx* row_offsets,
                               const Idx* col_ind, const T* values, const T* x, T beta, T* y,
                               int idx_base) {
  for (int64_t j = 0; j < n; ++j) y[j] = (beta == T(0)) ? T(0) : beta * y[j];
  for (int64_t i = 0; i < m; ++i) {
    Idx start = row_offsets[i] - (Idx)idx_base;
    Idx end = row_offsets[i + 1] - (Idx)idx_base;
    for (Idx k = start; k < end; ++k)
      y[col_ind[k] - (Idx)idx_base] += alpha * values[k] * x[i];
  }
}

// C = alpha * A * B + beta * C, A is m x k CSR, B/C dense column-major
// (ldb/ldc leading dimensions), B is k x n, C is m x n.
template <class T, class Idx>
inline void csr_spmm(int64_t m, int64_t n, T alpha, const Idx* row_offsets, const Idx* col_ind,
                     const T* values, const T* B, int64_t ldb, T beta, T* C, int64_t ldc,
                     int idx_base) {
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < m; ++i) {
      T acc = T(0);
      Idx start = row_offsets[i] - (Idx)idx_base;
      Idx end = row_offsets[i + 1] - (Idx)idx_base;
      for (Idx p = start; p < end; ++p)
        acc += values[p] * B[(size_t)j * ldb + (col_ind[p] - (Idx)idx_base)];
      size_t ci = (size_t)j * ldc + i;
      C[ci] = (beta == T(0)) ? alpha * acc : alpha * acc + beta * C[ci];
    }
}

}  // namespace cumock_sparse
