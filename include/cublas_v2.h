// cublas_v2.h — cumock's native mock of the cuBLAS v2 API (the workhorse
// subset: handles, S/D gemm, gemv, axpy, dot, scal, nrm2, asum, copy,
// strided-batched gemm). Column-major, BLAS semantics. Enum values match the
// real library.
#pragma once

#include "cuda_runtime.h"
#include "cumock/blas_core.h"

typedef enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_STATUS_NOT_INITIALIZED = 1,
  CUBLAS_STATUS_ALLOC_FAILED = 3,
  CUBLAS_STATUS_INVALID_VALUE = 7,
  CUBLAS_STATUS_ARCH_MISMATCH = 8,
  CUBLAS_STATUS_MAPPING_ERROR = 11,
  CUBLAS_STATUS_EXECUTION_FAILED = 13,
  CUBLAS_STATUS_INTERNAL_ERROR = 14,
  CUBLAS_STATUS_NOT_SUPPORTED = 15,
  CUBLAS_STATUS_LICENSE_ERROR = 16,
} cublasStatus_t;

typedef enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2 } cublasOperation_t;
typedef enum { CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1, CUBLAS_FILL_MODE_FULL = 2 } cublasFillMode_t;
typedef enum { CUBLAS_DIAG_NON_UNIT = 0, CUBLAS_DIAG_UNIT = 1 } cublasDiagType_t;
typedef enum { CUBLAS_SIDE_LEFT = 0, CUBLAS_SIDE_RIGHT = 1 } cublasSideMode_t;
#ifndef CUMOCK_CUDA_DATATYPE
#define CUMOCK_CUDA_DATATYPE
typedef enum cudaDataType_t {
  CUDA_R_16F = 2, CUDA_R_32F = 0, CUDA_R_64F = 1, CUDA_R_8I = 3, CUDA_R_32I = 10, CUDA_R_16BF = 14
} cudaDataType;
#endif
typedef enum {
  CUBLAS_COMPUTE_16F = 64, CUBLAS_COMPUTE_32F = 68, CUBLAS_COMPUTE_64F = 70, CUBLAS_COMPUTE_32I = 72
} cublasComputeType_t;
typedef enum { CUBLAS_GEMM_DEFAULT = -1, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 } cublasGemmAlgo_t;
typedef enum {
  CUBLAS_POINTER_MODE_HOST = 0,
  CUBLAS_POINTER_MODE_DEVICE = 1,
} cublasPointerMode_t;
typedef enum {
  CUBLAS_DEFAULT_MATH = 0,
  CUBLAS_TENSOR_OP_MATH = 1,
  CUBLAS_PEDANTIC_MATH = 2,
  CUBLAS_TF32_TENSOR_OP_MATH = 3,
} cublasMath_t;

struct cublasContext {
  cudaStream_t stream;
  cublasPointerMode_t pointer_mode;
  cublasMath_t math;
};
typedef struct cublasContext* cublasHandle_t;

#define CUBLAS_VERSION 120400

inline cublasStatus_t cublasCreate(cublasHandle_t* handle) {
  if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
  *handle = new cublasContext{nullptr, CUBLAS_POINTER_MODE_HOST, CUBLAS_DEFAULT_MATH};
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasDestroy(cublasHandle_t handle) {
  delete handle;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetStream(cublasHandle_t h, cudaStream_t s) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  h->stream = s;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetStream(cublasHandle_t h, cudaStream_t* s) {
  if (!h || !s) return CUBLAS_STATUS_INVALID_VALUE;
  *s = h->stream;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetVersion(cublasHandle_t, int* version) {
  if (!version) return CUBLAS_STATUS_INVALID_VALUE;
  *version = CUBLAS_VERSION;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t h, cublasPointerMode_t m) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  h->pointer_mode = m;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetPointerMode(cublasHandle_t h, cublasPointerMode_t* m) {
  if (!h || !m) return CUBLAS_STATUS_INVALID_VALUE;
  *m = h->pointer_mode;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetMathMode(cublasHandle_t h, cublasMath_t m) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  h->math = m;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetMathMode(cublasHandle_t h, cublasMath_t* m) {
  if (!h || !m) return CUBLAS_STATUS_INVALID_VALUE;
  *m = h->math;
  return CUBLAS_STATUS_SUCCESS;
}
inline const char* cublasGetStatusName(cublasStatus_t s) {
  switch (s) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    default: return "CUBLAS_STATUS_ERROR";
  }
}
inline const char* cublasGetStatusString(cublasStatus_t s) { return cublasGetStatusName(s); }

#define CUMOCK_CUBLAS_L3(NAME, T)                                                          \
  inline cublasStatus_t NAME(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, \
                             int m, int n, int k, const T* alpha, const T* A, int lda,     \
                             const T* B, int ldb, const T* beta, T* C, int ldc) {          \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                          \
    if (m < 0 || n < 0 || k < 0 || !alpha || !beta || (!A && k) || (!B && k) || !C)        \
      return CUBLAS_STATUS_INVALID_VALUE;                                                  \
    cumock_blas::gemm<T>(ta != CUBLAS_OP_N, tb != CUBLAS_OP_N, m, n, k, *alpha, A, lda, B, \
                         ldb, *beta, C, ldc);                                              \
    return CUBLAS_STATUS_SUCCESS;                                                          \
  }
CUMOCK_CUBLAS_L3(cublasSgemm, float)
CUMOCK_CUBLAS_L3(cublasDgemm, double)
#undef CUMOCK_CUBLAS_L3

#define CUMOCK_CUBLAS_BATCHED(NAME, T)                                                     \
  inline cublasStatus_t NAME(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, \
                             int m, int n, int k, const T* alpha, const T* A, int lda,     \
                             long long sA, const T* B, int ldb, long long sB,              \
                             const T* beta, T* C, int ldc, long long sC, int batch) {      \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                          \
    for (int b = 0; b < batch; ++b)                                                        \
      cumock_blas::gemm<T>(ta != CUBLAS_OP_N, tb != CUBLAS_OP_N, m, n, k, *alpha,          \
                           A + b * sA, lda, B + b * sB, ldb, *beta, C + b * sC, ldc);      \
    return CUBLAS_STATUS_SUCCESS;                                                          \
  }
CUMOCK_CUBLAS_BATCHED(cublasSgemmStridedBatched, float)
CUMOCK_CUBLAS_BATCHED(cublasDgemmStridedBatched, double)
#undef CUMOCK_CUBLAS_BATCHED

#define CUMOCK_CUBLAS_GEMV(NAME, T)                                                        \
  inline cublasStatus_t NAME(cublasHandle_t h, cublasOperation_t trans, int m, int n,      \
                             const T* alpha, const T* A, int lda, const T* x, int incx,    \
                             const T* beta, T* y, int incy) {                              \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                          \
    cumock_blas::gemv<T>(trans != CUBLAS_OP_N, m, n, *alpha, A, lda, x, incx, *beta, y,    \
                         incy);                                                            \
    return CUBLAS_STATUS_SUCCESS;                                                          \
  }
CUMOCK_CUBLAS_GEMV(cublasSgemv, float)
CUMOCK_CUBLAS_GEMV(cublasDgemv, double)
#undef CUMOCK_CUBLAS_GEMV

#define CUMOCK_CUBLAS_L1(SNAME, DNAME, ...) /* expanded manually below */
inline cublasStatus_t cublasSaxpy(cublasHandle_t h, int n, const float* alpha, const float* x,
                                  int incx, float* y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::axpy<float>(n, *alpha, x, incx, y, incy);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasDaxpy(cublasHandle_t h, int n, const double* alpha,
                                  const double* x, int incx, double* y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::axpy<double>(n, *alpha, x, incx, y, incy);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSdot(cublasHandle_t h, int n, const float* x, int incx,
                                 const float* y, int incy, float* result) {
  if (!h || !result) return CUBLAS_STATUS_INVALID_VALUE;
  *result = cumock_blas::dot<float>(n, x, incx, y, incy);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasDdot(cublasHandle_t h, int n, const double* x, int incx,
                                 const double* y, int incy, double* result) {
  if (!h || !result) return CUBLAS_STATUS_INVALID_VALUE;
  *result = cumock_blas::dot<double>(n, x, incx, y, incy);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSscal(cublasHandle_t h, int n, const float* alpha, float* x,
                                  int incx) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::scal<float>(n, *alpha, x, incx);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasDscal(cublasHandle_t h, int n, const double* alpha, double* x,
                                  int incx) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::scal<double>(n, *alpha, x, incx);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSnrm2(cublasHandle_t h, int n, const float* x, int incx,
                                  float* result) {
  if (!h || !result) return CUBLAS_STATUS_INVALID_VALUE;
  *result = cumock_blas::nrm2<float>(n, x, incx);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasDnrm2(cublasHandle_t h, int n, const double* x, int incx,
                                  double* result) {
  if (!h || !result) return CUBLAS_STATUS_INVALID_VALUE;
  *result = cumock_blas::nrm2<double>(n, x, incx);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSasum(cublasHandle_t h, int n, const float* x, int incx,
                                  float* result) {
  if (!h || !result) return CUBLAS_STATUS_INVALID_VALUE;
  *result = cumock_blas::asum<float>(n, x, incx);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasScopy(cublasHandle_t h, int n, const float* x, int incx, float* y,
                                  int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::copy<float>(n, x, incx, y, incy);
  return CUBLAS_STATUS_SUCCESS;
}

#define CUMOCK_CUBLAS_GEAM(NAME, T)                                                              \
  inline cublasStatus_t NAME(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,       \
                             int m, int n, const T* alpha, const T* A, int lda, const T* beta,   \
                             const T* B, int ldb, T* C, int ldc) {                               \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                                \
    cumock_blas::geam<T>(ta != CUBLAS_OP_N, tb != CUBLAS_OP_N, m, n, *alpha, A, lda, *beta, B,   \
                         ldb, C, ldc);                                                           \
    return CUBLAS_STATUS_SUCCESS;                                                                \
  }
CUMOCK_CUBLAS_GEAM(cublasSgeam, float)
CUMOCK_CUBLAS_GEAM(cublasDgeam, double)
#undef CUMOCK_CUBLAS_GEAM

#define CUMOCK_CUBLAS_GER(NAME, T)                                                               \
  inline cublasStatus_t NAME(cublasHandle_t h, int m, int n, const T* alpha, const T* x,         \
                             int incx, const T* y, int incy, T* A, int lda) {                    \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                                \
    cumock_blas::ger<T>(m, n, *alpha, x, incx, y, incy, A, lda);                                 \
    return CUBLAS_STATUS_SUCCESS;                                                                \
  }
CUMOCK_CUBLAS_GER(cublasSger, float)
CUMOCK_CUBLAS_GER(cublasDger, double)
#undef CUMOCK_CUBLAS_GER

#define CUMOCK_CUBLAS_SYRK(NAME, T)                                                              \
  inline cublasStatus_t NAME(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t trans,   \
                             int n, int k, const T* alpha, const T* A, int lda, const T* beta,   \
                             T* C, int ldc) {                                                    \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                                \
    cumock_blas::syrk<T>(uplo == CUBLAS_FILL_MODE_LOWER, trans != CUBLAS_OP_N, n, k, *alpha, A,  \
                         lda, *beta, C, ldc);                                                    \
    return CUBLAS_STATUS_SUCCESS;                                                                \
  }
CUMOCK_CUBLAS_SYRK(cublasSsyrk, float)
CUMOCK_CUBLAS_SYRK(cublasDsyrk, double)
#undef CUMOCK_CUBLAS_SYRK

#define CUMOCK_CUBLAS_TRSM(NAME, T)                                                              \
  inline cublasStatus_t NAME(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,     \
                             cublasOperation_t trans, cublasDiagType_t diag, int m, int n,        \
                             const T* alpha, const T* A, int lda, T* B, int ldb) {               \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                                \
    cumock_blas::trsm<T>(side == CUBLAS_SIDE_LEFT, uplo == CUBLAS_FILL_MODE_LOWER,               \
                         trans != CUBLAS_OP_N, diag == CUBLAS_DIAG_UNIT, m, n, *alpha, A, lda,   \
                         B, ldb);                                                                \
    return CUBLAS_STATUS_SUCCESS;                                                                \
  }
CUMOCK_CUBLAS_TRSM(cublasStrsm, float)
CUMOCK_CUBLAS_TRSM(cublasDtrsm, double)
#undef CUMOCK_CUBLAS_TRSM

#define CUMOCK_CUBLAS_GEMM_BATCHED(NAME, T)                                                      \
  inline cublasStatus_t NAME(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,       \
                             int m, int n, int k, const T* alpha, const T* const Aarray[],       \
                             int lda, const T* const Barray[], int ldb, const T* beta,           \
                             T* const Carray[], int ldc, int batch) {                            \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                                \
    for (int b = 0; b < batch; ++b)                                                              \
      cumock_blas::gemm<T>(ta != CUBLAS_OP_N, tb != CUBLAS_OP_N, m, n, k, *alpha, Aarray[b],     \
                           lda, Barray[b], ldb, *beta, Carray[b], ldc);                          \
    return CUBLAS_STATUS_SUCCESS;                                                                \
  }
CUMOCK_CUBLAS_GEMM_BATCHED(cublasSgemmBatched, float)
CUMOCK_CUBLAS_GEMM_BATCHED(cublasDgemmBatched, double)
#undef CUMOCK_CUBLAS_GEMM_BATCHED

// Mixed-precision entry point; the F32/F64 same-type paths (by far the common
// ones) run, others report unsupported rather than silently mis-typing.
inline cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                   int m, int n, int k, const void* alpha, const void* A,
                                   cudaDataType Atype, int lda, const void* B, cudaDataType Btype,
                                   int ldb, const void* beta, void* C, cudaDataType Ctype,
                                   int ldc, cublasComputeType_t, cublasGemmAlgo_t) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (Atype == CUDA_R_32F && Btype == CUDA_R_32F && Ctype == CUDA_R_32F) {
    cumock_blas::gemm<float>(ta != CUBLAS_OP_N, tb != CUBLAS_OP_N, m, n, k, *(const float*)alpha,
                             (const float*)A, lda, (const float*)B, ldb, *(const float*)beta,
                             (float*)C, ldc);
    return CUBLAS_STATUS_SUCCESS;
  }
  if (Atype == CUDA_R_64F && Btype == CUDA_R_64F && Ctype == CUDA_R_64F) {
    cumock_blas::gemm<double>(ta != CUBLAS_OP_N, tb != CUBLAS_OP_N, m, n, k,
                              *(const double*)alpha, (const double*)A, lda, (const double*)B, ldb,
                              *(const double*)beta, (double*)C, ldc);
    return CUBLAS_STATUS_SUCCESS;
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}
