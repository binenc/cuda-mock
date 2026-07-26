// cublas_shim.cpp — mock libcublas.so.12 for the cuda-mock appliance.
//
// Compiled against NVIDIA's real cublas_v2.h, so prototypes and enums match
// the real ABI (the header maps cublasSgemm -> cublasSgemm_v2 etc., so these
// definitions export the versioned symbols binaries actually call). "Device"
// pointers are host pointers under the mock runtime, so the math runs
// directly on them via the shared blas_core.
//
// Build: g++ -shared -fPIC -O2 -std=c++17 -I/usr/local/cuda/include \
//        cublas_shim.cpp -o libcublas.so.12 -Wl,-soname,libcublas.so.12

#include <cublas_v2.h>

#include <cstdio>
#include <cstring>
#include <mutex>

#include "blas_core.h"

struct cublasContext {
  cudaStream_t stream;
  cublasPointerMode_t pointer_mode;
  cublasMath_t math;
};

namespace {
void banner() {
  static std::once_flag once;
  std::call_once(once, [] {
    const char* q = getenv("CUMOCK_QUIET");
    if (q && *q && strcmp(q, "0") != 0) return;
    fprintf(stderr, "[cumock appliance] mock libcublas — BLAS runs on the host CPU\n");
  });
}
}  // namespace

extern "C" {

cublasStatus_t cublasCreate(cublasHandle_t* handle) {
  banner();
  if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
  *handle = new cublasContext{nullptr, CUBLAS_POINTER_MODE_HOST, CUBLAS_DEFAULT_MATH};
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDestroy(cublasHandle_t handle) {
  delete handle;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetStream(cublasHandle_t h, cudaStream_t s) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  h->stream = s;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetStream(cublasHandle_t h, cudaStream_t* s) {
  if (!h || !s) return CUBLAS_STATUS_INVALID_VALUE;
  *s = h->stream;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetVersion(cublasHandle_t, int* version) {
  if (!version) return CUBLAS_STATUS_INVALID_VALUE;
  *version = CUBLAS_VERSION;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetPointerMode(cublasHandle_t h, cublasPointerMode_t m) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  h->pointer_mode = m;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetPointerMode(cublasHandle_t h, cublasPointerMode_t* m) {
  if (!h || !m) return CUBLAS_STATUS_INVALID_VALUE;
  *m = h->pointer_mode;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetMathMode(cublasHandle_t h, cublasMath_t m) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  h->math = m;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetMathMode(cublasHandle_t h, cublasMath_t* m) {
  if (!h || !m) return CUBLAS_STATUS_INVALID_VALUE;
  *m = h->math;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetWorkspace(cublasHandle_t h, void*, size_t) {
  return h ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_INITIALIZED;
}
const char* cublasGetStatusName(cublasStatus_t s) {
  switch (s) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    default: return "CUBLAS_STATUS_ERROR";
  }
}
const char* cublasGetStatusString(cublasStatus_t s) { return cublasGetStatusName(s); }

cublasStatus_t cublasSetVector(int n, int elemSize, const void* x, int incx, void* y,
                               int incy) {
  for (int i = 0; i < n; ++i)
    memcpy((char*)y + (size_t)i * incy * elemSize, (const char*)x + (size_t)i * incx * elemSize,
           elemSize);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetVector(int n, int elemSize, const void* x, int incx, void* y,
                               int incy) {
  return cublasSetVector(n, elemSize, x, incx, y, incy);
}
cublasStatus_t cublasSetMatrix(int rows, int cols, int elemSize, const void* A, int lda,
                               void* B, int ldb) {
  for (int j = 0; j < cols; ++j)
    memcpy((char*)B + (size_t)j * ldb * elemSize, (const char*)A + (size_t)j * lda * elemSize,
           (size_t)rows * elemSize);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetMatrix(int rows, int cols, int elemSize, const void* A, int lda,
                               void* B, int ldb) {
  return cublasSetMatrix(rows, cols, elemSize, A, lda, B, ldb);
}

cublasStatus_t cublasSgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                           int m, int n, int k, const float* alpha, const float* A, int lda,
                           const float* B, int ldb, const float* beta, float* C, int ldc) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || k < 0 || !alpha || !beta || !C) return CUBLAS_STATUS_INVALID_VALUE;
  cumock_blas::gemm<float>(ta != CUBLAS_OP_N, tb != CUBLAS_OP_N, m, n, k, *alpha, A, lda, B,
                           ldb, *beta, C, ldc);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                           int m, int n, int k, const double* alpha, const double* A, int lda,
                           const double* B, int ldb, const double* beta, double* C, int ldc) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::gemm<double>(ta != CUBLAS_OP_N, tb != CUBLAS_OP_N, m, n, k, *alpha, A, lda, B,
                            ldb, *beta, C, ldc);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta,
                                         cublasOperation_t tb, int m, int n, int k,
                                         const float* alpha, const float* A, int lda,
                                         long long sA, const float* B, int ldb, long long sB,
                                         const float* beta, float* C, int ldc, long long sC,
                                         int batch) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  for (int b = 0; b < batch; ++b)
    cumock_blas::gemm<float>(ta != CUBLAS_OP_N, tb != CUBLAS_OP_N, m, n, k, *alpha, A + b * sA,
                             lda, B + b * sB, ldb, *beta, C + b * sC, ldc);
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSgemv(cublasHandle_t h, cublasOperation_t trans, int m, int n,
                           const float* alpha, const float* A, int lda, const float* x,
                           int incx, const float* beta, float* y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::gemv<float>(trans != CUBLAS_OP_N, m, n, *alpha, A, lda, x, incx, *beta, y, incy);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDgemv(cublasHandle_t h, cublasOperation_t trans, int m, int n,
                           const double* alpha, const double* A, int lda, const double* x,
                           int incx, const double* beta, double* y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::gemv<double>(trans != CUBLAS_OP_N, m, n, *alpha, A, lda, x, incx, *beta, y,
                            incy);
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSaxpy(cublasHandle_t h, int n, const float* alpha, const float* x,
                           int incx, float* y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::axpy<float>(n, *alpha, x, incx, y, incy);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDaxpy(cublasHandle_t h, int n, const double* alpha, const double* x,
                           int incx, double* y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::axpy<double>(n, *alpha, x, incx, y, incy);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSdot(cublasHandle_t h, int n, const float* x, int incx, const float* y,
                          int incy, float* result) {
  if (!h || !result) return CUBLAS_STATUS_INVALID_VALUE;
  *result = cumock_blas::dot<float>(n, x, incx, y, incy);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDdot(cublasHandle_t h, int n, const double* x, int incx, const double* y,
                          int incy, double* result) {
  if (!h || !result) return CUBLAS_STATUS_INVALID_VALUE;
  *result = cumock_blas::dot<double>(n, x, incx, y, incy);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSscal(cublasHandle_t h, int n, const float* alpha, float* x, int incx) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::scal<float>(n, *alpha, x, incx);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDscal(cublasHandle_t h, int n, const double* alpha, double* x, int incx) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::scal<double>(n, *alpha, x, incx);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSnrm2(cublasHandle_t h, int n, const float* x, int incx, float* result) {
  if (!h || !result) return CUBLAS_STATUS_INVALID_VALUE;
  *result = cumock_blas::nrm2<float>(n, x, incx);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDnrm2(cublasHandle_t h, int n, const double* x, int incx,
                           double* result) {
  if (!h || !result) return CUBLAS_STATUS_INVALID_VALUE;
  *result = cumock_blas::nrm2<double>(n, x, incx);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSasum(cublasHandle_t h, int n, const float* x, int incx, float* result) {
  if (!h || !result) return CUBLAS_STATUS_INVALID_VALUE;
  *result = cumock_blas::asum<float>(n, x, incx);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasScopy(cublasHandle_t h, int n, const float* x, int incx, float* y,
                           int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  cumock_blas::copy<float>(n, x, incx, y, incy);
  return CUBLAS_STATUS_SUCCESS;
}

#define SHIM_GEAM(NAME, T)                                                                       \
  cublasStatus_t NAME(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,       \
                      int n, const T* alpha, const T* A, int lda, const T* beta, const T* B,     \
                      int ldb, T* C, int ldc) {                                                  \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                                \
    cumock_blas::geam<T>(ta != CUBLAS_OP_N, tb != CUBLAS_OP_N, m, n, *alpha, A, lda, *beta, B,   \
                         ldb, C, ldc);                                                           \
    return CUBLAS_STATUS_SUCCESS;                                                                \
  }
SHIM_GEAM(cublasSgeam, float)
SHIM_GEAM(cublasDgeam, double)

#define SHIM_GER(NAME, T)                                                                        \
  cublasStatus_t NAME(cublasHandle_t h, int m, int n, const T* alpha, const T* x, int incx,      \
                      const T* y, int incy, T* A, int lda) {                                     \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                                \
    cumock_blas::ger<T>(m, n, *alpha, x, incx, y, incy, A, lda);                                 \
    return CUBLAS_STATUS_SUCCESS;                                                                \
  }
SHIM_GER(cublasSger_v2, float)
SHIM_GER(cublasDger_v2, double)

#define SHIM_SYRK(NAME, T)                                                                       \
  cublasStatus_t NAME(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t trans, int n,   \
                      int k, const T* alpha, const T* A, int lda, const T* beta, T* C,           \
                      int ldc) {                                                                 \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                                \
    cumock_blas::syrk<T>(uplo == CUBLAS_FILL_MODE_LOWER, trans != CUBLAS_OP_N, n, k, *alpha, A,  \
                         lda, *beta, C, ldc);                                                    \
    return CUBLAS_STATUS_SUCCESS;                                                                \
  }
SHIM_SYRK(cublasSsyrk_v2, float)
SHIM_SYRK(cublasDsyrk_v2, double)

#define SHIM_TRSM(NAME, T)                                                                       \
  cublasStatus_t NAME(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,            \
                      cublasOperation_t trans, cublasDiagType_t diag, int m, int n,              \
                      const T* alpha, const T* A, int lda, T* B, int ldb) {                      \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                                \
    cumock_blas::trsm<T>(side == CUBLAS_SIDE_LEFT, uplo == CUBLAS_FILL_MODE_LOWER,               \
                         trans != CUBLAS_OP_N, diag == CUBLAS_DIAG_UNIT, m, n, *alpha, A, lda,   \
                         B, ldb);                                                                \
    return CUBLAS_STATUS_SUCCESS;                                                                \
  }
SHIM_TRSM(cublasStrsm_v2, float)
SHIM_TRSM(cublasDtrsm_v2, double)

#define SHIM_GEMM_BATCHED(NAME, T)                                                               \
  cublasStatus_t NAME(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,       \
                      int n, int k, const T* alpha, const T* const Aarray[], int lda,            \
                      const T* const Barray[], int ldb, const T* beta, T* const Carray[],        \
                      int ldc, int batch) {                                                      \
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;                                                \
    for (int b = 0; b < batch; ++b)                                                              \
      cumock_blas::gemm<T>(ta != CUBLAS_OP_N, tb != CUBLAS_OP_N, m, n, k, *alpha, Aarray[b],     \
                           lda, Barray[b], ldb, *beta, Carray[b], ldc);                          \
    return CUBLAS_STATUS_SUCCESS;                                                                \
  }
SHIM_GEMM_BATCHED(cublasSgemmBatched, float)
SHIM_GEMM_BATCHED(cublasDgemmBatched, double)

cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,
                            int n, int k, const void* alpha, const void* A, cudaDataType Atype,
                            int lda, const void* B, cudaDataType Btype, int ldb, const void* beta,
                            void* C, cudaDataType Ctype, int ldc, cublasComputeType_t,
                            cublasGemmAlgo_t) {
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

}  // extern "C"
