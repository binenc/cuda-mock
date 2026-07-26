// cusparse.h — cumock's native mock of the cuSPARSE **generic API** (the one
// modern CUDA code uses): CSR sparse matrices, dense vectors/matrices, SpMV and
// SpMM in float/double. Enum values and signatures match the real library.
#pragma once

#include <cstdint>

#include "cuda_runtime.h"
#include "cumock/sparse_core.h"

typedef enum {
  CUSPARSE_STATUS_SUCCESS = 0,
  CUSPARSE_STATUS_NOT_INITIALIZED = 1,
  CUSPARSE_STATUS_ALLOC_FAILED = 2,
  CUSPARSE_STATUS_INVALID_VALUE = 3,
  CUSPARSE_STATUS_ARCH_MISMATCH = 4,
  CUSPARSE_STATUS_EXECUTION_FAILED = 6,
  CUSPARSE_STATUS_INTERNAL_ERROR = 7,
  CUSPARSE_STATUS_NOT_SUPPORTED = 10,
} cusparseStatus_t;

typedef enum {
  CUSPARSE_OPERATION_NON_TRANSPOSE = 0,
  CUSPARSE_OPERATION_TRANSPOSE = 1,
  CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE = 2,
} cusparseOperation_t;

typedef enum { CUSPARSE_INDEX_16U = 1, CUSPARSE_INDEX_32I = 2, CUSPARSE_INDEX_64I = 3 } cusparseIndexType_t;
typedef enum { CUSPARSE_INDEX_BASE_ZERO = 0, CUSPARSE_INDEX_BASE_ONE = 1 } cusparseIndexBase_t;
typedef enum { CUSPARSE_ORDER_COL = 1, CUSPARSE_ORDER_ROW = 2 } cusparseOrder_t;
typedef enum {
  CUSPARSE_SPMV_ALG_DEFAULT = 0,
  CUSPARSE_SPMV_CSR_ALG1 = 2,
  CUSPARSE_SPMV_CSR_ALG2 = 3,
} cusparseSpMVAlg_t;
typedef enum {
  CUSPARSE_SPMM_ALG_DEFAULT = 0,
  CUSPARSE_SPMM_CSR_ALG1 = 4,
} cusparseSpMMAlg_t;

#ifndef CUMOCK_CUDA_DATATYPE
#define CUMOCK_CUDA_DATATYPE
typedef enum cudaDataType_t {
  CUDA_R_16F = 2, CUDA_R_32F = 0, CUDA_R_64F = 1, CUDA_R_8I = 3, CUDA_R_32I = 10, CUDA_R_16BF = 14
} cudaDataType;
#endif

struct cusparseContext { cudaStream_t stream; };
typedef struct cusparseContext* cusparseHandle_t;

struct cusparseSpMatDescr {
  int64_t rows, cols, nnz;
  void *row_offsets, *col_ind, *values;
  cusparseIndexType_t offset_type, ind_type;
  cusparseIndexBase_t base;
  cudaDataType value_type;
};
typedef struct cusparseSpMatDescr* cusparseSpMatDescr_t;
typedef struct cusparseSpMatDescr const* cusparseConstSpMatDescr_t;

struct cusparseDnVecDescr {
  int64_t size;
  void* values;
  cudaDataType value_type;
};
typedef struct cusparseDnVecDescr* cusparseDnVecDescr_t;
typedef struct cusparseDnVecDescr const* cusparseConstDnVecDescr_t;

struct cusparseDnMatDescr {
  int64_t rows, cols, ld;
  void* values;
  cudaDataType value_type;
  cusparseOrder_t order;
};
typedef struct cusparseDnMatDescr* cusparseDnMatDescr_t;
typedef struct cusparseDnMatDescr const* cusparseConstDnMatDescr_t;

inline cusparseStatus_t cusparseCreate(cusparseHandle_t* h) {
  if (!h) return CUSPARSE_STATUS_INVALID_VALUE;
  *h = new cusparseContext{nullptr};
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDestroy(cusparseHandle_t h) {
  delete h;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSetStream(cusparseHandle_t h, cudaStream_t s) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  h->stream = s;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseGetVersion(cusparseHandle_t, int* v) {
  if (!v) return CUSPARSE_STATUS_INVALID_VALUE;
  *v = 12040;
  return CUSPARSE_STATUS_SUCCESS;
}
inline const char* cusparseGetErrorString(cusparseStatus_t s) {
  return s == CUSPARSE_STATUS_SUCCESS ? "CUSPARSE_STATUS_SUCCESS" : "CUSPARSE_STATUS_ERROR";
}

inline cusparseStatus_t cusparseCreateCsr(cusparseSpMatDescr_t* d, int64_t rows, int64_t cols,
                                          int64_t nnz, void* csrRowOffsets, void* csrColInd,
                                          void* csrValues, cusparseIndexType_t offType,
                                          cusparseIndexType_t indType, cusparseIndexBase_t base,
                                          cudaDataType valueType) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  *d = new cusparseSpMatDescr{rows, cols, nnz, csrRowOffsets, csrColInd,
                              csrValues, offType, indType, base, valueType};
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDestroySpMat(cusparseConstSpMatDescr_t d) {
  delete const_cast<cusparseSpMatDescr_t>(d);
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCreateDnVec(cusparseDnVecDescr_t* d, int64_t size, void* values,
                                            cudaDataType valueType) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  *d = new cusparseDnVecDescr{size, values, valueType};
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDestroyDnVec(cusparseConstDnVecDescr_t d) {
  delete const_cast<cusparseDnVecDescr_t>(d);
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCreateDnMat(cusparseDnMatDescr_t* d, int64_t rows, int64_t cols,
                                            int64_t ld, void* values, cudaDataType valueType,
                                            cusparseOrder_t order) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  *d = new cusparseDnMatDescr{rows, cols, ld, values, valueType, order};
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDestroyDnMat(cusparseConstDnMatDescr_t d) {
  delete const_cast<cusparseDnMatDescr_t>(d);
  return CUSPARSE_STATUS_SUCCESS;
}

namespace cumock_sparse_detail {
// Dispatch on value type + index width; returns false if unsupported.
inline bool spmv(cusparseOperation_t op, const void* alpha, const cusparseSpMatDescr* A,
                 const cusparseDnVecDescr* X, const void* beta, cusparseDnVecDescr* Y) {
  int base = (A->base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
  bool tr = (op != CUSPARSE_OPERATION_NON_TRANSPOSE);
  if (A->value_type == CUDA_R_32F) {
    float a = *(const float*)alpha, b = *(const float*)beta;
    const float* v = (const float*)A->values;
    const float* x = (const float*)X->values;
    float* y = (float*)Y->values;
    if (A->ind_type == CUSPARSE_INDEX_32I) {
      const int32_t* ro = (const int32_t*)A->row_offsets;
      const int32_t* ci = (const int32_t*)A->col_ind;
      if (tr) cumock_sparse::csr_spmv_transpose(A->rows, A->cols, a, ro, ci, v, x, b, y, base);
      else cumock_sparse::csr_spmv(A->rows, a, ro, ci, v, x, b, y, base);
      return true;
    }
    const int64_t* ro = (const int64_t*)A->row_offsets;
    const int64_t* ci = (const int64_t*)A->col_ind;
    if (tr) cumock_sparse::csr_spmv_transpose(A->rows, A->cols, a, ro, ci, v, x, b, y, base);
    else cumock_sparse::csr_spmv(A->rows, a, ro, ci, v, x, b, y, base);
    return true;
  }
  if (A->value_type == CUDA_R_64F) {
    double a = *(const double*)alpha, b = *(const double*)beta;
    const double* v = (const double*)A->values;
    const double* x = (const double*)X->values;
    double* y = (double*)Y->values;
    if (A->ind_type == CUSPARSE_INDEX_32I) {
      const int32_t* ro = (const int32_t*)A->row_offsets;
      const int32_t* ci = (const int32_t*)A->col_ind;
      if (tr) cumock_sparse::csr_spmv_transpose(A->rows, A->cols, a, ro, ci, v, x, b, y, base);
      else cumock_sparse::csr_spmv(A->rows, a, ro, ci, v, x, b, y, base);
      return true;
    }
    const int64_t* ro = (const int64_t*)A->row_offsets;
    const int64_t* ci = (const int64_t*)A->col_ind;
    if (tr) cumock_sparse::csr_spmv_transpose(A->rows, A->cols, a, ro, ci, v, x, b, y, base);
    else cumock_sparse::csr_spmv(A->rows, a, ro, ci, v, x, b, y, base);
    return true;
  }
  return false;
}
inline bool spmm(const void* alpha, const cusparseSpMatDescr* A, const cusparseDnMatDescr* B,
                 const void* beta, cusparseDnMatDescr* C) {
  int base = (A->base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
  if (A->value_type != CUDA_R_32F || A->ind_type != CUSPARSE_INDEX_32I) return false;
  cumock_sparse::csr_spmm(A->rows, C->cols, *(const float*)alpha,
                          (const int32_t*)A->row_offsets, (const int32_t*)A->col_ind,
                          (const float*)A->values, (const float*)B->values, B->ld,
                          *(const float*)beta, (float*)C->values, C->ld, base);
  return true;
}
}  // namespace cumock_sparse_detail

inline cusparseStatus_t cusparseSpMV_bufferSize(cusparseHandle_t, cusparseOperation_t,
                                                const void*, cusparseConstSpMatDescr_t,
                                                cusparseConstDnVecDescr_t, const void*,
                                                cusparseDnVecDescr_t, cudaDataType,
                                                cusparseSpMVAlg_t, size_t* bufferSize) {
  if (bufferSize) *bufferSize = 0;  // the CPU path needs no scratch
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpMV(cusparseHandle_t h, cusparseOperation_t opA,
                                     const void* alpha, cusparseConstSpMatDescr_t matA,
                                     cusparseConstDnVecDescr_t vecX, const void* beta,
                                     cusparseDnVecDescr_t vecY, cudaDataType,
                                     cusparseSpMVAlg_t, void*) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!matA || !vecX || !vecY || !alpha || !beta) return CUSPARSE_STATUS_INVALID_VALUE;
  return cumock_sparse_detail::spmv(opA, alpha, matA, vecX, beta, vecY)
             ? CUSPARSE_STATUS_SUCCESS
             : CUSPARSE_STATUS_NOT_SUPPORTED;
}
inline cusparseStatus_t cusparseSpMM_bufferSize(cusparseHandle_t, cusparseOperation_t,
                                                cusparseOperation_t, const void*,
                                                cusparseConstSpMatDescr_t,
                                                cusparseConstDnMatDescr_t, const void*,
                                                cusparseDnMatDescr_t, cudaDataType,
                                                cusparseSpMMAlg_t, size_t* bufferSize) {
  if (bufferSize) *bufferSize = 0;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpMM(cusparseHandle_t h, cusparseOperation_t,
                                     cusparseOperation_t, const void* alpha,
                                     cusparseConstSpMatDescr_t matA,
                                     cusparseConstDnMatDescr_t matB, const void* beta,
                                     cusparseDnMatDescr_t matC, cudaDataType,
                                     cusparseSpMMAlg_t, void*) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!matA || !matB || !matC) return CUSPARSE_STATUS_INVALID_VALUE;
  return cumock_sparse_detail::spmm(alpha, matA, matB, beta, matC)
             ? CUSPARSE_STATUS_SUCCESS
             : CUSPARSE_STATUS_NOT_SUPPORTED;
}
