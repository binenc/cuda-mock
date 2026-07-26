// cusparse_shim.cpp — mock libcusparse.so.12 for the cuda-mock appliance.
//
// Compiled against NVIDIA's real cusparse.h, so prototypes/enums match the ABI.
// Implements the generic API subset modern code uses: CSR SpMat + dense
// vec/mat descriptors, SpMV (N/T) and SpMM in float/double, running on the
// host CPU via the shared sparse_core.
//
// Build: g++ -shared -fPIC -O2 -std=c++17 -I/usr/local/cuda/include \
//        cusparse_shim.cpp -o libcusparse.so.12 -Wl,-soname,libcusparse.so.12

// The real header declares these handles opaque; complete them here.
struct cusparseContext {
  void* stream;
};
struct cusparseSpMatDescr {
  long long rows, cols, nnz;
  void *row_offsets, *col_ind, *values;
  int offset_type, ind_type, base, value_type;
};
struct cusparseDnVecDescr {
  long long size;
  void* values;
  int value_type;
};
struct cusparseDnMatDescr {
  long long rows, cols, ld;
  void* values;
  int value_type, order;
};

#include <cusparse.h>

#include <cstdio>
#include <cstring>
#include <mutex>

#include "sparse_core.h"

namespace {
void banner() {
  static std::once_flag once;
  std::call_once(once, [] {
    const char* q = getenv("CUMOCK_QUIET");
    if (q && *q && strcmp(q, "0") != 0) return;
    fprintf(stderr, "[cumock appliance] mock libcusparse — sparse math on the host CPU\n");
  });
}

bool do_spmv(cusparseOperation_t op, const void* alpha, const cusparseSpMatDescr* A,
             const cusparseDnVecDescr* X, const void* beta, cusparseDnVecDescr* Y) {
  int base = (A->base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
  bool tr = (op != CUSPARSE_OPERATION_NON_TRANSPOSE);
  if (A->value_type == CUDA_R_32F) {
    float a = *(const float*)alpha, b = *(const float*)beta;
    const float* v = (const float*)A->values;
    const float* x = (const float*)X->values;
    float* y = (float*)Y->values;
    if (A->ind_type == CUSPARSE_INDEX_32I) {
      auto* ro = (const int*)A->row_offsets;
      auto* ci = (const int*)A->col_ind;
      if (tr) cumock_sparse::csr_spmv_transpose(A->rows, A->cols, a, ro, ci, v, x, b, y, base);
      else cumock_sparse::csr_spmv(A->rows, a, ro, ci, v, x, b, y, base);
    } else {
      auto* ro = (const long long*)A->row_offsets;
      auto* ci = (const long long*)A->col_ind;
      if (tr) cumock_sparse::csr_spmv_transpose(A->rows, A->cols, a, ro, ci, v, x, b, y, base);
      else cumock_sparse::csr_spmv(A->rows, a, ro, ci, v, x, b, y, base);
    }
    return true;
  }
  if (A->value_type == CUDA_R_64F) {
    double a = *(const double*)alpha, b = *(const double*)beta;
    const double* v = (const double*)A->values;
    const double* x = (const double*)X->values;
    double* y = (double*)Y->values;
    if (A->ind_type == CUSPARSE_INDEX_32I) {
      auto* ro = (const int*)A->row_offsets;
      auto* ci = (const int*)A->col_ind;
      if (tr) cumock_sparse::csr_spmv_transpose(A->rows, A->cols, a, ro, ci, v, x, b, y, base);
      else cumock_sparse::csr_spmv(A->rows, a, ro, ci, v, x, b, y, base);
    } else {
      auto* ro = (const long long*)A->row_offsets;
      auto* ci = (const long long*)A->col_ind;
      if (tr) cumock_sparse::csr_spmv_transpose(A->rows, A->cols, a, ro, ci, v, x, b, y, base);
      else cumock_sparse::csr_spmv(A->rows, a, ro, ci, v, x, b, y, base);
    }
    return true;
  }
  return false;
}
}  // namespace

extern "C" {

cusparseStatus_t cusparseCreate(cusparseHandle_t* h) {
  banner();
  if (!h) return CUSPARSE_STATUS_INVALID_VALUE;
  *h = new cusparseContext{nullptr};
  return CUSPARSE_STATUS_SUCCESS;
}
cusparseStatus_t cusparseDestroy(cusparseHandle_t h) {
  delete h;
  return CUSPARSE_STATUS_SUCCESS;
}
cusparseStatus_t cusparseSetStream(cusparseHandle_t h, cudaStream_t s) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  h->stream = (void*)s;
  return CUSPARSE_STATUS_SUCCESS;
}
cusparseStatus_t cusparseGetVersion(cusparseHandle_t, int* v) {
  if (v) *v = 12040;
  return CUSPARSE_STATUS_SUCCESS;
}
const char* cusparseGetErrorString(cusparseStatus_t s) {
  return s == CUSPARSE_STATUS_SUCCESS ? "CUSPARSE_STATUS_SUCCESS" : "CUSPARSE_STATUS_ERROR";
}

cusparseStatus_t cusparseCreateCsr(cusparseSpMatDescr_t* d, int64_t rows, int64_t cols,
                                   int64_t nnz, void* csrRowOffsets, void* csrColInd,
                                   void* csrValues, cusparseIndexType_t offType,
                                   cusparseIndexType_t indType, cusparseIndexBase_t base,
                                   cudaDataType valueType) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  *d = new cusparseSpMatDescr{rows,      cols,          nnz,        csrRowOffsets,
                              csrColInd, csrValues,     (int)offType, (int)indType,
                              (int)base, (int)valueType};
  return CUSPARSE_STATUS_SUCCESS;
}
cusparseStatus_t cusparseDestroySpMat(cusparseConstSpMatDescr_t d) {
  delete const_cast<cusparseSpMatDescr*>(d);
  return CUSPARSE_STATUS_SUCCESS;
}
cusparseStatus_t cusparseCreateDnVec(cusparseDnVecDescr_t* d, int64_t size, void* values,
                                     cudaDataType valueType) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  *d = new cusparseDnVecDescr{size, values, (int)valueType};
  return CUSPARSE_STATUS_SUCCESS;
}
cusparseStatus_t cusparseDestroyDnVec(cusparseConstDnVecDescr_t d) {
  delete const_cast<cusparseDnVecDescr*>(d);
  return CUSPARSE_STATUS_SUCCESS;
}
cusparseStatus_t cusparseCreateDnMat(cusparseDnMatDescr_t* d, int64_t rows, int64_t cols,
                                     int64_t ld, void* values, cudaDataType valueType,
                                     cusparseOrder_t order) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  *d = new cusparseDnMatDescr{rows, cols, ld, values, (int)valueType, (int)order};
  return CUSPARSE_STATUS_SUCCESS;
}
cusparseStatus_t cusparseDestroyDnMat(cusparseConstDnMatDescr_t d) {
  delete const_cast<cusparseDnMatDescr*>(d);
  return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpMV_bufferSize(cusparseHandle_t, cusparseOperation_t, const void*,
                                         cusparseConstSpMatDescr_t, cusparseConstDnVecDescr_t,
                                         const void*, cusparseDnVecDescr_t, cudaDataType,
                                         cusparseSpMVAlg_t, size_t* bufferSize) {
  if (bufferSize) *bufferSize = 0;
  return CUSPARSE_STATUS_SUCCESS;
}
cusparseStatus_t cusparseSpMV(cusparseHandle_t h, cusparseOperation_t opA, const void* alpha,
                              cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX,
                              const void* beta, cusparseDnVecDescr_t vecY, cudaDataType,
                              cusparseSpMVAlg_t, void*) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!matA || !vecX || !vecY || !alpha || !beta) return CUSPARSE_STATUS_INVALID_VALUE;
  return do_spmv(opA, alpha, matA, vecX, beta, vecY) ? CUSPARSE_STATUS_SUCCESS
                                                     : CUSPARSE_STATUS_NOT_SUPPORTED;
}
cusparseStatus_t cusparseSpMM_bufferSize(cusparseHandle_t, cusparseOperation_t,
                                         cusparseOperation_t, const void*,
                                         cusparseConstSpMatDescr_t, cusparseConstDnMatDescr_t,
                                         const void*, cusparseDnMatDescr_t, cudaDataType,
                                         cusparseSpMMAlg_t, size_t* bufferSize) {
  if (bufferSize) *bufferSize = 0;
  return CUSPARSE_STATUS_SUCCESS;
}
cusparseStatus_t cusparseSpMM(cusparseHandle_t h, cusparseOperation_t, cusparseOperation_t,
                              const void* alpha, cusparseConstSpMatDescr_t matA,
                              cusparseConstDnMatDescr_t matB, const void* beta,
                              cusparseDnMatDescr_t matC, cudaDataType, cusparseSpMMAlg_t,
                              void*) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!matA || !matB || !matC) return CUSPARSE_STATUS_INVALID_VALUE;
  if (matA->value_type != CUDA_R_32F || matA->ind_type != CUSPARSE_INDEX_32I)
    return CUSPARSE_STATUS_NOT_SUPPORTED;
  int base = (matA->base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
  cumock_sparse::csr_spmm(matA->rows, matC->cols, *(const float*)alpha,
                          (const int*)matA->row_offsets, (const int*)matA->col_ind,
                          (const float*)matA->values, (const float*)matB->values, matB->ld,
                          *(const float*)beta, (float*)matC->values, matC->ld, base);
  return CUSPARSE_STATUS_SUCCESS;
}
}  // extern "C"
