// cusparse_test — real nvcc + -lcusparse against the mock libcusparse.so.12.
#include <cuda_runtime.h>
#include <cusparse.h>

#include <cmath>
#include <cstdio>

#define CK(c) do { if (!(c)) { printf("FAIL %d\n", __LINE__); return 1; } } while (0)

int main() {
  cusparseHandle_t h;
  CK(cusparseCreate(&h) == CUSPARSE_STATUS_SUCCESS);

  // [ 1 0 2 0 ; 0 3 0 0 ; 4 0 5 6 ; 0 0 0 7 ]
  const int m = 4, n = 4, nnz = 7;
  int hRow[5] = {0, 2, 3, 6, 7};
  int hCol[7] = {0, 2, 1, 0, 2, 3, 3};
  float hVal[7] = {1, 2, 3, 4, 5, 6, 7};
  float dense[4][4] = {{1, 0, 2, 0}, {0, 3, 0, 0}, {4, 0, 5, 6}, {0, 0, 0, 7}};
  float hX[4] = {1, 2, 3, 4};

  int *dRow, *dCol;
  float *dVal, *dX, *dY;
  CK(cudaMalloc(&dRow, sizeof(hRow)) == cudaSuccess);
  CK(cudaMalloc(&dCol, sizeof(hCol)) == cudaSuccess);
  CK(cudaMalloc(&dVal, sizeof(hVal)) == cudaSuccess);
  CK(cudaMalloc(&dX, sizeof(hX)) == cudaSuccess);
  CK(cudaMalloc(&dY, m * sizeof(float)) == cudaSuccess);
  cudaMemcpy(dRow, hRow, sizeof(hRow), cudaMemcpyHostToDevice);
  cudaMemcpy(dCol, hCol, sizeof(hCol), cudaMemcpyHostToDevice);
  cudaMemcpy(dVal, hVal, sizeof(hVal), cudaMemcpyHostToDevice);
  cudaMemcpy(dX, hX, sizeof(hX), cudaMemcpyHostToDevice);
  cudaMemset(dY, 0, m * sizeof(float));

  cusparseSpMatDescr_t matA;
  cusparseDnVecDescr_t vecX, vecY;
  CK(cusparseCreateCsr(&matA, m, n, nnz, dRow, dCol, dVal, CUSPARSE_INDEX_32I,
                       CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                       CUDA_R_32F) == CUSPARSE_STATUS_SUCCESS);
  CK(cusparseCreateDnVec(&vecX, n, dX, CUDA_R_32F) == CUSPARSE_STATUS_SUCCESS);
  CK(cusparseCreateDnVec(&vecY, m, dY, CUDA_R_32F) == CUSPARSE_STATUS_SUCCESS);

  const float one = 1.0f, zero = 0.0f;
  size_t bufsz = 0;
  CK(cusparseSpMV_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecX, &zero, vecY,
                             CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT,
                             &bufsz) == CUSPARSE_STATUS_SUCCESS);
  void* buf = nullptr;
  if (bufsz) cudaMalloc(&buf, bufsz);
  CK(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecX, &zero, vecY, CUDA_R_32F,
                  CUSPARSE_SPMV_ALG_DEFAULT, buf) == CUSPARSE_STATUS_SUCCESS);

  float got[4];
  cudaMemcpy(got, dY, sizeof(got), cudaMemcpyDeviceToHost);
  for (int i = 0; i < m; i++) {
    float acc = 0;
    for (int j = 0; j < n; j++) acc += dense[i][j] * hX[j];
    if (std::fabs(got[i] - acc) > 1e-4f) {
      printf("FAIL: y[%d]=%f want %f\n", i, got[i], acc);
      return 1;
    }
  }
  printf("cusparseSpMV (CSR) verified against dense reference (mock libcusparse on CPU)\n");

  cusparseDestroySpMat(matA);
  cusparseDestroyDnVec(vecX);
  cusparseDestroyDnVec(vecY);
  cusparseDestroy(h);
  printf("PASS\n");
  return 0;
}
