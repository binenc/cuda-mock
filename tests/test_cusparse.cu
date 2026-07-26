// cuSPARSE generic API: CSR SpMV (non-transpose and transpose) and SpMM,
// verified against dense references.
#include <cuda_runtime.h>
#include <cusparse.h>
#include "common.h"

int main() {
  cusparseHandle_t h = nullptr;
  CHECK(cusparseCreate(&h) == CUSPARSE_STATUS_SUCCESS);

  // A (4x4, row-major CSR):
  //   [ 1 0 2 0 ]
  //   [ 0 3 0 0 ]
  //   [ 4 0 5 6 ]
  //   [ 0 0 0 7 ]
  const int m = 4, n = 4, nnz = 7;
  int hRow[m + 1] = {0, 2, 3, 6, 7};
  int hCol[nnz] = {0, 2, 1, 0, 2, 3, 3};
  float hVal[nnz] = {1, 2, 3, 4, 5, 6, 7};
  float dense[m][n] = {{1, 0, 2, 0}, {0, 3, 0, 0}, {4, 0, 5, 6}, {0, 0, 0, 7}};

  int *dRow, *dCol;
  float *dVal, *dX, *dY;
  CHECK_CUDA(cudaMalloc(&dRow, sizeof(hRow)));
  CHECK_CUDA(cudaMalloc(&dCol, sizeof(hCol)));
  CHECK_CUDA(cudaMalloc(&dVal, sizeof(hVal)));
  CHECK_CUDA(cudaMalloc(&dX, n * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dY, m * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(dRow, hRow, sizeof(hRow), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dCol, hCol, sizeof(hCol), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dVal, hVal, sizeof(hVal), cudaMemcpyHostToDevice));

  float hX[n] = {1, 2, 3, 4};
  float hY[m] = {10, 20, 30, 40};
  CHECK_CUDA(cudaMemcpy(dX, hX, sizeof(hX), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dY, hY, sizeof(hY), cudaMemcpyHostToDevice));

  cusparseSpMatDescr_t matA;
  cusparseDnVecDescr_t vecX, vecY;
  CHECK(cusparseCreateCsr(&matA, m, n, nnz, dRow, dCol, dVal, CUSPARSE_INDEX_32I,
                          CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                          CUDA_R_32F) == CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseCreateDnVec(&vecX, n, dX, CUDA_R_32F) == CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseCreateDnVec(&vecY, m, dY, CUDA_R_32F) == CUSPARSE_STATUS_SUCCESS);

  // y = 2*A*x + 3*y
  const float alpha = 2.0f, beta = 3.0f;
  size_t bufsz = 123;
  CHECK(cusparseSpMV_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta,
                                vecY, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT,
                                &bufsz) == CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                     CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, nullptr) == CUSPARSE_STATUS_SUCCESS);
  float got[m];
  CHECK_CUDA(cudaMemcpy(got, dY, sizeof(got), cudaMemcpyDeviceToHost));
  for (int i = 0; i < m; i++) {
    float acc = 0;
    for (int j = 0; j < n; j++) acc += dense[i][j] * hX[j];
    CHECK_NEAR(got[i], alpha * acc + beta * hY[i], 1e-4);
  }

  // Transpose: y = A^T * x (beta = 0)
  float hXt[m] = {1, 1, 1, 1};
  CHECK_CUDA(cudaMemcpy(dX, hXt, sizeof(hXt), cudaMemcpyHostToDevice));
  const float one = 1.0f, zero = 0.0f;
  cusparseDnVecDescr_t vecXt, vecYt;
  CHECK(cusparseCreateDnVec(&vecXt, m, dX, CUDA_R_32F) == CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseCreateDnVec(&vecYt, n, dY, CUDA_R_32F) == CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseSpMV(h, CUSPARSE_OPERATION_TRANSPOSE, &one, matA, vecXt, &zero, vecYt,
                     CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, nullptr) == CUSPARSE_STATUS_SUCCESS);
  CHECK_CUDA(cudaMemcpy(got, dY, sizeof(got), cudaMemcpyDeviceToHost));
  for (int j = 0; j < n; j++) {
    float acc = 0;
    for (int i = 0; i < m; i++) acc += dense[i][j] * hXt[i];
    CHECK_NEAR(got[j], acc, 1e-4);
  }

  // SpMM: C(4x2) = A * B(4x2), dense column-major.
  float hB[8] = {1, 2, 3, 4, 5, 6, 7, 8};  // col0 = 1..4, col1 = 5..8
  float* dB;
  float* dC;
  CHECK_CUDA(cudaMalloc(&dB, sizeof(hB)));
  CHECK_CUDA(cudaMalloc(&dC, m * 2 * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(dB, hB, sizeof(hB), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(dC, 0, m * 2 * sizeof(float)));
  cusparseDnMatDescr_t matB, matC;
  CHECK(cusparseCreateDnMat(&matB, n, 2, n, dB, CUDA_R_32F, CUSPARSE_ORDER_COL) ==
        CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseCreateDnMat(&matC, m, 2, m, dC, CUDA_R_32F, CUSPARSE_ORDER_COL) ==
        CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                     matA, matB, &zero, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT,
                     nullptr) == CUSPARSE_STATUS_SUCCESS);
  float hC[8];
  CHECK_CUDA(cudaMemcpy(hC, dC, sizeof(hC), cudaMemcpyDeviceToHost));
  for (int col = 0; col < 2; col++)
    for (int i = 0; i < m; i++) {
      float acc = 0;
      for (int j = 0; j < n; j++) acc += dense[i][j] * hB[col * n + j];
      CHECK_NEAR(hC[col * m + i], acc, 1e-4);
    }

  CHECK(cusparseDestroySpMat(matA) == CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseDestroyDnVec(vecX) == CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseDestroyDnVec(vecY) == CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseDestroyDnVec(vecXt) == CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseDestroyDnVec(vecYt) == CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseDestroyDnMat(matB) == CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseDestroyDnMat(matC) == CUSPARSE_STATUS_SUCCESS);
  CHECK(cusparseDestroy(h) == CUSPARSE_STATUS_SUCCESS);
  CHECK_CUDA(cudaFree(dRow));
  CHECK_CUDA(cudaFree(dCol));
  CHECK_CUDA(cudaFree(dVal));
  CHECK_CUDA(cudaFree(dX));
  CHECK_CUDA(cudaFree(dY));
  CHECK_CUDA(cudaFree(dB));
  CHECK_CUDA(cudaFree(dC));
  std::printf("PASS\n");
  return 0;
}
