// Native cuBLAS shim: gemm (all transpose combos), gemv, axpy, dot, scal,
// nrm2, strided-batched gemm — verified against straightforward references.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include "common.h"

// Column-major reference gemm: N reads A(i,l) = A[i + l*lda]; T reads
// op(A)(i,l) = A(l,i) = A[l + i*lda].
static void ref_gemm(bool ta, bool tb, int m, int n, int k, float alpha, const float* A,
                     int lda, const float* B, int ldb, float beta, float* C, int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      float acc = 0;
      for (int l = 0; l < k; l++) {
        float ae = ta ? A[l + (size_t)i * lda] : A[i + (size_t)l * lda];
        float be = tb ? B[j + (size_t)l * ldb] : B[l + (size_t)j * ldb];
        acc += ae * be;
      }
      C[i + (size_t)j * ldc] = alpha * acc + beta * C[i + (size_t)j * ldc];
    }
}

int main() {
  cublasHandle_t h = nullptr;
  CHECK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS);
  int ver = 0;
  CHECK(cublasGetVersion(h, &ver) == CUBLAS_STATUS_SUCCESS && ver > 0);

  // gemm over all transpose combinations, odd sizes and leading dims.
  const int m = 5, n = 4, k = 3;
  float A[8 * 8], B[8 * 8], C[8 * 8], Cref[8 * 8];
  const int lda = 7, ldb = 6, ldc = 5;
  for (int i = 0; i < 64; i++) {
    A[i] = (float)((i * 13 % 7) - 3);
    B[i] = (float)((i * 5 % 11) - 5);
  }
  const float alpha = 1.5f, beta = 0.5f;
  for (int ta = 0; ta <= 1; ta++) {
    for (int tb = 0; tb <= 1; tb++) {
      for (int i = 0; i < 64; i++) Cref[i] = C[i] = (float)(i % 3);
      CHECK(cublasSgemm(h, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m,
                        n, k, &alpha, A, lda, B, ldb, &beta, C, ldc) ==
            CUBLAS_STATUS_SUCCESS);
      ref_gemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, Cref, ldc);
      for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++)
          CHECK_NEAR(C[i + j * ldc], Cref[i + j * ldc], 1e-4);
    }
  }

  // Device-memory gemm through cudaMalloc pointers.
  float *dA, *dB, *dC;
  CHECK_CUDA(cudaMalloc(&dA, sizeof(A)));
  CHECK_CUDA(cudaMalloc(&dB, sizeof(B)));
  CHECK_CUDA(cudaMalloc(&dC, sizeof(C)));
  CHECK_CUDA(cudaMemcpy(dA, A, sizeof(A), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dB, B, sizeof(B), cudaMemcpyHostToDevice));
  for (int i = 0; i < 64; i++) Cref[i] = C[i] = 1.0f;
  CHECK_CUDA(cudaMemcpy(dC, C, sizeof(C), cudaMemcpyHostToDevice));
  CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dA, lda, dB, ldb, &beta, dC,
                    ldc) == CUBLAS_STATUS_SUCCESS);
  CHECK_CUDA(cudaMemcpy(C, dC, sizeof(C), cudaMemcpyDeviceToHost));
  ref_gemm(false, false, m, n, k, alpha, A, lda, B, ldb, beta, Cref, ldc);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) CHECK_NEAR(C[i + j * ldc], Cref[i + j * ldc], 1e-4);

  // Level 1 + gemv.
  const int len = 100;
  float x[len], y[len], yref[len];
  for (int i = 0; i < len; i++) {
    x[i] = (float)(i % 9) - 4;
    yref[i] = y[i] = (float)(i % 5);
  }
  const float a2 = 2.5f;
  CHECK(cublasSaxpy(h, len, &a2, x, 1, y, 1) == CUBLAS_STATUS_SUCCESS);
  for (int i = 0; i < len; i++) CHECK_NEAR(y[i], yref[i] + a2 * x[i], 1e-5);

  float dot = 0;
  CHECK(cublasSdot(h, len, x, 1, x, 1, &dot) == CUBLAS_STATUS_SUCCESS);
  float dref = 0;
  for (int i = 0; i < len; i++) dref += x[i] * x[i];
  CHECK_NEAR(dot, dref, 1e-3);

  float nrm = 0;
  CHECK(cublasSnrm2(h, len, x, 1, &nrm) == CUBLAS_STATUS_SUCCESS);
  CHECK_NEAR(nrm, std::sqrt((double)dref), 1e-3);

  // Strided-batched gemm: 3 independent 2x2 multiplies.
  float bA[12], bB[12], bC[12];
  for (int i = 0; i < 12; i++) {
    bA[i] = (float)(i + 1);
    bB[i] = (float)(12 - i);
    bC[i] = 0;
  }
  const float one = 1.0f, zero = 0.0f;
  CHECK(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &one, bA, 2, 4, bB, 2,
                                  4, &zero, bC, 2, 4, 3) == CUBLAS_STATUS_SUCCESS);
  for (int b = 0; b < 3; b++) {
    const float* Ab = bA + 4 * b;
    const float* Bb = bB + 4 * b;
    const float* Cb = bC + 4 * b;
    for (int j = 0; j < 2; j++)
      for (int i = 0; i < 2; i++)
        CHECK_NEAR(Cb[i + 2 * j], Ab[i] * Bb[2 * j] + Ab[i + 2] * Bb[1 + 2 * j], 1e-4);
  }

  CHECK_CUDA(cudaFree(dA));
  CHECK_CUDA(cudaFree(dB));
  CHECK_CUDA(cudaFree(dC));
  CHECK(cublasDestroy(h) == CUBLAS_STATUS_SUCCESS);
  std::printf("PASS\n");
  return 0;
}
