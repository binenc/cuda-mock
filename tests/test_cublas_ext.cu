// Extended cuBLAS: geam, ger, syrk, trsm, gemmBatched, gemmEx — verified
// against direct references. Column-major throughout: M(i,j) = M[i + j*ld].
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include "common.h"

int main() {
  cublasHandle_t h = nullptr;
  CHECK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS);

  // geam: C = 1.5*A + 2.5*B, all 2x3.
  {
    const int m = 2, n = 3;
    float A[6], B[6], C[6];
    for (int i = 0; i < 6; i++) { A[i] = (float)(i + 1); B[i] = (float)(10 - i); }
    const float a = 1.5f, b = 2.5f;
    CHECK(cublasSgeam(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &a, A, m, &b, B, m, C, m) ==
          CUBLAS_STATUS_SUCCESS);
    for (int i = 0; i < 6; i++) CHECK_NEAR(C[i], a * A[i] + b * B[i], 1e-5);
  }

  // ger: A(3x2) += 2*x(3)*y(2)^T.
  {
    const int m = 3, n = 2;
    float A[6] = {0}, x[3] = {1, 2, 3}, y[2] = {4, 5};
    const float a = 2.0f;
    CHECK(cublasSger(h, m, n, &a, x, 1, y, 1, A, m) == CUBLAS_STATUS_SUCCESS);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < m; i++) CHECK_NEAR(A[i + j * m], a * x[i] * y[j], 1e-5);
  }

  // syrk (lower): C(2x2) = A*A^T, A is 2x3.
  {
    const int nn = 2, k = 3;
    float A[6] = {1, 2, 3, 4, 5, 6}, C[4] = {0};
    const float one = 1.0f, zero = 0.0f;
    CHECK(cublasSsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, nn, k, &one, A, nn, &zero, C, nn) ==
          CUBLAS_STATUS_SUCCESS);
    for (int j = 0; j < nn; j++)
      for (int i = j; i < nn; i++) {  // lower triangle
        float acc = 0;
        for (int l = 0; l < k; l++) acc += A[i + l * nn] * A[j + l * nn];
        CHECK_NEAR(C[i + j * nn], acc, 1e-4);
      }
  }

  // trsm: solve A X = B (left, lower, non-unit), then verify A*X == B_orig.
  {
    const int m = 3, n = 2;
    float A[9] = {2, 1, 3,   // col 0 (lower: A(0,0)=2,A(1,0)=1,A(2,0)=3)
                  0, 4, 1,   // col 1
                  0, 0, 5};  // col 2
    float B[6] = {6, 7, 8, 9, 10, 11}, Borig[6];
    for (int i = 0; i < 6; i++) Borig[i] = B[i];
    const float one = 1.0f;
    CHECK(cublasStrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                      CUBLAS_DIAG_NON_UNIT, m, n, &one, A, m, B, m) == CUBLAS_STATUS_SUCCESS);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < m; i++) {
        float acc = 0;
        for (int kk = 0; kk <= i; kk++) acc += A[i + kk * m] * B[kk + j * m];  // lower * X
        CHECK_NEAR(acc, Borig[i + j * m], 1e-3);
      }
  }

  // gemmBatched: two independent 2x2 multiplies via pointer arrays.
  {
    float A0[4] = {1, 2, 3, 4}, B0[4] = {5, 6, 7, 8}, C0[4] = {0};
    float A1[4] = {2, 0, 1, 3}, B1[4] = {1, 1, 2, 2}, C1[4] = {0};
    const float* As[2] = {A0, A1};
    const float* Bs[2] = {B0, B1};
    float* Cs[2] = {C0, C1};
    const float one = 1.0f, zero = 0.0f;
    CHECK(cublasSgemmBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &one, As, 2, Bs, 2, &zero, Cs,
                             2, 2) == CUBLAS_STATUS_SUCCESS);
    const float* pA[2] = {A0, A1};
    const float* pB[2] = {B0, B1};
    const float* pC[2] = {C0, C1};
    for (int bch = 0; bch < 2; bch++)
      for (int j = 0; j < 2; j++)
        for (int i = 0; i < 2; i++)
          CHECK_NEAR(pC[bch][i + 2 * j],
                     pA[bch][i] * pB[bch][2 * j] + pA[bch][i + 2] * pB[bch][1 + 2 * j], 1e-4);
  }

  // gemmEx (F32): equivalent to Sgemm.
  {
    float A[4] = {1, 2, 3, 4}, B[4] = {5, 6, 7, 8}, C[4] = {0};
    const float one = 1.0f, zero = 0.0f;
    CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &one, A, CUDA_R_32F, 2, B,
                       CUDA_R_32F, 2, &zero, C, CUDA_R_32F, 2, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
    for (int j = 0; j < 2; j++)
      for (int i = 0; i < 2; i++)
        CHECK_NEAR(C[i + 2 * j], A[i] * B[2 * j] + A[i + 2] * B[1 + 2 * j], 1e-4);
  }

  CHECK(cublasDestroy(h) == CUBLAS_STATUS_SUCCESS);
  std::printf("PASS\n");
  return 0;
}
