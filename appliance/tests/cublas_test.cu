// cublas_test — real nvcc + -lcublas against the mock libcublas.so.12.
// Sgemm / Saxpy / Sdot verified against references.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      exit(1);                                                          \
    }                                                                   \
  } while (0)

int main() {
  cublasHandle_t h = nullptr;
  CHECK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS);

  const int m = 4, n = 3, k = 5;
  float *A, *B, *C;
  CHECK(cudaMalloc(&A, m * k * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&B, k * n * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&C, m * n * sizeof(float)) == cudaSuccess);

  float hA[m * k], hB[k * n], hC[m * n], ref[m * n];
  for (int i = 0; i < m * k; i++) hA[i] = (float)((i % 7) - 3);
  for (int i = 0; i < k * n; i++) hB[i] = (float)((i % 5) - 2);
  CHECK(cudaMemcpy(A, hA, sizeof(hA), cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(B, hB, sizeof(hB), cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemset(C, 0, sizeof(hC)) == cudaSuccess);

  const float one = 1.0f, zero = 0.0f;
  CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, A, m, B, k, &zero, C, m) ==
        CUBLAS_STATUS_SUCCESS);
  CHECK(cudaMemcpy(hC, C, sizeof(hC), cudaMemcpyDeviceToHost) == cudaSuccess);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      float acc = 0;
      for (int l = 0; l < k; l++) acc += hA[i + l * m] * hB[l + j * k];
      ref[i + j * m] = acc;
      if (std::fabs(hC[i + j * m] - acc) > 1e-4f) {
        fprintf(stderr, "FAIL: gemm C(%d,%d)=%f want %f\n", i, j, hC[i + j * m], acc);
        return 1;
      }
    }
  printf("cublasSgemm verified (%dx%dx%d, mock libcublas on CPU)\n", m, n, k);

  const int len = 1000;
  float* x;
  float* y;
  CHECK(cudaMalloc(&x, len * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&y, len * sizeof(float)) == cudaSuccess);
  float hx[len], hy[len];
  for (int i = 0; i < len; i++) {
    hx[i] = (float)(i % 11) - 5;
    hy[i] = 1.0f;
  }
  CHECK(cudaMemcpy(x, hx, sizeof(hx), cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(y, hy, sizeof(hy), cudaMemcpyHostToDevice) == cudaSuccess);
  const float three = 3.0f;
  CHECK(cublasSaxpy(h, len, &three, x, 1, y, 1) == CUBLAS_STATUS_SUCCESS);
  CHECK(cudaMemcpy(hy, y, sizeof(hy), cudaMemcpyDeviceToHost) == cudaSuccess);
  for (int i = 0; i < len; i++) {
    if (std::fabs(hy[i] - (1.0f + 3.0f * hx[i])) > 1e-5f) {
      fprintf(stderr, "FAIL: axpy y[%d]\n", i);
      return 1;
    }
  }
  float dot = 0, dref = 0;
  CHECK(cublasSdot(h, len, x, 1, x, 1, &dot) == CUBLAS_STATUS_SUCCESS);
  for (int i = 0; i < len; i++) dref += hx[i] * hx[i];
  CHECK(std::fabs(dot - dref) < 1e-2f);
  printf("cublasSaxpy + cublasSdot verified\n");

  CHECK(cublasDestroy(h) == CUBLAS_STATUS_SUCCESS);
  printf("PASS\n");
  return 0;
}
