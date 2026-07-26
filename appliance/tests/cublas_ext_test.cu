// cublas_ext_test — real nvcc + -lcublas against the mock libcublas: geam and
// batched gemm through NVIDIA's real header, verified numerically.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>

#define CK(c) do { if (!(c)) { printf("FAIL %d\n", __LINE__); return 1; } } while (0)

int main() {
  cublasHandle_t h;
  CK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS);

  // geam: C = 2*A + 3*B on device pointers (2x3).
  float *A, *B, *C;
  CK(cudaMalloc(&A, 6 * sizeof(float)) == cudaSuccess);
  CK(cudaMalloc(&B, 6 * sizeof(float)) == cudaSuccess);
  CK(cudaMalloc(&C, 6 * sizeof(float)) == cudaSuccess);
  float hA[6], hB[6], hC[6];
  for (int i = 0; i < 6; i++) { hA[i] = (float)(i + 1); hB[i] = (float)(6 - i); }
  cudaMemcpy(A, hA, sizeof(hA), cudaMemcpyHostToDevice);
  cudaMemcpy(B, hB, sizeof(hB), cudaMemcpyHostToDevice);
  const float two = 2.0f, three = 3.0f;
  CK(cublasSgeam(h, CUBLAS_OP_N, CUBLAS_OP_N, 2, 3, &two, A, 2, &three, B, 2, C, 2) ==
     CUBLAS_STATUS_SUCCESS);
  cudaMemcpy(hC, C, sizeof(hC), cudaMemcpyDeviceToHost);
  for (int i = 0; i < 6; i++)
    if (std::fabs(hC[i] - (2 * hA[i] + 3 * hB[i])) > 1e-4f) { printf("FAIL geam %d\n", i); return 1; }
  printf("cublasSgeam verified\n");

  // batched gemm: 3 x (2x2).
  float hAb[12], hBb[12], hCb[12];
  for (int i = 0; i < 12; i++) { hAb[i] = (float)(i + 1); hBb[i] = (float)(12 - i); hCb[i] = 0; }
  float *dA, *dB, *dC;
  cudaMalloc(&dA, sizeof(hAb)); cudaMalloc(&dB, sizeof(hBb)); cudaMalloc(&dC, sizeof(hCb));
  cudaMemcpy(dA, hAb, sizeof(hAb), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hBb, sizeof(hBb), cudaMemcpyHostToDevice);
  cudaMemcpy(dC, hCb, sizeof(hCb), cudaMemcpyHostToDevice);
  const float* Aa[3] = {dA, dA + 4, dA + 8};
  const float* Ba[3] = {dB, dB + 4, dB + 8};
  float* Ca[3] = {dC, dC + 4, dC + 8};
  const float one = 1.0f, zero = 0.0f;
  CK(cublasSgemmBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &one, Aa, 2, Ba, 2, &zero, Ca, 2,
                        3) == CUBLAS_STATUS_SUCCESS);
  cudaMemcpy(hCb, dC, sizeof(hCb), cudaMemcpyDeviceToHost);
  for (int b = 0; b < 3; b++) {
    const float* a = hAb + 4 * b;
    const float* bb = hBb + 4 * b;
    const float* c = hCb + 4 * b;
    for (int j = 0; j < 2; j++)
      for (int i = 0; i < 2; i++)
        if (std::fabs(c[i + 2 * j] - (a[i] * bb[2 * j] + a[i + 2] * bb[1 + 2 * j])) > 1e-3f) {
          printf("FAIL batched b%d\n", b);
          return 1;
        }
  }
  printf("cublasSgemmBatched verified (3 batches)\n");

  cublasDestroy(h);
  printf("PASS\n");
  return 0;
}
