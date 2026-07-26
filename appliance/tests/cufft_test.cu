// cufft_test — real nvcc + -lcufft against the mock libcufft.so.11.
#include <cuda_runtime.h>
#include <cufft.h>

#include <cmath>
#include <cstdio>

int main() {
  const int n = 1024;
  cufftComplex* d;
  if (cudaMalloc(&d, n * sizeof(cufftComplex)) != cudaSuccess) { printf("FAIL malloc\n"); return 1; }
  cufftComplex* h = (cufftComplex*)malloc(n * sizeof(cufftComplex));
  cufftComplex* orig = (cufftComplex*)malloc(n * sizeof(cufftComplex));
  for (int i = 0; i < n; i++) {
    h[i].x = std::sin(2 * 3.14159265f * 4 * i / n);
    h[i].y = 0.0f;
    orig[i] = h[i];
  }
  cudaMemcpy(d, h, n * sizeof(cufftComplex), cudaMemcpyHostToDevice);

  cufftHandle plan;
  if (cufftPlan1d(&plan, n, CUFFT_C2C, 1) != CUFFT_SUCCESS) { printf("FAIL plan\n"); return 1; }
  if (cufftExecC2C(plan, d, d, CUFFT_FORWARD) != CUFFT_SUCCESS) { printf("FAIL fwd\n"); return 1; }
  if (cufftExecC2C(plan, d, d, CUFFT_INVERSE) != CUFFT_SUCCESS) { printf("FAIL inv\n"); return 1; }
  cudaMemcpy(h, d, n * sizeof(cufftComplex), cudaMemcpyDeviceToHost);

  double err = 0;
  for (int i = 0; i < n; i++) {
    err += std::fabs(h[i].x / n - orig[i].x) + std::fabs(h[i].y / n - orig[i].y);
  }
  if (err / n > 1e-4) { printf("FAIL: roundtrip err %g\n", err / n); return 1; }
  printf("cufftExecC2C forward+inverse roundtrip verified (%d-pt, mock libcufft on CPU)\n", n);

  cufftDestroy(plan);
  cudaFree(d);
  printf("PASS\n");
  return 0;
}
