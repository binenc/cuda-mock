// cuFFT: C2C forward/inverse roundtrip (power-of-2 and non-power-of-2), known
// transforms (impulse -> flat), and R2C/C2R roundtrip.
#include <cuda_runtime.h>
#include <cufft.h>
#include "common.h"

#include <cmath>

static void c2c_roundtrip(int n) {
  cufftComplex* d;
  CHECK_CUDA(cudaMalloc(&d, n * sizeof(cufftComplex)));
  cufftComplex* h = new cufftComplex[n];
  cufftComplex* orig = new cufftComplex[n];
  for (int i = 0; i < n; i++) {
    h[i].x = std::sin(2 * 3.14159265f * 3 * i / n) + 0.5f * std::cos(2 * 3.14159265f * 7 * i / n);
    h[i].y = 0.1f * i;
    orig[i] = h[i];
  }
  CHECK_CUDA(cudaMemcpy(d, h, n * sizeof(cufftComplex), cudaMemcpyHostToDevice));
  cufftHandle plan;
  CHECK(cufftPlan1d(&plan, n, CUFFT_C2C, 1) == CUFFT_SUCCESS);
  CHECK(cufftExecC2C(plan, d, d, CUFFT_FORWARD) == CUFFT_SUCCESS);
  CHECK(cufftExecC2C(plan, d, d, CUFFT_INVERSE) == CUFFT_SUCCESS);  // unnormalized
  CHECK_CUDA(cudaMemcpy(h, d, n * sizeof(cufftComplex), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) {
    CHECK_NEAR(h[i].x / n, orig[i].x, 1e-3);
    CHECK_NEAR(h[i].y / n, orig[i].y, 1e-3);
  }
  CHECK(cufftDestroy(plan) == CUFFT_SUCCESS);
  CHECK_CUDA(cudaFree(d));
  delete[] h;
  delete[] orig;
}

int main() {
  c2c_roundtrip(1024);  // radix-2 FFT path
  c2c_roundtrip(100);   // DFT path (non power of two)

  // Impulse -> flat spectrum of ones.
  const int n = 256;
  cufftComplex* d;
  CHECK_CUDA(cudaMalloc(&d, n * sizeof(cufftComplex)));
  cufftComplex* h = new cufftComplex[n];
  for (int i = 0; i < n; i++) { h[i].x = (i == 0) ? 1.0f : 0.0f; h[i].y = 0.0f; }
  CHECK_CUDA(cudaMemcpy(d, h, n * sizeof(cufftComplex), cudaMemcpyHostToDevice));
  cufftHandle plan;
  CHECK(cufftPlan1d(&plan, n, CUFFT_C2C, 1) == CUFFT_SUCCESS);
  CHECK(cufftExecC2C(plan, d, d, CUFFT_FORWARD) == CUFFT_SUCCESS);
  CHECK_CUDA(cudaMemcpy(h, d, n * sizeof(cufftComplex), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) {
    CHECK_NEAR(h[i].x, 1.0, 1e-3);
    CHECK_NEAR(h[i].y, 0.0, 1e-3);
  }
  CHECK(cufftDestroy(plan) == CUFFT_SUCCESS);

  // R2C then C2R roundtrip (unnormalized -> divide by m).
  const int m = 512;
  float* dr;
  cufftComplex* dc;
  CHECK_CUDA(cudaMalloc(&dr, m * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dc, (m / 2 + 1) * sizeof(cufftComplex)));
  float* hr = new float[m];
  float* horig = new float[m];
  for (int i = 0; i < m; i++) { hr[i] = std::cos(2 * 3.14159265f * 5 * i / m); horig[i] = hr[i]; }
  CHECK_CUDA(cudaMemcpy(dr, hr, m * sizeof(float), cudaMemcpyHostToDevice));
  cufftHandle pr, pc;
  CHECK(cufftPlan1d(&pr, m, CUFFT_R2C, 1) == CUFFT_SUCCESS);
  CHECK(cufftPlan1d(&pc, m, CUFFT_C2R, 1) == CUFFT_SUCCESS);
  CHECK(cufftExecR2C(pr, dr, dc) == CUFFT_SUCCESS);
  CHECK(cufftExecC2R(pc, dc, dr) == CUFFT_SUCCESS);
  CHECK_CUDA(cudaMemcpy(hr, dr, m * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < m; i++) CHECK_NEAR(hr[i] / m, horig[i], 1e-3);
  CHECK(cufftDestroy(pr) == CUFFT_SUCCESS);
  CHECK(cufftDestroy(pc) == CUFFT_SUCCESS);

  CHECK_CUDA(cudaFree(d));
  CHECK_CUDA(cudaFree(dr));
  CHECK_CUDA(cudaFree(dc));
  delete[] h;
  delete[] hr;
  delete[] horig;
  std::printf("PASS\n");
  return 0;
}
