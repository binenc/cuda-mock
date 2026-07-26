// Basic 1D launches: direct index mapping and grid-stride loop.
#include <cuda_runtime.h>
#include "common.h"

__global__ void saxpy(int n, float a, const float* x, float* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

__global__ void saxpy_stride(int n, float a, const float* x, float* y) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    y[i] = a * x[i] + y[i];
}

int main() {
  const int n = 1 << 16;
  float* hx = new float[n];
  float* hy = new float[n];
  for (int i = 0; i < n; i++) {
    hx[i] = (float)(i % 7);
    hy[i] = 1.0f;
  }

  float *dx = nullptr, *dy = nullptr;
  CHECK_CUDA(cudaMalloc(&dx, n * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dy, n * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(dx, hx, n * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dy, hy, n * sizeof(float), cudaMemcpyHostToDevice));

  saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, dx, dy);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(hy, dy, n * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) CHECK_NEAR(hy[i], 2.0f * (i % 7) + 1.0f, 1e-6);

  for (int i = 0; i < n; i++) hy[i] = 1.0f;
  CHECK_CUDA(cudaMemcpy(dy, hy, n * sizeof(float), cudaMemcpyHostToDevice));
  saxpy_stride<<<64, 256>>>(n, 3.0f, dx, dy);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemcpy(hy, dy, n * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) CHECK_NEAR(hy[i], 3.0f * (i % 7) + 1.0f, 1e-6);

  CHECK_CUDA(cudaFree(dx));
  CHECK_CUDA(cudaFree(dy));
  delete[] hx;
  delete[] hy;
  std::printf("PASS\n");
  return 0;
}
