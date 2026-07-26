// saxpy — the canonical CUDA demo, running on your Mac's CPU via cumock.
//
//   cumock run examples/saxpy.cu
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

__global__ void saxpy(int n, float a, const float* x, float* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

int main() {
  const int n = 1 << 18;
  const int block = 256;
  const int grid = (n + block - 1) / block;

  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  std::printf("device 0        : %s\n", prop.name);
  std::printf("compute         : %d.%d, %d SMs\n", prop.major, prop.minor,
              prop.multiProcessorCount);

  float* hx = new float[n];
  float* hy = new float[n];
  for (int i = 0; i < n; i++) {
    hx[i] = (float)i;
    hy[i] = 2.0f;
  }

  float *dx, *dy;
  cudaMalloc(&dx, n * sizeof(float));
  cudaMalloc(&dy, n * sizeof(float));
  cudaMemcpy(dx, hx, n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dy, hy, n * sizeof(float), cudaMemcpyHostToDevice);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  saxpy<<<grid, block>>>(n, 2.0f, dx, dy);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);
  cudaMemcpy(hy, dy, n * sizeof(float), cudaMemcpyDeviceToHost);

  float max_err = 0.0f;
  for (int i = 0; i < n; i++)
    max_err = std::fmax(max_err, std::fabs(hy[i] - (2.0f * i + 2.0f)));

  std::printf("saxpy<<<%d, %d>>>: %d elements in %.2f ms (CPU-emulated)\n",
              grid, block, n, ms);
  std::printf("max abs error   : %g\n", max_err);
  std::printf("%s\n", max_err == 0.0f ? "PASS" : "FAIL");

  cudaFree(dx);
  cudaFree(dy);
  delete[] hx;
  delete[] hy;
  return max_err == 0.0f ? 0 : 1;
}
