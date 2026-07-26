// Memory APIs: roundtrip, memset, VRAM accounting, pointer classification,
// managed memory, and __constant__ symbol copies.
#include <cuda_runtime.h>
#include "common.h"

__constant__ float coef[4];

__global__ void apply_coef(float* out) {
  int i = threadIdx.x;
  if (i < 4) out[i] = coef[i] * 2.0f;
}

__global__ void inc_all(int* p, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] += 5;
}

int main() {
  const int n = 1024;
  float* h = new float[n];
  for (int i = 0; i < n; i++) h[i] = i * 0.5f;

  float* dx = nullptr;
  CHECK_CUDA(cudaMalloc(&dx, n * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(dx, h, n * sizeof(float), cudaMemcpyHostToDevice));
  float* back = new float[n];
  CHECK_CUDA(cudaMemcpy(back, dx, n * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) CHECK_NEAR(back[i], h[i], 0);

  CHECK_CUDA(cudaMemset(dx, 0, n * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(back, dx, n * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) CHECK(back[i] == 0.0f);

  // VRAM accounting.
  size_t free0 = 0, total0 = 0;
  CHECK_CUDA(cudaMemGetInfo(&free0, &total0));
  CHECK(total0 > 0 && free0 <= total0);
  void* big = nullptr;
  CHECK_CUDA(cudaMalloc(&big, 1 << 20));
  size_t free1 = 0, total1 = 0;
  CHECK_CUDA(cudaMemGetInfo(&free1, &total1));
  CHECK(free1 == free0 - (1 << 20));
  CHECK_CUDA(cudaFree(big));
  CHECK_CUDA(cudaMemGetInfo(&free1, &total1));
  CHECK(free1 == free0);

  // Pointer classification.
  cudaPointerAttributes attr;
  CHECK_CUDA(cudaPointerGetAttributes(&attr, dx));
  CHECK(attr.type == cudaMemoryTypeDevice);
  int stack_var = 0;
  CHECK_CUDA(cudaPointerGetAttributes(&attr, &stack_var));
  CHECK(attr.type == cudaMemoryTypeUnregistered);

  // Managed memory: host-visible and kernel-visible.
  int* m = nullptr;
  CHECK_CUDA(cudaMallocManaged(&m, 256 * sizeof(int)));
  CHECK_CUDA(cudaPointerGetAttributes(&attr, m));
  CHECK(attr.type == cudaMemoryTypeManaged);
  for (int i = 0; i < 256; i++) m[i] = i;
  inc_all<<<1, 256>>>(m, 256);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
  for (int i = 0; i < 256; i++) CHECK(m[i] == i + 5);
  CHECK_CUDA(cudaFree(m));

  // Symbol copy into a __constant__ array, read by a kernel.
  float hc[4] = {1, 2, 3, 4};
  CHECK_CUDA(cudaMemcpyToSymbol(coef, hc, sizeof(hc)));
  float* dout = nullptr;
  CHECK_CUDA(cudaMalloc(&dout, 4 * sizeof(float)));
  apply_coef<<<1, 32>>>(dout);
  CHECK_CUDA(cudaGetLastError());
  float ho[4];
  CHECK_CUDA(cudaMemcpy(ho, dout, sizeof(ho), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 4; i++) CHECK_NEAR(ho[i], hc[i] * 2.0f, 1e-6);
  float hc2[4] = {0, 0, 0, 0};
  CHECK_CUDA(cudaMemcpyFromSymbol(hc2, coef, sizeof(hc2)));
  for (int i = 0; i < 4; i++) CHECK(hc2[i] == hc[i]);

  // Pinned host memory.
  float* pinned = nullptr;
  CHECK_CUDA(cudaMallocHost(&pinned, 64 * sizeof(float)));
  CHECK_CUDA(cudaPointerGetAttributes(&attr, pinned));
  CHECK(attr.type == cudaMemoryTypeHost);
  CHECK_CUDA(cudaFreeHost(pinned));

  CHECK_CUDA(cudaFree(dx));
  CHECK_CUDA(cudaFree(dout));
  delete[] h;
  delete[] back;
  std::printf("PASS\n");
  return 0;
}
