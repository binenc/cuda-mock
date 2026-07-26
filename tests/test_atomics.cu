// Integer atomics under real thread contention: histogram, max, CAS spin.
#include <cuda_runtime.h>
#include "common.h"

__global__ void hist(const int* v, int* h, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    atomicAdd(&h[v[i]], 1);
}

__global__ void find_max(const int* v, int* m, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicMax(m, v[i]);
}

__global__ void cas_count(int* counter, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int old = *counter;
    while (atomicCAS(counter, old, old + 1) != old) old = *counter;
  }
}

int main() {
  const int n = 1 << 16, buckets = 16;
  int* hv = new int[n];
  int expect[buckets] = {0};
  for (int i = 0; i < n; i++) {
    hv[i] = (i * 2654435761u) % buckets;
    expect[hv[i]]++;
  }

  int *dv = nullptr, *dh = nullptr;
  CHECK_CUDA(cudaMalloc(&dv, n * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&dh, buckets * sizeof(int)));
  CHECK_CUDA(cudaMemcpy(dv, hv, n * sizeof(int), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(dh, 0, buckets * sizeof(int)));

  hist<<<64, 256>>>(dv, dh, n);
  CHECK_CUDA(cudaGetLastError());
  int hh[buckets];
  CHECK_CUDA(cudaMemcpy(hh, dh, buckets * sizeof(int), cudaMemcpyDeviceToHost));
  for (int b = 0; b < buckets; b++) CHECK(hh[b] == expect[b]);

  int* dm = nullptr;
  CHECK_CUDA(cudaMalloc(&dm, sizeof(int)));
  CHECK_CUDA(cudaMemset(dm, 0, sizeof(int)));
  find_max<<<(n + 255) / 256, 256>>>(dv, dm, n);
  int mx = -1;
  CHECK_CUDA(cudaMemcpy(&mx, dm, sizeof(int), cudaMemcpyDeviceToHost));
  CHECK(mx == buckets - 1);

  int* dc = nullptr;
  CHECK_CUDA(cudaMalloc(&dc, sizeof(int)));
  CHECK_CUDA(cudaMemset(dc, 0, sizeof(int)));
  cas_count<<<4, 128>>>(dc, 512);
  int c = 0;
  CHECK_CUDA(cudaMemcpy(&c, dc, sizeof(int), cudaMemcpyDeviceToHost));
  CHECK(c == 512);

  CHECK_CUDA(cudaFree(dv));
  CHECK_CUDA(cudaFree(dh));
  CHECK_CUDA(cudaFree(dm));
  CHECK_CUDA(cudaFree(dc));
  delete[] hv;
  std::printf("PASS\n");
  return 0;
}
