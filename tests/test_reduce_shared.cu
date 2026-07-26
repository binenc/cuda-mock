// Static __shared__ memory + __syncthreads tree reduction, float atomicAdd,
// and the divergent-early-exit pattern (threads returning before a sync must
// not deadlock the rest of the block — Volta+ semantics).
#include <cuda_runtime.h>
#include "common.h"

__global__ void reduce_sum(const float* in, float* out, int n) {
  __shared__ float sdata[256];
  unsigned tid = threadIdx.x;
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  sdata[tid] = (i < (unsigned)n) ? in[i] : 0.0f;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, sdata[0]);
}

__global__ void pair_swap(const float* in, float* out, int n) {
  __shared__ float s[256];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;  // tail threads exit before the barrier
  s[threadIdx.x] = in[i];
  __syncthreads();
  unsigned partner = threadIdx.x ^ 1u;
  int pi = blockIdx.x * blockDim.x + (int)partner;
  out[i] = (pi < n) ? s[partner] : -1.0f;
}

int main() {
  const int n = 64 * 256;
  float* hin = new float[n];
  for (int i = 0; i < n; i++) hin[i] = 1.0f + (i % 3);
  double expect = 0;
  for (int i = 0; i < n; i++) expect += hin[i];

  float *din = nullptr, *dout = nullptr;
  CHECK_CUDA(cudaMalloc(&din, n * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dout, sizeof(float)));
  CHECK_CUDA(cudaMemcpy(din, hin, n * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(dout, 0, sizeof(float)));

  reduce_sum<<<n / 256, 256>>>(din, dout, n);
  CHECK_CUDA(cudaGetLastError());
  float sum = 0;
  CHECK_CUDA(cudaMemcpy(&sum, dout, sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_NEAR(sum, expect, 1.0);

  // Divergent early exit: n not a multiple of the block size.
  const int m = 1000;
  float* dswap = nullptr;
  CHECK_CUDA(cudaMalloc(&dswap, m * sizeof(float)));
  pair_swap<<<(m + 255) / 256, 256>>>(din, dswap, m);
  CHECK_CUDA(cudaGetLastError());
  float* hswap = new float[m];
  CHECK_CUDA(cudaMemcpy(hswap, dswap, m * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < m; i++) {
    int partner = i ^ 1;
    if (partner < m) CHECK_NEAR(hswap[i], hin[partner], 1e-6);
  }

  CHECK_CUDA(cudaFree(din));
  CHECK_CUDA(cudaFree(dout));
  CHECK_CUDA(cudaFree(dswap));
  delete[] hin;
  delete[] hswap;
  std::printf("PASS\n");
  return 0;
}
