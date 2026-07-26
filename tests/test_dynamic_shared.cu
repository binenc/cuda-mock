// extern __shared__ (dynamic shared memory) with a launch-time size.
#include <cuda_runtime.h>
#include "common.h"

__global__ void reduce_dyn(const int* in, int* out, int n) {
  extern __shared__ int sdata[];
  unsigned tid = threadIdx.x;
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  sdata[tid] = (i < (unsigned)n) ? in[i] : 0;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, sdata[0]);
}

int main() {
  const int n = 64 * 256;
  int* hin = new int[n];
  long long expect = 0;
  for (int i = 0; i < n; i++) {
    hin[i] = i % 5;
    expect += hin[i];
  }

  int *din = nullptr, *dout = nullptr;
  CHECK_CUDA(cudaMalloc(&din, n * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&dout, sizeof(int)));
  CHECK_CUDA(cudaMemcpy(din, hin, n * sizeof(int), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(dout, 0, sizeof(int)));

  reduce_dyn<<<n / 256, 256, 256 * sizeof(int)>>>(din, dout, n);
  CHECK_CUDA(cudaGetLastError());

  int sum = 0;
  CHECK_CUDA(cudaMemcpy(&sum, dout, sizeof(int), cudaMemcpyDeviceToHost));
  CHECK(sum == (int)expect);

  CHECK_CUDA(cudaFree(din));
  CHECK_CUDA(cudaFree(dout));
  delete[] hin;
  std::printf("PASS\n");
  return 0;
}
