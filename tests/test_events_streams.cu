// Streams (inert but well-behaved) and events (wall-clock timing).
#include <cuda_runtime.h>
#include "common.h"

__global__ void busy(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = x[i];
    for (int k = 0; k < 100; k++) v = v * 1.000001f + 0.5f;
    x[i] = v;
  }
}

int main() {
  const int n = 32 * 128;
  float* dx = nullptr;
  CHECK_CUDA(cudaMalloc(&dx, n * sizeof(float)));
  CHECK_CUDA(cudaMemset(dx, 0, n * sizeof(float)));

  cudaStream_t st = nullptr;
  CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  cudaEvent_t start = nullptr, stop = nullptr;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  CHECK_CUDA(cudaEventRecord(start, st));
  busy<<<32, 128, 0, st>>>(dx, n);  // 4-argument launch config
  CHECK_CUDA(cudaGetLastError());
  busy<<<32, 128, 0>>>(dx, n);  // 3-argument launch config
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaEventRecord(stop, st));
  CHECK_CUDA(cudaStreamSynchronize(st));
  CHECK_CUDA(cudaEventSynchronize(stop));

  float ms = -1.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
  CHECK(ms >= 0.0f);

  // Elapsed time on never-recorded events must fail.
  cudaEvent_t fresh = nullptr;
  CHECK_CUDA(cudaEventCreate(&fresh));
  CHECK(cudaEventElapsedTime(&ms, fresh, stop) == cudaErrorInvalidResourceHandle);
  CHECK(cudaGetLastError() == cudaErrorInvalidResourceHandle);

  unsigned flags = 123;
  CHECK_CUDA(cudaStreamGetFlags(st, &flags));
  CHECK(flags == cudaStreamNonBlocking);

  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  CHECK_CUDA(cudaEventDestroy(fresh));
  CHECK_CUDA(cudaStreamDestroy(st));
  CHECK_CUDA(cudaFree(dx));
  std::printf("PASS\n");
  return 0;
}
