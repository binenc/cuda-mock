// Error paths: invalid launch configs, buffer-overflow detection in copies,
// bad frees, bad device ordinals.
#include <cuda_runtime.h>
#include "common.h"

__global__ void nop() {}

int main() {
  // Launch configuration validation.
  nop<<<1, 1025>>>();
  CHECK(cudaGetLastError() == cudaErrorInvalidConfiguration);
  nop<<<1, dim3(32, 33)>>>();  // 1056 threads
  CHECK(cudaGetLastError() == cudaErrorInvalidConfiguration);
  nop<<<dim3(1, 70000), 1>>>();  // grid.y over 65535
  CHECK(cudaGetLastError() == cudaErrorInvalidConfiguration);
  nop<<<1, 32, 1 << 20>>>();  // 1 MB dynamic shared memory
  CHECK(cudaGetLastError() == cudaErrorInvalidConfiguration);
  nop<<<1, 1>>>();
  CHECK(cudaGetLastError() == cudaSuccess);

  // Copy bounds are enforced against the tracked allocation size.
  float* d = nullptr;
  CHECK_CUDA(cudaMalloc(&d, 100 * sizeof(float)));
  float h[200] = {0};
  CHECK(cudaMemcpy(d, h, 200 * sizeof(float), cudaMemcpyHostToDevice) ==
        cudaErrorInvalidValue);
  CHECK(cudaGetLastError() == cudaErrorInvalidValue);
  CHECK(cudaMemcpy(h, d, 200 * sizeof(float), cudaMemcpyDeviceToHost) ==
        cudaErrorInvalidValue);
  CHECK(cudaMemset(d, 0, 101 * sizeof(float)) == cudaErrorInvalidValue);
  cudaGetLastError();

  // Direction mismatches warn but succeed (matching unified addressing).
  float a[8] = {1}, b[8] = {0};
  CHECK(cudaMemcpy(b, a, sizeof(a), cudaMemcpyDeviceToDevice) == cudaSuccess);

  // Frees and device selection.
  int local = 0;
  CHECK(cudaFree(&local) == cudaErrorInvalidValue);
  CHECK(cudaFree(nullptr) == cudaSuccess);
  CHECK(cudaSetDevice(99) == cudaErrorInvalidDevice);
  cudaGetLastError();

  CHECK_CUDA(cudaFree(d));
  std::printf("PASS\n");
  return 0;
}
