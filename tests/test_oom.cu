// The virtual device has finite VRAM, so out-of-memory paths are testable.
#include <cuda_runtime.h>
#include "common.h"

int main() {
  void* p = nullptr;
  CHECK(cudaMalloc(&p, (size_t)1 << 40) == cudaErrorMemoryAllocation);  // 1 TB
  CHECK(cudaGetLastError() == cudaErrorMemoryAllocation);
  CHECK(cudaGetLastError() == cudaSuccess);  // error was consumed

  // Device still usable after a failed allocation.
  CHECK_CUDA(cudaMalloc(&p, 1024));
  CHECK_CUDA(cudaFree(p));
  std::printf("PASS\n");
  return 0;
}
