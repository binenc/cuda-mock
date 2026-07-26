// Virtual device properties and attributes.
#include <cuda_runtime.h>
#include "common.h"

int main() {
  int count = 0;
  CHECK_CUDA(cudaGetDeviceCount(&count));
  CHECK(count >= 1);
  CHECK_CUDA(cudaSetDevice(0));

  cudaDeviceProp p;
  CHECK_CUDA(cudaGetDeviceProperties(&p, 0));
  CHECK(p.name[0] != '\0');
  CHECK(p.warpSize == 32);
  CHECK(p.major >= 7);
  CHECK(p.totalGlobalMem > 0);
  CHECK(p.multiProcessorCount > 0);
  CHECK(p.maxThreadsPerBlock == 1024);

  int v = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0));
  CHECK(v == p.multiProcessorCount);
  CHECK_CUDA(cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, 0));
  CHECK(v == p.major);

  int rt = 0;
  CHECK_CUDA(cudaRuntimeGetVersion(&rt));
  CHECK(rt == 12040);

  std::printf("DEVICE:%s\n", p.name);
  std::printf("PASS\n");
  return 0;
}
