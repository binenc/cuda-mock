// device_query — compiled by the REAL nvcc, served by the mock runtime.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      exit(1);                                                          \
    }                                                                   \
  } while (0)

int main() {
  int count = 0;
  CHECK(cudaGetDeviceCount(&count) == cudaSuccess);
  CHECK(count >= 1);

  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
  CHECK(prop.name[0] != '\0');
  CHECK(prop.warpSize == 32);
  CHECK(prop.major >= 7);
  CHECK(prop.totalGlobalMem > 0);

  int rt = 0, drv = 0;
  CHECK(cudaRuntimeGetVersion(&rt) == cudaSuccess);
  CHECK(cudaDriverGetVersion(&drv) == cudaSuccess);

  size_t free_mem = 0, total = 0;
  CHECK(cudaMemGetInfo(&free_mem, &total) == cudaSuccess);
  CHECK(free_mem <= total && total == prop.totalGlobalMem);

  printf("DEVICE:%s\n", prop.name);
  printf("compute %d.%d, %d SMs, %zu MB, runtime %d, driver %d\n", prop.major, prop.minor,
         prop.multiProcessorCount, prop.totalGlobalMem >> 20, rt, drv);
  printf("PASS\n");
  return 0;
}
