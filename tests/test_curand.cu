// cuRAND: host generator (uniform/normal, determinism, statistics) and the
// device API (curand_init/curand_uniform inside a kernel).
#include <cuda_runtime.h>
#include <curand.h>
#include <curand_kernel.h>
#include "common.h"

__global__ void dev_uniform(float* out, int n, unsigned long long seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    curandState st;
    curand_init(seed, i, 0, &st);
    out[i] = curand_uniform(&st);
  }
}

int main() {
  const int n = 200000;
  curandGenerator_t gen;
  CHECK(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT) == CURAND_STATUS_SUCCESS);
  CHECK(curandSetPseudoRandomGeneratorSeed(gen, 5678ULL) == CURAND_STATUS_SUCCESS);

  float* d = nullptr;
  CHECK_CUDA(cudaMalloc(&d, n * sizeof(float)));
  float* h = new float[n];

  // Uniform in (0,1], mean ~ 0.5.
  CHECK(curandGenerateUniform(gen, d, n) == CURAND_STATUS_SUCCESS);
  CHECK_CUDA(cudaMemcpy(h, d, n * sizeof(float), cudaMemcpyDeviceToHost));
  double sum = 0;
  for (int i = 0; i < n; i++) {
    CHECK(h[i] > 0.0f && h[i] <= 1.0f);
    sum += h[i];
  }
  CHECK_NEAR(sum / n, 0.5, 0.01);

  // Determinism: same seed + offset reproduces the exact stream.
  float* d2 = nullptr;
  CHECK_CUDA(cudaMalloc(&d2, n * sizeof(float)));
  CHECK(curandSetPseudoRandomGeneratorSeed(gen, 5678ULL) == CURAND_STATUS_SUCCESS);
  CHECK(curandSetGeneratorOffset(gen, 0) == CURAND_STATUS_SUCCESS);
  CHECK(curandGenerateUniform(gen, d2, n) == CURAND_STATUS_SUCCESS);
  float* h2 = new float[n];
  CHECK_CUDA(cudaMemcpy(h2, d2, n * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) CHECK(h[i] == h2[i]);

  // Normal: mean ~ 0, variance ~ 1.
  CHECK(curandSetGeneratorOffset(gen, 0) == CURAND_STATUS_SUCCESS);
  CHECK(curandGenerateNormal(gen, d, n, 0.0f, 1.0f) == CURAND_STATUS_SUCCESS);
  CHECK_CUDA(cudaMemcpy(h, d, n * sizeof(float), cudaMemcpyDeviceToHost));
  double s = 0, s2 = 0;
  for (int i = 0; i < n; i++) {
    s += h[i];
    s2 += (double)h[i] * h[i];
  }
  double mean = s / n;
  CHECK_NEAR(mean, 0.0, 0.02);
  CHECK_NEAR(s2 / n - mean * mean, 1.0, 0.05);

  // Device API: per-thread curand_init/curand_uniform.
  float* dd = nullptr;
  CHECK_CUDA(cudaMalloc(&dd, n * sizeof(float)));
  dev_uniform<<<(n + 255) / 256, 256>>>(dd, n, 999ULL);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemcpy(h, dd, n * sizeof(float), cudaMemcpyDeviceToHost));
  double dsum = 0;
  for (int i = 0; i < n; i++) {
    CHECK(h[i] > 0.0f && h[i] <= 1.0f);
    dsum += h[i];
  }
  CHECK_NEAR(dsum / n, 0.5, 0.01);

  CHECK(curandDestroyGenerator(gen) == CURAND_STATUS_SUCCESS);
  CHECK_CUDA(cudaFree(d));
  CHECK_CUDA(cudaFree(d2));
  CHECK_CUDA(cudaFree(dd));
  delete[] h;
  delete[] h2;
  std::printf("PASS\n");
  return 0;
}
