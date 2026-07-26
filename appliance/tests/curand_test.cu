// curand_test — real nvcc + -lcurand against the mock libcurand.so.10.
#include <cuda_runtime.h>
#include <curand.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

int main() {
  curandGenerator_t gen;
  if (curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT) != CURAND_STATUS_SUCCESS) {
    printf("FAIL: create\n");
    return 1;
  }
  curandSetPseudoRandomGeneratorSeed(gen, 42ULL);

  const int n = 200000;
  float* d;
  if (cudaMalloc(&d, n * sizeof(float)) != cudaSuccess) {
    printf("FAIL: malloc\n");
    return 1;
  }
  if (curandGenerateUniform(gen, d, n) != CURAND_STATUS_SUCCESS) {
    printf("FAIL: generate\n");
    return 1;
  }
  float* h = (float*)malloc(n * sizeof(float));
  cudaMemcpy(h, d, n * sizeof(float), cudaMemcpyDeviceToHost);

  double sum = 0;
  for (int i = 0; i < n; i++) {
    if (!(h[i] > 0.0f && h[i] <= 1.0f)) {
      printf("FAIL: out of range at %d: %f\n", i, h[i]);
      return 1;
    }
    sum += h[i];
  }
  double mean = sum / n;
  if (std::fabs(mean - 0.5) > 0.02) {
    printf("FAIL: mean %f\n", mean);
    return 1;
  }
  printf("curand uniform verified: mean=%.4f over %d samples (mock libcurand on CPU)\n", mean, n);

  curandDestroyGenerator(gen);
  cudaFree(d);
  free(h);
  printf("PASS\n");
  return 0;
}
