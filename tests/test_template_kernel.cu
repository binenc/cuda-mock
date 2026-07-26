// Template kernels: explicit template arguments, argument deduction, and
// namespace-qualified launches.
#include <cuda_runtime.h>
#include "common.h"

namespace nk {

template <class T>
__global__ void scale(T* p, T v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] *= v;
}

__global__ void plain(int* p) { p[threadIdx.x] += 1; }

}  // namespace nk

int main() {
  const int n = 256;

  float* df = nullptr;
  CHECK_CUDA(cudaMalloc(&df, n * sizeof(float)));
  float* hf = new float[n];
  for (int i = 0; i < n; i++) hf[i] = (float)i;
  CHECK_CUDA(cudaMemcpy(df, hf, n * sizeof(float), cudaMemcpyHostToDevice));
  nk::scale<float><<<4, 64>>>(df, 3.0f, n);  // explicit template args
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemcpy(hf, df, n * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) CHECK_NEAR(hf[i], 3.0f * i, 1e-5);

  int* di = nullptr;
  CHECK_CUDA(cudaMalloc(&di, n * sizeof(int)));
  int* hi = new int[n];
  for (int i = 0; i < n; i++) hi[i] = i;
  CHECK_CUDA(cudaMemcpy(di, hi, n * sizeof(int), cudaMemcpyHostToDevice));
  nk::scale<<<4, 64>>>(di, 2, n);  // deduced template args
  CHECK_CUDA(cudaGetLastError());
  nk::plain<<<1, 64>>>(di);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemcpy(hi, di, n * sizeof(int), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 64; i++) CHECK(hi[i] == 2 * i + 1);
  for (int i = 64; i < n; i++) CHECK(hi[i] == 2 * i);

  CHECK_CUDA(cudaFree(df));
  CHECK_CUDA(cudaFree(di));
  delete[] hf;
  delete[] hi;
  std::printf("PASS\n");
  return 0;
}
