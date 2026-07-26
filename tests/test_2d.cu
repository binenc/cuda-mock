// 2D grid/block indexing with non-multiple dimensions (guarded early return).
#include <cuda_runtime.h>
#include "common.h"

__global__ void fill2d(float* img, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < w && y < h) img[y * w + x] = (float)(x + 3 * y);
}

int main() {
  const int w = 100, h = 60;
  float* d = nullptr;
  CHECK_CUDA(cudaMalloc(&d, w * h * sizeof(float)));
  CHECK_CUDA(cudaMemset(d, 0, w * h * sizeof(float)));

  dim3 block(16, 16);
  dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
  fill2d<<<grid, block>>>(d, w, h);
  CHECK_CUDA(cudaGetLastError());

  float* out = new float[w * h];
  CHECK_CUDA(cudaMemcpy(out, d, w * h * sizeof(float), cudaMemcpyDeviceToHost));
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) CHECK_NEAR(out[y * w + x], (float)(x + 3 * y), 1e-6);

  CHECK_CUDA(cudaFree(d));
  delete[] out;
  std::printf("PASS\n");
  return 0;
}
