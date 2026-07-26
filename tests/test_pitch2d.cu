// Pitched allocations and 2D copies/memsets.
#include <cuda_runtime.h>
#include "common.h"

__global__ void scale2d(float* img, size_t pitch, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < w && y < h) {
    float* row = (float*)((char*)img + y * pitch);
    row[x] *= 2.0f;
  }
}

int main() {
  const int w = 70, h = 40;  // deliberately not pitch-aligned
  float* d = nullptr;
  size_t pitch = 0;
  CHECK_CUDA(cudaMallocPitch(&d, &pitch, w * sizeof(float), h));
  CHECK(pitch >= w * sizeof(float));
  CHECK(pitch % 256 == 0);

  float* hsrc = new float[w * h];
  for (int i = 0; i < w * h; i++) hsrc[i] = (float)(i % 13);
  CHECK_CUDA(cudaMemcpy2D(d, pitch, hsrc, w * sizeof(float), w * sizeof(float), h,
                          cudaMemcpyHostToDevice));

  dim3 block(16, 16);
  dim3 grid((w + 15) / 16, (h + 15) / 16);
  scale2d<<<grid, block>>>(d, pitch, w, h);
  CHECK_CUDA(cudaGetLastError());

  float* hdst = new float[w * h];
  CHECK_CUDA(cudaMemcpy2D(hdst, w * sizeof(float), d, pitch, w * sizeof(float), h,
                          cudaMemcpyDeviceToHost));
  for (int i = 0; i < w * h; i++) CHECK_NEAR(hdst[i], 2.0f * (i % 13), 1e-6);

  CHECK_CUDA(cudaMemset2D(d, pitch, 0, w * sizeof(float), h));
  CHECK_CUDA(cudaMemcpy2D(hdst, w * sizeof(float), d, pitch, w * sizeof(float), h,
                          cudaMemcpyDeviceToHost));
  for (int i = 0; i < w * h; i++) CHECK(hdst[i] == 0.0f);

  // width > pitch must be rejected.
  CHECK(cudaMemcpy2D(d, 16, hsrc, w * sizeof(float), w * sizeof(float), h,
                     cudaMemcpyHostToDevice) == cudaErrorInvalidPitchValue);
  cudaGetLastError();

  // Copies past the end of the pitched allocation must be caught.
  CHECK(cudaMemcpy2D(d, pitch, hsrc, w * sizeof(float), w * sizeof(float), h + h,
                     cudaMemcpyHostToDevice) == cudaErrorInvalidValue);
  cudaGetLastError();

  CHECK_CUDA(cudaFree(d));
  delete[] hsrc;
  delete[] hdst;
  std::printf("PASS\n");
  return 0;
}
