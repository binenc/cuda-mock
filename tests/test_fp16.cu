// Half precision: conversions, arithmetic, __half2, and a kernel over __half.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "common.h"

__global__ void half_saxpy(__half* y, const __half* x, __half a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __hfma(a, x[i], y[i]);
}

int main() {
  // Exact conversions (values representable in binary16).
  CHECK(__half2float(__float2half(0.5f)) == 0.5f);
  CHECK(__half2float(__float2half(-2.0f)) == -2.0f);
  CHECK(__half2float(__float2half(1024.0f)) == 1024.0f);
  CHECK((float)__half(3) == 3.0f);

  // Rounding: 1/3 is inexact in fp16, error must be within half-epsilon.
  float third = __half2float(__float2half(1.0f / 3.0f));
  CHECK_NEAR(third, 1.0f / 3.0f, 1e-3);

  // Arithmetic and comparisons.
  __half a = 1.5f, b = 2.5f;
  CHECK((float)(a + b) == 4.0f);
  CHECK((float)(b - a) == 1.0f);
  CHECK((float)(a * b) == 3.75f);
  CHECK((float)__hfma(a, b, __half(0.25f)) == 4.0f);
  CHECK(__heq(__hmax(a, b), b));
  CHECK(a < b && b > a && a != b);
  CHECK((float)__habs(__half(-7.0f)) == 7.0f);

  // Bit-level roundtrip through the raw representation.
  __half one = 1.0f;
  CHECK(__half_as_ushort(one) == 0x3C00);
  CHECK((float)__ushort_as_half(0xC000) == -2.0f);

  // __half2 lane ops.
  __half2 v = __floats2half2_rn(1.0f, 2.0f);
  __half2 w2 = __hadd2(v, v);
  CHECK(__low2float(w2) == 2.0f && __high2float(w2) == 4.0f);
  float2 f2 = __half22float2(__hmul2(v, v));
  CHECK(f2.x == 1.0f && f2.y == 4.0f);

  // Kernel over device __half arrays: y = a*x + y.
  const int n = 512;
  __half* hx = new __half[n];
  __half* hy = new __half[n];
  for (int i = 0; i < n; i++) {
    hx[i] = __float2half((float)(i % 8));
    hy[i] = __float2half(1.0f);
  }
  __half *dx, *dy;
  CHECK_CUDA(cudaMalloc(&dx, n * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&dy, n * sizeof(__half)));
  CHECK_CUDA(cudaMemcpy(dx, hx, n * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dy, hy, n * sizeof(__half), cudaMemcpyHostToDevice));
  half_saxpy<<<(n + 127) / 128, 128>>>(dy, dx, __float2half(2.0f), n);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemcpy(hy, dy, n * sizeof(__half), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) CHECK_NEAR((float)hy[i], 2.0f * (i % 8) + 1.0f, 1e-2);

  CHECK_CUDA(cudaFree(dx));
  CHECK_CUDA(cudaFree(dy));
  delete[] hx;
  delete[] hy;
  std::printf("PASS\n");
  return 0;
}
