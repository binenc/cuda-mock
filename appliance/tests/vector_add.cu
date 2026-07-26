// vector_add — compiled by the REAL nvcc, executed by the mock runtime's PTX
// interpreter. Results are verified numerically: this is real execution.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CHECK_CUDA(call)                                                     \
  do {                                                                       \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
      fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #call,   \
              cudaGetErrorString(err__));                                    \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

__global__ void saxpyStride(int n, float alpha, const float* x, float* y) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    y[i] = alpha * x[i] + y[i];
}

int main() {
  const int n = 100000;  // not a multiple of the block size
  float* ha = (float*)malloc(n * sizeof(float));
  float* hb = (float*)malloc(n * sizeof(float));
  float* hc = (float*)malloc(n * sizeof(float));
  for (int i = 0; i < n; i++) {
    ha[i] = (float)(i % 100);
    hb[i] = 2.0f * (i % 50);
  }

  float *da, *db, *dc;
  CHECK_CUDA(cudaMalloc(&da, n * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&db, n * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dc, n * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(da, ha, n * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(db, hb, n * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(dc, 0, n * sizeof(float)));

  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  CHECK_CUDA(cudaEventRecord(start));
  vectorAdd<<<(n + 255) / 256, 256>>>(da, db, dc, n);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaDeviceSynchronize());

  float ms = -1.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

  // The kernel really ran: verify every element.
  CHECK_CUDA(cudaMemcpy(hc, dc, n * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) {
    float want = (float)(i % 100) + 2.0f * (i % 50);
    if (hc[i] != want) {
      fprintf(stderr, "FAIL: c[%d] = %f, want %f (kernel did not execute correctly)\n", i,
              hc[i], want);
      return 1;
    }
  }
  printf("vectorAdd verified: %d elements in %.2f ms (PTX-interpreted on CPU)\n", n, ms);

  // Grid-stride saxpy: backward branches through the interpreter.
  saxpyStride<<<64, 256>>>(n, 3.0f, da, dc);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemcpy(hc, dc, n * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) {
    float want = 3.0f * (i % 100) + ((float)(i % 100) + 2.0f * (i % 50));
    if (std::fabs(hc[i] - want) > 1e-4f) {
      fprintf(stderr, "FAIL: saxpy c[%d] = %f, want %f\n", i, hc[i], want);
      return 1;
    }
  }
  printf("saxpyStride verified: grid-stride loop executed correctly\n");

  CHECK_CUDA(cudaFree(da));
  CHECK_CUDA(cudaFree(db));
  CHECK_CUDA(cudaFree(dc));
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  free(ha);
  free(hb);
  free(hc);
  printf("PASS\n");
  return 0;
}
