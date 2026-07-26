// device_fn — __noinline__ device functions through the interpreter's call
// frames, compiled by real nvcc. Verified numerically.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CHECK_CUDA(call)                                                     \
  do {                                                                       \
    cudaError_t err__ = (call);                                             \
    if (err__ != cudaSuccess) {                                             \
      fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #call,  \
              cudaGetErrorString(err__));                                    \
      exit(1);                                                               \
    }                                                                       \
  } while (0)

__device__ __noinline__ float poly(float x) { return x * x + 2.0f * x + 3.0f; }

__device__ __noinline__ int gcd(int a, int b) {
  while (b != 0) {
    int t = b;
    b = a % b;
    a = t;
  }
  return a;
}

__global__ void apply(float* out, const float* in, int* g, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = poly(in[i]);
    g[i] = gcd(i + 12, 18);
  }
}

static int ref_gcd(int a, int b) {
  while (b != 0) {
    int t = b;
    b = a % b;
    a = t;
  }
  return a;
}

int main() {
  const int n = 3000;
  float* hin = (float*)malloc(n * sizeof(float));
  for (int i = 0; i < n; i++) hin[i] = (float)(i % 20) - 10.0f;

  float *din, *dout;
  int* dg;
  CHECK_CUDA(cudaMalloc(&din, n * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dout, n * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dg, n * sizeof(int)));
  CHECK_CUDA(cudaMemcpy(din, hin, n * sizeof(float), cudaMemcpyHostToDevice));

  apply<<<(n + 255) / 256, 256>>>(dout, din, dg, n);
  CHECK_CUDA(cudaGetLastError());

  float* hout = (float*)malloc(n * sizeof(float));
  int* hg = (int*)malloc(n * sizeof(int));
  CHECK_CUDA(cudaMemcpy(hout, dout, n * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(hg, dg, n * sizeof(int), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) {
    float x = hin[i];
    float want = x * x + 2.0f * x + 3.0f;
    if (hout[i] != want) {
      fprintf(stderr, "FAIL: poly out[%d]=%f want %f\n", i, hout[i], want);
      return 1;
    }
    if (hg[i] != ref_gcd(i + 12, 18)) {
      fprintf(stderr, "FAIL: gcd[%d]=%d want %d\n", i, hg[i], ref_gcd(i + 12, 18));
      return 1;
    }
  }
  printf("device functions verified: __noinline__ poly + loop-based gcd via call frames\n");
  printf("PASS\n");
  return 0;
}
