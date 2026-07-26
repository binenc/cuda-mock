// reduction.cu — compiled by real nvcc, executed by the mock runtime's PTX
// interpreter. Exercises __shared__ memory + __syncthreads (bar.sync) and a
// __constant__ symbol. Results are verified numerically.
#include <cuda_runtime.h>

#include <cmath>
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

__constant__ float weights[4];

__global__ void block_reduce(const float* in, float* out, int n) {
  __shared__ float sdata[256];
  unsigned tid = threadIdx.x;
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  sdata[tid] = (i < (unsigned)n) ? in[i] : 0.0f;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, sdata[0]);
}

__global__ void weighted(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] * weights[i % 4];
}

int main() {
  const int block = 256;
  const int nblk = 64;
  const int n = block * nblk;

  float* hin = (float*)malloc(n * sizeof(float));
  double expect = 0;
  for (int i = 0; i < n; i++) {
    hin[i] = 1.0f + (i % 4);
    expect += hin[i];
  }

  float *din, *dsum;
  CHECK_CUDA(cudaMalloc(&din, n * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dsum, sizeof(float)));
  CHECK_CUDA(cudaMemcpy(din, hin, n * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(dsum, 0, sizeof(float)));

  // Shared-memory + __syncthreads reduction across 64 blocks.
  block_reduce<<<nblk, block>>>(din, dsum, n);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
  float sum = -1.0f;
  CHECK_CUDA(cudaMemcpy(&sum, dsum, sizeof(float), cudaMemcpyDeviceToHost));
  if (std::fabs(sum - (float)expect) > 1.0f) {
    fprintf(stderr, "FAIL: reduction got %f, want %f\n", sum, (float)expect);
    return 1;
  }
  printf("block_reduce verified: sum=%.0f over %d elements (shared mem + __syncthreads)\n",
         sum, n);

  // __constant__ symbol read back inside a kernel.
  float hw[4] = {10.0f, 20.0f, 30.0f, 40.0f};
  CHECK_CUDA(cudaMemcpyToSymbol(weights, hw, sizeof(hw)));
  float* dout;
  CHECK_CUDA(cudaMalloc(&dout, n * sizeof(float)));
  weighted<<<nblk, block>>>(din, dout, n);
  CHECK_CUDA(cudaGetLastError());
  float* hout = (float*)malloc(n * sizeof(float));
  CHECK_CUDA(cudaMemcpy(hout, dout, n * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) {
    float want = hin[i] * hw[i % 4];
    if (std::fabs(hout[i] - want) > 1e-3f) {
      fprintf(stderr, "FAIL: weighted[%d]=%f want %f (__constant__ read)\n", i, hout[i], want);
      return 1;
    }
  }
  printf("weighted verified: __constant__ symbol read correctly in kernel\n");

  CHECK_CUDA(cudaFree(din));
  CHECK_CUDA(cudaFree(dsum));
  CHECK_CUDA(cudaFree(dout));
  free(hin);
  free(hout);
  printf("PASS\n");
  return 0;
}
