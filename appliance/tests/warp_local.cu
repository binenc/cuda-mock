// warp_local — compiled by real nvcc, executed by the PTX interpreter.
// Exercises warp shuffles/votes and per-thread local memory; verified.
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

__global__ void warp_reduce(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = (i < n) ? in[i] : 0.0f;
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  if ((threadIdx.x & 31u) == 0) atomicAdd(out, v);
}

__global__ void ballot_check(unsigned* out) {
  int lane = threadIdx.x & 31;
  unsigned b = __ballot_sync(0xffffffffu, lane >= 16);
  int all = __all_sync(0xffffffffu, 1);
  if (lane == 0) {
    out[0] = b;
    out[1] = (unsigned)all;
  }
}

__global__ void local_sel(int* out, const int* sel, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int buf[16];
  for (int k = 0; k < 16; k++) buf[k] = idx + k * k;
  out[idx] = buf[sel[idx] & 15];
}

int main() {
  const int n = 16 * 256;
  float* hin = (float*)malloc(n * sizeof(float));
  double expect = 0;
  for (int i = 0; i < n; i++) {
    hin[i] = 1.0f + (i % 3);
    expect += hin[i];
  }
  float *din, *dsum;
  CHECK_CUDA(cudaMalloc(&din, n * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dsum, sizeof(float)));
  CHECK_CUDA(cudaMemcpy(din, hin, n * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(dsum, 0, sizeof(float)));
  warp_reduce<<<n / 256, 256>>>(din, dsum, n);
  CHECK_CUDA(cudaGetLastError());
  float sum = -1;
  CHECK_CUDA(cudaMemcpy(&sum, dsum, sizeof(float), cudaMemcpyDeviceToHost));
  if (sum < (float)expect - 1 || sum > (float)expect + 1) {
    fprintf(stderr, "FAIL: warp reduce got %f want %f\n", sum, (float)expect);
    return 1;
  }
  printf("warp_reduce verified: __shfl_down_sync tree over %d elements\n", n);

  unsigned* db;
  CHECK_CUDA(cudaMalloc(&db, 2 * sizeof(unsigned)));
  ballot_check<<<1, 32>>>(db);
  CHECK_CUDA(cudaGetLastError());
  unsigned hb[2];
  CHECK_CUDA(cudaMemcpy(hb, db, sizeof(hb), cudaMemcpyDeviceToHost));
  if (hb[0] != 0xFFFF0000u || hb[1] != 1u) {
    fprintf(stderr, "FAIL: ballot=%08x all=%u\n", hb[0], hb[1]);
    return 1;
  }
  printf("ballot_check verified: __ballot_sync/__all_sync\n");

  int* dsel;
  int* dout;
  int* hsel = (int*)malloc(n * sizeof(int));
  for (int i = 0; i < n; i++) hsel[i] = (i * 5) % 16;
  CHECK_CUDA(cudaMalloc(&dsel, n * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&dout, n * sizeof(int)));
  CHECK_CUDA(cudaMemcpy(dsel, hsel, n * sizeof(int), cudaMemcpyHostToDevice));
  local_sel<<<n / 256, 256>>>(dout, dsel, n);
  CHECK_CUDA(cudaGetLastError());
  int* hout = (int*)malloc(n * sizeof(int));
  CHECK_CUDA(cudaMemcpy(hout, dout, n * sizeof(int), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) {
    int s = hsel[i] & 15;
    if (hout[i] != i + s * s) {
      fprintf(stderr, "FAIL: local_sel[%d]=%d want %d\n", i, hout[i], i + s * s);
      return 1;
    }
  }
  printf("local_sel verified: per-thread local memory\n");
  printf("PASS\n");
  return 0;
}
