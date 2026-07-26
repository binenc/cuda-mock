// Warp-level primitives: shuffles, votes, activemask, partial warps, and the
// block-level __syncthreads_count/and/or reductions.
#include <cuda_runtime.h>
#include "common.h"

__global__ void warp_reduce(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = (i < n) ? in[i] : 0.0f;
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  if ((threadIdx.x & 31u) == 0) atomicAdd(out, v);
}

__global__ void butterfly_allsum(float* out) {
  int lane = threadIdx.x & 31;
  float v = (float)lane;
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  out[threadIdx.x] = v;  // every lane ends with 0+1+...+31 = 496
}

__global__ void vote_kernel(unsigned* out) {
  int lane = threadIdx.x & 31;
  // Read activemask before the first rendezvous: no lane can have exited yet,
  // because every lane must still arrive at the votes below.
  unsigned am = __activemask();
  unsigned ballot = __ballot_sync(0xffffffffu, lane % 2);
  int any = __any_sync(0xffffffffu, lane == 5);
  int all = __all_sync(0xffffffffu, lane < 32);
  int none = __any_sync(0xffffffffu, 0);
  if (lane == 0) {
    out[0] = ballot;
    out[1] = (unsigned)any;
    out[2] = (unsigned)all;
    out[3] = (unsigned)none;
    out[4] = am;
  }
}

__global__ void shfl_misc(int* out) {
  int lane = threadIdx.x & 31;
  int bcast = __shfl_sync(0xffffffffu, lane * 7, 3);  // everyone reads lane 3
  int up = __shfl_up_sync(0xffffffffu, lane, 1);      // lane i reads i-1; lane 0 keeps own
  out[lane] = bcast * 100 + up;
  __syncwarp();
}

// Launched with blockDim = 48: warp 1 has only 16 valid lanes; the missing
// lanes must be excused from full-mask shuffles instead of deadlocking.
// A shuffle whose source lane doesn't exist returns the caller's own value
// (as on real hardware), so the correct pattern guards each addition.
__global__ void partial_warp_reduce(const int* in, int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x & 31;
  int nlanes = (int)blockDim.x - (int)(threadIdx.x & ~31u);
  if (nlanes > 32) nlanes = 32;
  int v = (i < n) ? in[i] : 0;
  for (int off = 16; off > 0; off >>= 1) {
    int other = __shfl_down_sync(0xffffffffu, v, off);
    if (lane + off < nlanes) v += other;
  }
  if (lane == 0) atomicAdd(out, v);
}

__global__ void sync_reductions(int* out) {
  int cnt = __syncthreads_count(threadIdx.x < 100);
  int all = __syncthreads_and(threadIdx.x < 1024);
  int any = __syncthreads_or(threadIdx.x == 5000);
  if (threadIdx.x == 0) {
    out[0] = cnt;
    out[1] = all;
    out[2] = any;
  }
}

int main() {
  // Full-warp shuffle-down tree reduction across 8 blocks.
  const int n = 8 * 256;
  float* hin = new float[n];
  for (int i = 0; i < n; i++) hin[i] = 1.0f;
  float *din, *dsum;
  CHECK_CUDA(cudaMalloc(&din, n * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dsum, sizeof(float)));
  CHECK_CUDA(cudaMemcpy(din, hin, n * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(dsum, 0, sizeof(float)));
  warp_reduce<<<8, 256>>>(din, dsum, n);
  CHECK_CUDA(cudaGetLastError());
  float sum = 0;
  CHECK_CUDA(cudaMemcpy(&sum, dsum, sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_NEAR(sum, (float)n, 0.5);

  // XOR butterfly: every lane of both warps holds the warp total.
  float* dbf;
  CHECK_CUDA(cudaMalloc(&dbf, 64 * sizeof(float)));
  butterfly_allsum<<<1, 64>>>(dbf);
  CHECK_CUDA(cudaGetLastError());
  float hbf[64];
  CHECK_CUDA(cudaMemcpy(hbf, dbf, sizeof(hbf), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 64; i++) CHECK_NEAR(hbf[i], 496.0f, 1e-3);

  // Votes.
  unsigned* dv;
  CHECK_CUDA(cudaMalloc(&dv, 5 * sizeof(unsigned)));
  vote_kernel<<<1, 32>>>(dv);
  CHECK_CUDA(cudaGetLastError());
  unsigned hv[5];
  CHECK_CUDA(cudaMemcpy(hv, dv, sizeof(hv), cudaMemcpyDeviceToHost));
  CHECK(hv[0] == 0xAAAAAAAAu);  // odd lanes
  CHECK(hv[1] == 1u);           // any(lane == 5)
  CHECK(hv[2] == 1u);           // all(lane < 32)
  CHECK(hv[3] == 0u);           // any(false)
  CHECK(hv[4] == 0xFFFFFFFFu);  // full warp active

  // Broadcast + shift-up.
  int* dm;
  CHECK_CUDA(cudaMalloc(&dm, 32 * sizeof(int)));
  shfl_misc<<<1, 32>>>(dm);
  CHECK_CUDA(cudaGetLastError());
  int hm[32];
  CHECK_CUDA(cudaMemcpy(hm, dm, sizeof(hm), cudaMemcpyDeviceToHost));
  for (int lane = 0; lane < 32; lane++)
    CHECK(hm[lane] == 21 * 100 + (lane == 0 ? 0 : lane - 1));

  // Partial warp (blockDim 48 -> warp 1 has 16 lanes) with a full mask.
  const int pn = 96;
  int* dip;
  int* dps;
  int hp[pn];
  for (int i = 0; i < pn; i++) hp[i] = 1;
  CHECK_CUDA(cudaMalloc(&dip, sizeof(hp)));
  CHECK_CUDA(cudaMalloc(&dps, sizeof(int)));
  CHECK_CUDA(cudaMemcpy(dip, hp, sizeof(hp), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(dps, 0, sizeof(int)));
  partial_warp_reduce<<<2, 48>>>(dip, dps, pn);
  CHECK_CUDA(cudaGetLastError());
  int psum = 0;
  CHECK_CUDA(cudaMemcpy(&psum, dps, sizeof(int), cudaMemcpyDeviceToHost));
  CHECK(psum == pn);

  // Block-wide predicate reductions.
  int* dr;
  CHECK_CUDA(cudaMalloc(&dr, 3 * sizeof(int)));
  sync_reductions<<<1, 256>>>(dr);
  CHECK_CUDA(cudaGetLastError());
  int hr[3];
  CHECK_CUDA(cudaMemcpy(hr, dr, sizeof(hr), cudaMemcpyDeviceToHost));
  CHECK(hr[0] == 100);
  CHECK(hr[1] == 1);
  CHECK(hr[2] == 0);

  CHECK_CUDA(cudaFree(din));
  CHECK_CUDA(cudaFree(dsum));
  CHECK_CUDA(cudaFree(dbf));
  CHECK_CUDA(cudaFree(dv));
  CHECK_CUDA(cudaFree(dm));
  CHECK_CUDA(cudaFree(dip));
  CHECK_CUDA(cudaFree(dps));
  CHECK_CUDA(cudaFree(dr));
  delete[] hin;
  std::printf("PASS\n");
  return 0;
}
