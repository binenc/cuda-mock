// Cooperative groups: thread_block sync + warp-tile reduce/shfl.
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include "common.h"

namespace cg = cooperative_groups;

// Each 32-lane tile reduces its lane values; lane 0 writes the tile sum.
__global__ void tile_reduce(const int* in, int* out, int n) {
  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<32> tile = cg::tiled_partition<32>(block);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int v = (i < n) ? in[i] : 0;
  int s = cg::reduce(tile, v, cg::plus<int>());
  if (tile.thread_rank() == 0) out[i / 32] = s;
}

// block.sync() shared-memory reduction.
__global__ void block_sum(const int* in, int* out, int n) {
  __shared__ int sdata[256];
  cg::thread_block block = cg::this_thread_block();
  unsigned t = block.thread_rank();
  sdata[t] = (blockIdx.x * blockDim.x + t < (unsigned)n) ? in[blockIdx.x * blockDim.x + t] : 0;
  block.sync();
  for (unsigned s = block.size() / 2; s > 0; s >>= 1) {
    if (t < s) sdata[t] += sdata[t + s];
    block.sync();
  }
  if (t == 0) atomicAdd(out, sdata[0]);
}

int main() {
  const int n = 64 * 32;  // 64 tiles
  int* hin = new int[n];
  for (int i = 0; i < n; i++) hin[i] = 1 + (i % 4);

  int *din, *dtile;
  CHECK_CUDA(cudaMalloc(&din, n * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&dtile, (n / 32) * sizeof(int)));
  CHECK_CUDA(cudaMemcpy(din, hin, n * sizeof(int), cudaMemcpyHostToDevice));

  tile_reduce<<<n / 256, 256>>>(din, dtile, n);
  CHECK_CUDA(cudaGetLastError());
  int* htile = new int[n / 32];
  CHECK_CUDA(cudaMemcpy(htile, dtile, (n / 32) * sizeof(int), cudaMemcpyDeviceToHost));
  for (int t = 0; t < n / 32; t++) {
    int expect = 0;
    for (int l = 0; l < 32; l++) expect += hin[t * 32 + l];
    CHECK(htile[t] == expect);
  }

  int* dsum;
  CHECK_CUDA(cudaMalloc(&dsum, sizeof(int)));
  CHECK_CUDA(cudaMemset(dsum, 0, sizeof(int)));
  block_sum<<<n / 256, 256>>>(din, dsum, n);
  CHECK_CUDA(cudaGetLastError());
  int total = 0;
  CHECK_CUDA(cudaMemcpy(&total, dsum, sizeof(int), cudaMemcpyDeviceToHost));
  int expect = 0;
  for (int i = 0; i < n; i++) expect += hin[i];
  CHECK(total == expect);

  CHECK_CUDA(cudaFree(din));
  CHECK_CUDA(cudaFree(dtile));
  CHECK_CUDA(cudaFree(dsum));
  delete[] hin;
  delete[] htile;
  std::printf("PASS\n");
  return 0;
}
