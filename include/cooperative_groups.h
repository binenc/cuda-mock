// cooperative_groups.h — cumock's subset of CUDA cooperative groups: the
// thread_block group, warp-sized tiles (thread_block_tile / tiled_partition),
// their sync()/shfl()/reduce(), and cg::plus/min/max. Built on the runtime's
// __syncthreads / __shfl_*_sync, so it runs on the CPU like everything else.
#pragma once

#include "cuda_runtime.h"

namespace cooperative_groups {

class thread_block {
 public:
  void sync() const { __syncthreads(); }
  unsigned size() const { return blockDim.x * blockDim.y * blockDim.z; }
  unsigned thread_rank() const {
    return (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  }
  dim3 group_index() const { return dim3(blockIdx.x, blockIdx.y, blockIdx.z); }
  dim3 thread_index() const { return dim3(threadIdx.x, threadIdx.y, threadIdx.z); }
  dim3 group_dim() const { return blockDim; }
};

inline thread_block this_thread_block() { return thread_block(); }

// A statically-sized tile (Size must divide the warp: 1,2,4,8,16,32).
template <unsigned Size>
class thread_block_tile {
 public:
  unsigned size() const { return Size; }
  unsigned thread_rank() const { return this_thread_block().thread_rank() % Size; }
  unsigned meta_group_rank() const { return this_thread_block().thread_rank() / Size; }
  void sync() const { __syncwarp(0xffffffffu); }
  template <class T>
  T shfl(T v, int src) const { return __shfl_sync(0xffffffffu, v, src, (int)Size); }
  template <class T>
  T shfl_down(T v, unsigned delta) const {
    return __shfl_down_sync(0xffffffffu, v, delta, (int)Size);
  }
  template <class T>
  T shfl_up(T v, unsigned delta) const {
    return __shfl_up_sync(0xffffffffu, v, delta, (int)Size);
  }
  template <class T>
  T shfl_xor(T v, int mask) const { return __shfl_xor_sync(0xffffffffu, v, mask, (int)Size); }
};

template <unsigned Size>
thread_block_tile<Size> tiled_partition(const thread_block&) {
  return thread_block_tile<Size>();
}

template <class T>
struct plus {
  T operator()(T a, T b) const { return a + b; }
};
template <class T>
struct less {
  T operator()(T a, T b) const { return a < b ? a : b; }
};
template <class T>
struct greater {
  T operator()(T a, T b) const { return a > b ? a : b; }
};

// Warp/tile reduction: every lane returns the reduced value.
template <unsigned Size, class T, class Op>
T reduce(const thread_block_tile<Size>& g, T val, Op op) {
  for (unsigned off = Size / 2; off > 0; off >>= 1) val = op(val, g.shfl_xor(val, (int)off));
  return val;
}

}  // namespace cooperative_groups
