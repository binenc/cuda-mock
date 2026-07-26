// cumock/launch.h — kernel execution engine.
//
// Execution model: blocks run one at a time (so `__shared__ -> static`
// variables are correctly shared per block); the threads of a block run
// concurrently as a team of OS threads so __syncthreads() has real barrier
// semantics. Warp-level primitives are rendezvous points among the 32 OS
// threads of a warp (see WarpTeam). Launches are synchronous — when the
// launch statement returns, the kernel has finished.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "device.h"
#include "errors.h"
#include "streams_events.h"
#include "types.h"

inline thread_local uint3 threadIdx = {0, 0, 0};
inline thread_local uint3 blockIdx = {0, 0, 0};
inline thread_local dim3 blockDim = dim3(1, 1, 1);
inline thread_local dim3 gridDim = dim3(1, 1, 1);
constexpr int warpSize = 32;

namespace cumock {
namespace detail {

// Barrier that also models Volta+ semantics: a thread that returns from the
// kernel body counts as "arrived" for __syncthreads, so guarded early-exit
// kernels don't deadlock. Also aggregates predicates for
// __syncthreads_count/and/or, which share the barrier.
class BlockSync {
 public:
  struct AggResult {
    int count;
    int all_true;
    int any_true;
  };

  BlockSync(std::size_t nthreads, std::function<void()> on_block_boundary)
      : total_(nthreads), in_kernel_(nthreads), on_boundary_(std::move(on_block_boundary)) {}

  void sync() { sync_agg(0, false); }

  AggResult sync_agg(int pred, bool contribute) {
    std::unique_lock<std::mutex> lk(m_);
    if (contribute) {
      agg_.count += (pred != 0);
      agg_.all_true = agg_.all_true && (pred != 0);
      agg_.any_true = agg_.any_true || (pred != 0);
    }
    if (sync_waiting_ + 1 == in_kernel_) {
      finalize_agg();
      sync_waiting_ = 0;
      ++sync_gen_;
      cv_.notify_all();
    } else {
      ++sync_waiting_;
      std::size_t gen = sync_gen_;
      cv_.wait(lk, [&] { return gen != sync_gen_; });
    }
    return result_;
  }

  void block_end() {
    std::unique_lock<std::mutex> lk(m_);
    --in_kernel_;
    if (in_kernel_ == 0) {
      // All threads are parked here, so it is safe to reset per-block state
      // (warp live masks) before releasing everyone into the next block.
      if (on_boundary_) on_boundary_();
      in_kernel_ = total_;
      ++block_gen_;
      cv_.notify_all();
      return;
    }
    // A thread that returned from the kernel counts as "arrived" for
    // __syncthreads (Volta+ semantics); release waiters it was blocking.
    if (sync_waiting_ > 0 && sync_waiting_ == in_kernel_) {
      finalize_agg();
      sync_waiting_ = 0;
      ++sync_gen_;
      cv_.notify_all();
    }
    std::size_t gen = block_gen_;
    cv_.wait(lk, [&] { return gen != block_gen_; });
  }

 private:
  void finalize_agg() {
    result_ = agg_;
    agg_ = AggResult{0, 1, 0};
  }

  std::mutex m_;
  std::condition_variable cv_;
  std::size_t total_;
  std::size_t in_kernel_;
  std::size_t sync_waiting_ = 0;
  std::size_t sync_gen_ = 0;
  std::size_t block_gen_ = 0;
  std::function<void()> on_boundary_;
  AggResult agg_{0, 1, 0};
  AggResult result_{0, 1, 0};
};

// Rendezvous point for the (up to) 32 OS threads of one warp. Warp intrinsics
// are two-phase exchanges keyed by the participation mask: every live lane
// named in the mask deposits a value, the group is released to read the slot
// array, and the round closes when all depositors have departed. Lanes that
// exited the kernel are excused (Volta-style), so guarded early exits don't
// deadlock warp ops in the remaining lanes.
class WarpTeam {
 public:
  void configure(unsigned valid_lanes) {
    valid_ = valid_lanes;
    live_ = valid_lanes;
  }

  void lane_exit(unsigned lane) {
    std::lock_guard<std::mutex> lk(m_);
    live_ &= ~(1u << lane);
    cv_.notify_all();
  }

  void reset_live() {
    std::lock_guard<std::mutex> lk(m_);
    live_ = valid_;
  }

  unsigned active_mask() {
    std::lock_guard<std::mutex> lk(m_);
    return live_;
  }

  // Deposit `value`, wait for every live lane in `mask`, then snapshot the
  // slot array and the set of lanes that actually deposited.
  void exchange(unsigned mask, unsigned lane, std::uint64_t value, std::uint64_t out_slots[32],
                unsigned* out_deposited) {
    const unsigned bit = 1u << lane;
    std::unique_lock<std::mutex> lk(m_);
    Group& g = groups_[mask];
    cv_.wait(lk, [&] { return !g.collecting; });  // previous round fully drained
    g.slots[lane] = value;
    g.deposited |= bit;
    auto complete = [&] {
      unsigned needed = mask & valid_ & live_;
      return (g.deposited & needed) == needed;
    };
    if (complete()) {
      g.collecting = true;
      cv_.notify_all();
    } else {
      cv_.wait(lk, [&] {
        if (!g.collecting && complete()) {  // a lane exit may complete the group
          g.collecting = true;
          cv_.notify_all();
        }
        return g.collecting;
      });
    }
    std::memcpy(out_slots, g.slots, sizeof(g.slots));
    *out_deposited = g.deposited;
    g.departed |= bit;
    if (g.departed == g.deposited) {
      g.deposited = 0;
      g.departed = 0;
      g.collecting = false;
      cv_.notify_all();
    }
  }

 private:
  struct Group {
    std::uint64_t slots[32] = {};
    unsigned deposited = 0;
    unsigned departed = 0;
    bool collecting = false;
  };

  std::mutex m_;
  std::condition_variable cv_;
  unsigned valid_ = 0;
  unsigned live_ = 0;
  std::map<unsigned, Group> groups_;
};

inline thread_local BlockSync* t_sync = nullptr;
inline thread_local WarpTeam* t_warp = nullptr;
inline thread_local unsigned t_lane = 0;
inline thread_local void* t_dyn_shared = nullptr;

inline void* dynamic_shared_ptr() { return t_dyn_shared; }

inline void run_grid(dim3 grid, dim3 block, std::size_t shmem,
                     const std::function<void()>& body) {
  const std::size_t nthr = (std::size_t)block.x * block.y * block.z;
  const std::size_t nblocks = (std::size_t)grid.x * grid.y * grid.z;

  std::unique_ptr<unsigned char[]> dyn_store;
  void* dyn = nullptr;
  if (shmem) {
    dyn_store.reset(new unsigned char[shmem + 16]);
    dyn = (void*)(((std::uintptr_t)dyn_store.get() + 15) & ~(std::uintptr_t)15);
  }

  std::vector<WarpTeam> warps(nthr > 1 ? (nthr + 31) / 32 : 0);
  for (std::size_t w = 0; w < warps.size(); ++w) {
    unsigned lanes = (unsigned)((nthr - w * 32 < 32) ? nthr - w * 32 : 32);
    warps[w].configure(lanes == 32 ? 0xffffffffu : ((1u << lanes) - 1u));
  }

  BlockSync sync(nthr, [&warps] {
    for (auto& w : warps) w.reset_live();
  });

  auto worker = [&](std::size_t tid) {
    gridDim = grid;
    blockDim = block;
    threadIdx.x = (unsigned)(tid % block.x);
    threadIdx.y = (unsigned)((tid / block.x) % block.y);
    threadIdx.z = (unsigned)(tid / ((std::size_t)block.x * block.y));
    t_sync = (nthr > 1) ? &sync : nullptr;
    t_warp = (nthr > 1) ? &warps[tid / 32] : nullptr;
    t_lane = (unsigned)(tid % 32);
    t_dyn_shared = dyn;
    for (std::size_t b = 0; b < nblocks; ++b) {
      blockIdx.x = (unsigned)(b % grid.x);
      blockIdx.y = (unsigned)((b / grid.x) % grid.y);
      blockIdx.z = (unsigned)(b / ((std::size_t)grid.x * grid.y));
      body();
      if (nthr > 1) {
        t_warp->lane_exit(t_lane);
        sync.block_end();
      }
    }
    t_sync = nullptr;
    t_warp = nullptr;
    t_dyn_shared = nullptr;
  };

  if (nthr == 1) {
    worker(0);
    return;
  }
  std::vector<std::thread> team;
  team.reserve(nthr - 1);
  for (std::size_t t = 1; t < nthr; ++t) team.emplace_back(worker, t);
  worker(0);
  for (auto& th : team) th.join();
}

}  // namespace detail

template <class F, class... Args>
void launch(dim3 grid, dim3 block, std::size_t shmem, cudaStream_t /*stream*/, F f, Args... args) {
  detail::ensure_init();
  const std::size_t nthr = (std::size_t)block.x * block.y * block.z;
  if (block.x == 0 || block.y == 0 || block.z == 0 || grid.x == 0 || grid.y == 0 || grid.z == 0 ||
      nthr > 1024 || block.x > 1024 || block.y > 1024 || block.z > 64 ||
      grid.x > 2147483647u || grid.y > 65535u || grid.z > 65535u) {
    detail::fail(cudaErrorInvalidConfiguration,
                 "kernel launch <<<(%u,%u,%u), (%u,%u,%u)>>> exceeds device limits",
                 grid.x, grid.y, grid.z, block.x, block.y, block.z);
    return;
  }
  if (shmem > 48 * 1024) {
    detail::fail(cudaErrorInvalidConfiguration,
                 "kernel launch requests %zu bytes of dynamic shared memory (limit 49152)", shmem);
    return;
  }
  detail::info("launch grid=(%u,%u,%u) block=(%u,%u,%u) shmem=%zu",
               grid.x, grid.y, grid.z, block.x, block.y, block.z, shmem);
  detail::run_grid(grid, block, shmem, [&] { f(args...); });
}

// The cumock compiler driver rewrites `k<<<g, b, sh, st>>>(args)` into
// `::cumock::make_launcher((g), (b), (sh), (st), <lambda calling k>)(args)`.
template <class F>
auto make_launcher(dim3 grid, dim3 block, std::size_t shmem, cudaStream_t stream, F f) {
  return [=](auto&&... args) {
    ::cumock::launch(grid, block, shmem, stream, f,
                     static_cast<decltype(args)&&>(args)...);
  };
}

}  // namespace cumock

inline void __syncthreads() {
  if (auto* s = ::cumock::detail::t_sync) s->sync();
}
inline int __syncthreads_count(int pred) {
  if (auto* s = ::cumock::detail::t_sync) return s->sync_agg(pred, true).count;
  return pred ? 1 : 0;
}
inline int __syncthreads_and(int pred) {
  if (auto* s = ::cumock::detail::t_sync) return s->sync_agg(pred, true).all_true;
  return pred ? 1 : 0;
}
inline int __syncthreads_or(int pred) {
  if (auto* s = ::cumock::detail::t_sync) return s->sync_agg(pred, true).any_true;
  return pred ? 1 : 0;
}
inline void __syncwarp(unsigned mask = 0xffffffffu) {
  if (auto* w = ::cumock::detail::t_warp) {
    std::uint64_t slots[32];
    unsigned deposited = 0;
    w->exchange(mask, ::cumock::detail::t_lane, 0, slots, &deposited);
  }
}
inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void __threadfence_block() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void __threadfence_system() { std::atomic_thread_fence(std::memory_order_seq_cst); }
[[noreturn]] inline void __trap() { std::abort(); }
