// cumock/intrinsics.h — atomics, device math, bit intrinsics.
//
// Warp-level primitives (__shfl_*, __ballot_sync, ...) compile but abort at
// runtime with a clear message: cumock has no warp lockstep yet, and silently
// wrong results would be worse than a loud failure.
#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>

#include "errors.h"
#include "launch.h"

namespace cumock {
namespace detail {

template <size_t N> struct BitsOf;
template <> struct BitsOf<4> { using type = std::uint32_t; };
template <> struct BitsOf<8> { using type = std::uint64_t; };

template <class T, class Op>
inline T atomic_rmw_cas(T* addr, Op op) {
  using Bits = typename BitsOf<sizeof(T)>::type;
  Bits* ap = reinterpret_cast<Bits*>(addr);
  Bits oldb = __atomic_load_n(ap, __ATOMIC_RELAXED);
  while (true) {
    T oldv;
    std::memcpy(&oldv, &oldb, sizeof(T));
    T newv = op(oldv);
    Bits newb;
    std::memcpy(&newb, &newv, sizeof(T));
    if (__atomic_compare_exchange_n(ap, &oldb, newb, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED))
      return oldv;
  }
}

}  // namespace detail
}  // namespace cumock

// ---- atomics -------------------------------------------------------------

inline int atomicAdd(int* a, int v) { return __atomic_fetch_add(a, v, __ATOMIC_SEQ_CST); }
inline unsigned atomicAdd(unsigned* a, unsigned v) { return __atomic_fetch_add(a, v, __ATOMIC_SEQ_CST); }
inline unsigned long long atomicAdd(unsigned long long* a, unsigned long long v) {
  return __atomic_fetch_add(a, v, __ATOMIC_SEQ_CST);
}
inline float atomicAdd(float* a, float v) {
  return cumock::detail::atomic_rmw_cas(a, [v](float o) { return o + v; });
}
inline double atomicAdd(double* a, double v) {
  return cumock::detail::atomic_rmw_cas(a, [v](double o) { return o + v; });
}

inline int atomicSub(int* a, int v) { return __atomic_fetch_sub(a, v, __ATOMIC_SEQ_CST); }
inline unsigned atomicSub(unsigned* a, unsigned v) { return __atomic_fetch_sub(a, v, __ATOMIC_SEQ_CST); }

inline int atomicExch(int* a, int v) { return __atomic_exchange_n(a, v, __ATOMIC_SEQ_CST); }
inline unsigned atomicExch(unsigned* a, unsigned v) { return __atomic_exchange_n(a, v, __ATOMIC_SEQ_CST); }
inline unsigned long long atomicExch(unsigned long long* a, unsigned long long v) {
  return __atomic_exchange_n(a, v, __ATOMIC_SEQ_CST);
}
inline float atomicExch(float* a, float v) {
  return cumock::detail::atomic_rmw_cas(a, [v](float) { return v; });
}

#define CUMOCK_ATOMIC_MINMAX(T)                                              \
  inline T atomicMin(T* a, T v) {                                            \
    return cumock::detail::atomic_rmw_cas(a, [v](T o) { return v < o ? v : o; }); \
  }                                                                          \
  inline T atomicMax(T* a, T v) {                                            \
    return cumock::detail::atomic_rmw_cas(a, [v](T o) { return o < v ? v : o; }); \
  }
CUMOCK_ATOMIC_MINMAX(int)
CUMOCK_ATOMIC_MINMAX(unsigned)
CUMOCK_ATOMIC_MINMAX(long long)
CUMOCK_ATOMIC_MINMAX(unsigned long long)
#undef CUMOCK_ATOMIC_MINMAX

inline int atomicAnd(int* a, int v) { return __atomic_fetch_and(a, v, __ATOMIC_SEQ_CST); }
inline unsigned atomicAnd(unsigned* a, unsigned v) { return __atomic_fetch_and(a, v, __ATOMIC_SEQ_CST); }
inline int atomicOr(int* a, int v) { return __atomic_fetch_or(a, v, __ATOMIC_SEQ_CST); }
inline unsigned atomicOr(unsigned* a, unsigned v) { return __atomic_fetch_or(a, v, __ATOMIC_SEQ_CST); }
inline int atomicXor(int* a, int v) { return __atomic_fetch_xor(a, v, __ATOMIC_SEQ_CST); }
inline unsigned atomicXor(unsigned* a, unsigned v) { return __atomic_fetch_xor(a, v, __ATOMIC_SEQ_CST); }

#define CUMOCK_ATOMIC_CAS(T)                                                        \
  inline T atomicCAS(T* a, T expected, T desired) {                                 \
    T e = expected;                                                                 \
    __atomic_compare_exchange_n(a, &e, desired, false, __ATOMIC_SEQ_CST,            \
                                __ATOMIC_SEQ_CST);                                  \
    return e;                                                                       \
  }
CUMOCK_ATOMIC_CAS(int)
CUMOCK_ATOMIC_CAS(unsigned)
CUMOCK_ATOMIC_CAS(unsigned long long)
#undef CUMOCK_ATOMIC_CAS

// ---- math ------------------------------------------------------------------

inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline double rsqrt(double x) { return 1.0 / std::sqrt(x); }
inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float __log2f(float x) { return std::log2(x); }
inline float __log10f(float x) { return std::log10(x); }
inline float __sinf(float x) { return std::sin(x); }
inline float __cosf(float x) { return std::cos(x); }
inline float __tanf(float x) { return std::tan(x); }
inline float __powf(float x, float y) { return std::pow(x, y); }
inline float __fdividef(float x, float y) { return x / y; }
inline float __saturatef(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline double __fma_rn(double a, double b, double c) { return std::fma(a, b, c); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float x) { return std::sqrt(x); }
inline float __frsqrt_rn(float x) { return 1.0f / std::sqrt(x); }
inline void sincosf(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }
inline void sincos(double x, double* s, double* c) { *s = std::sin(x); *c = std::cos(x); }

inline int __float2int_rn(float x) { return (int)std::lrint(x); }
inline int __float2int_rz(float x) { return (int)x; }
inline unsigned __float2uint_rn(float x) { return (unsigned)std::lrint(x); }
inline float __int2float_rn(int x) { return (float)x; }
inline float __uint2float_rn(unsigned x) { return (float)x; }

inline int __float_as_int(float x) { int r; std::memcpy(&r, &x, 4); return r; }
inline unsigned __float_as_uint(float x) { unsigned r; std::memcpy(&r, &x, 4); return r; }
inline float __int_as_float(int x) { float r; std::memcpy(&r, &x, 4); return r; }
inline float __uint_as_float(unsigned x) { float r; std::memcpy(&r, &x, 4); return r; }
inline long long __double_as_longlong(double x) { long long r; std::memcpy(&r, &x, 8); return r; }
inline double __longlong_as_double(long long x) { double r; std::memcpy(&r, &x, 8); return r; }

// ---- bit intrinsics --------------------------------------------------------

inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
inline int __clz(int x) { return x == 0 ? 32 : __builtin_clz((unsigned)x); }
inline int __clzll(long long x) { return x == 0 ? 64 : __builtin_clzll((unsigned long long)x); }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline int __ffsll(long long x) { return __builtin_ffsll(x); }
inline unsigned __brev(unsigned x) {
#if defined(__clang__)
  return __builtin_bitreverse32(x);
#else
  x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
  x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
  x = ((x & 0x0F0F0F0Fu) << 4) | ((x >> 4) & 0x0F0F0F0Fu);
  return (x << 24) | ((x & 0xFF00u) << 8) | ((x >> 8) & 0xFF00u) | (x >> 24);
#endif
}
inline unsigned long long __brevll(unsigned long long x) {
#if defined(__clang__)
  return __builtin_bitreverse64(x);
#else
  return ((unsigned long long)__brev((unsigned)(x & 0xFFFFFFFFu)) << 32) |
         __brev((unsigned)(x >> 32));
#endif
}
inline int __mul24(int a, int b) { return a * b; }
inline unsigned __umul24(unsigned a, unsigned b) { return a * b; }
inline int __mulhi(int a, int b) { return (int)(((long long)a * (long long)b) >> 32); }
inline unsigned __umulhi(unsigned a, unsigned b) {
  return (unsigned)(((unsigned long long)a * (unsigned long long)b) >> 32);
}
inline long long __mul64hi(long long a, long long b) {
  return (long long)(((__int128)a * (__int128)b) >> 64);
}

template <class T>
T __ldg(const T* p) { return *p; }

inline long long clock64() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
inline void __nanosleep(unsigned ns) {
  std::this_thread::sleep_for(std::chrono::nanoseconds(ns));
}

// ---- warp primitives --------------------------------------------------------
//
// Real implementations: each op is a rendezvous among the live lanes named in
// the mask (see WarpTeam in launch.h). Values are exchanged through per-lane
// 64-bit slots, so any type up to 8 bytes shuffles correctly.

namespace cumock {
namespace detail {

template <class T>
inline std::uint64_t warp_bits(T v) {
  static_assert(sizeof(T) <= 8, "warp shuffles support types up to 8 bytes");
  std::uint64_t b = 0;
  std::memcpy(&b, &v, sizeof(T));
  return b;
}

template <class T>
inline T warp_unbits(std::uint64_t b) {
  T v;
  std::memcpy(&v, &b, sizeof(T));
  return v;
}

// Deposit `bits`, rendezvous on `mask`, and read lane `src` (own value when
// src is out of range or never deposited — CUDA leaves those undefined).
inline std::uint64_t warp_read(unsigned mask, std::uint64_t bits, int src) {
  WarpTeam* w = t_warp;
  if (!w) return bits;  // single-thread launch: every lane is its own warp
  std::uint64_t slots[32];
  unsigned deposited = 0;
  w->exchange(mask, t_lane, bits, slots, &deposited);
  if (src >= 0 && src < 32 && ((deposited >> src) & 1u)) return slots[src];
  return bits;
}

// Shared rendezvous for the vote intrinsics: which lanes deposited, and which
// of those had a true predicate.
inline void warp_vote(unsigned mask, int pred, unsigned* truth, unsigned* present) {
  WarpTeam* w = t_warp;
  if (!w) {
    *present = 1u;
    *truth = pred ? 1u : 0u;
    return;
  }
  std::uint64_t slots[32];
  unsigned deposited = 0;
  w->exchange(mask, t_lane, pred ? 1 : 0, slots, &deposited);
  unsigned t = 0;
  for (int lane = 0; lane < 32; ++lane)
    if (((deposited >> lane) & 1u) && slots[lane]) t |= 1u << lane;
  *present = deposited & mask;
  *truth = t & mask;
}

}  // namespace detail
}  // namespace cumock

template <class T>
T __shfl_sync(unsigned mask, T var, int srcLane, int width = warpSize) {
  int lane = (int)cumock::detail::t_lane;
  int seg = lane & ~(width - 1);
  int src = seg + (srcLane & (width - 1));
  return cumock::detail::warp_unbits<T>(
      cumock::detail::warp_read(mask, cumock::detail::warp_bits(var), src));
}

template <class T>
T __shfl_up_sync(unsigned mask, T var, unsigned delta, int width = warpSize) {
  int lane = (int)cumock::detail::t_lane;
  int seg = lane & ~(width - 1);
  int src = lane - (int)delta;
  if (src < seg) src = -1;
  return cumock::detail::warp_unbits<T>(
      cumock::detail::warp_read(mask, cumock::detail::warp_bits(var), src));
}

template <class T>
T __shfl_down_sync(unsigned mask, T var, unsigned delta, int width = warpSize) {
  int lane = (int)cumock::detail::t_lane;
  int seg = lane & ~(width - 1);
  int src = lane + (int)delta;
  if (src >= seg + width) src = -1;
  return cumock::detail::warp_unbits<T>(
      cumock::detail::warp_read(mask, cumock::detail::warp_bits(var), src));
}

template <class T>
T __shfl_xor_sync(unsigned mask, T var, int laneMask, int width = warpSize) {
  int lane = (int)cumock::detail::t_lane;
  int seg = lane & ~(width - 1);
  int src = lane ^ laneMask;
  if (src < seg || src >= seg + width) src = -1;
  return cumock::detail::warp_unbits<T>(
      cumock::detail::warp_read(mask, cumock::detail::warp_bits(var), src));
}

inline unsigned __ballot_sync(unsigned mask, int pred) {
  unsigned truth = 0, present = 0;
  cumock::detail::warp_vote(mask, pred, &truth, &present);
  return truth;
}

inline int __any_sync(unsigned mask, int pred) {
  unsigned truth = 0, present = 0;
  cumock::detail::warp_vote(mask, pred, &truth, &present);
  return truth != 0;
}

inline int __all_sync(unsigned mask, int pred) {
  unsigned truth = 0, present = 0;
  cumock::detail::warp_vote(mask, pred, &truth, &present);
  return present != 0 && truth == present;
}

inline unsigned __activemask() {
  if (auto* w = cumock::detail::t_warp) return w->active_mask();
  return 1u;
}
