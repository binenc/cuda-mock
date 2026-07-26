// cumock/rand_core.h — the pseudo-random core shared by the native curand.h
// shim and the appliance's mock libcurand. A counter-based generator
// (SplitMix64-derived): element i of a stream is a pure function of
// (seed, offset+i), so host generation is deterministic and order-independent,
// and the device API can reproduce any element from its per-thread state.
//
// This is NOT bit-compatible with NVIDIA's XORWOW/Philox — it is a drop-in
// with the same API and good statistical quality, which is what CPU-side
// testing needs.
#pragma once

#include <cmath>
#include <cstdint>

// Callable from both host shims (plain g++) and device kernels (real nvcc):
// only __CUDACC__ has __host__/__device__ defined.
#if defined(__CUDACC__)
#define CUMOCK_RAND_HD __host__ __device__
#else
#define CUMOCK_RAND_HD
#endif

namespace cumock_rand {

CUMOCK_RAND_HD inline uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// 32-bit uniform bits for stream `seed`, index `idx`.
CUMOCK_RAND_HD inline uint32_t bits32(uint64_t seed, uint64_t idx) {
  return (uint32_t)(mix64(seed ^ (idx * 0xD1B54A32D192ED03ULL)) >> 32);
}

// Uniform float in (0, 1].
CUMOCK_RAND_HD inline float uniform(uint64_t seed, uint64_t idx) {
  return ((float)bits32(seed, idx) + 1.0f) * (1.0f / 4294967296.0f);
}

// Uniform double in (0, 1] (53-bit mantissa).
CUMOCK_RAND_HD inline double uniform_double(uint64_t seed, uint64_t idx) {
  uint64_t hi = bits32(seed, 2 * idx);
  uint64_t lo = bits32(seed, 2 * idx + 1);
  uint64_t v = ((hi << 21) ^ lo) & 0x1FFFFFFFFFFFFFULL;  // 53 bits
  return ((double)v + 1.0) * (1.0 / 9007199254740992.0);
}

// Standard-normal pair via Box-Muller from two uniforms.
inline void normal2(uint64_t seed, uint64_t idx, float* z0, float* z1) {
  float u1 = uniform(seed, 2 * idx);
  float u2 = uniform(seed, 2 * idx + 1);
  float r = std::sqrt(-2.0f * std::log(u1));
  float t = 6.28318530717958648f * u2;
  *z0 = r * std::cos(t);
  *z1 = r * std::sin(t);
}
inline void normal2_double(uint64_t seed, uint64_t idx, double* z0, double* z1) {
  double u1 = uniform_double(seed, 2 * idx);
  double u2 = uniform_double(seed, 2 * idx + 1);
  double r = std::sqrt(-2.0 * std::log(u1));
  double t = 6.283185307179586477 * u2;
  *z0 = r * std::cos(t);
  *z1 = r * std::sin(t);
}

// Host stream fills (used by both the native header and the appliance .so).
inline void fill_uniform(float* out, size_t n, uint64_t seed, uint64_t offset) {
  for (size_t i = 0; i < n; i++) out[i] = uniform(seed, offset + i);
}
inline void fill_uniform_double(double* out, size_t n, uint64_t seed, uint64_t offset) {
  for (size_t i = 0; i < n; i++) out[i] = uniform_double(seed, offset + i);
}
inline void fill_bits(unsigned* out, size_t n, uint64_t seed, uint64_t offset) {
  for (size_t i = 0; i < n; i++) out[i] = bits32(seed, offset + i);
}
inline void fill_normal(float* out, size_t n, uint64_t seed, uint64_t offset, float mean,
                        float stddev) {
  for (size_t i = 0; i < n; i += 2) {
    float z0, z1;
    normal2(seed, (offset + i) / 2, &z0, &z1);
    out[i] = mean + stddev * z0;
    if (i + 1 < n) out[i + 1] = mean + stddev * z1;
  }
}
inline void fill_normal_double(double* out, size_t n, uint64_t seed, uint64_t offset, double mean,
                               double stddev) {
  for (size_t i = 0; i < n; i += 2) {
    double z0, z1;
    normal2_double(seed, (offset + i) / 2, &z0, &z1);
    out[i] = mean + stddev * z0;
    if (i + 1 < n) out[i + 1] = mean + stddev * z1;
  }
}
inline void fill_lognormal(float* out, size_t n, uint64_t seed, uint64_t offset, float mean,
                           float stddev) {
  fill_normal(out, n, seed, offset, mean, stddev);
  for (size_t i = 0; i < n; i++) out[i] = std::exp(out[i]);
}

}  // namespace cumock_rand
