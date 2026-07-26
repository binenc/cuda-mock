// curand_kernel.h — cumock's device-side cuRAND API. A per-thread counter
// generator: curand_init(seed, subsequence, offset, &state) seeds it, curand()
// draws 32 bits and advances, curand_uniform/normal derive from that. Pure
// arithmetic (SplitMix64), so kernels using it run on the CPU interpreter too.
#pragma once

#include "cuda_runtime.h"
#include "cumock/rand_core.h"

struct curandStateXORWOW {
  unsigned long long seed;
  unsigned long long counter;
  float saved_normal;
  int has_saved;
};
typedef struct curandStateXORWOW curandStateXORWOW_t;
typedef struct curandStateXORWOW curandState;
typedef struct curandStateXORWOW curandState_t;

// Philox/MRG aliases map to the same portable state.
typedef struct curandStateXORWOW curandStatePhilox4_32_10_t;
typedef struct curandStateXORWOW curandStateMRG32k3a_t;

__device__ inline void curand_init(unsigned long long seed, unsigned long long subsequence,
                                   unsigned long long offset, curandStateXORWOW_t* state) {
  state->seed = seed ^ (subsequence * 0x9E3779B97F4A7C15ULL + 0xD1B54A32D192ED03ULL);
  state->counter = offset;
  state->saved_normal = 0.0f;
  state->has_saved = 0;
}

__device__ inline unsigned int curand(curandStateXORWOW_t* state) {
  return cumock_rand::bits32(state->seed, state->counter++);
}

__device__ inline float curand_uniform(curandStateXORWOW_t* state) {
  return ((float)curand(state) + 1.0f) * (1.0f / 4294967296.0f);
}

__device__ inline double curand_uniform_double(curandStateXORWOW_t* state) {
  unsigned long long hi = curand(state);
  unsigned long long lo = curand(state);
  unsigned long long v = ((hi << 21) ^ lo) & 0x1FFFFFFFFFFFFFULL;
  return ((double)v + 1.0) * (1.0 / 9007199254740992.0);
}

__device__ inline float curand_normal(curandStateXORWOW_t* state) {
  if (state->has_saved) {
    state->has_saved = 0;
    return state->saved_normal;
  }
  float u1 = curand_uniform(state);
  float u2 = curand_uniform(state);
  float r = sqrtf(-2.0f * logf(u1));
  float t = 6.28318530717958648f * u2;
  state->saved_normal = r * sinf(t);
  state->has_saved = 1;
  return r * cosf(t);
}

__device__ inline double curand_normal_double(curandStateXORWOW_t* state) {
  double u1 = curand_uniform_double(state);
  double u2 = curand_uniform_double(state);
  double r = sqrt(-2.0 * log(u1));
  return r * cos(6.283185307179586477 * u2);
}

__device__ inline float curand_log_normal(curandStateXORWOW_t* state, float mean, float stddev) {
  return expf(mean + stddev * curand_normal(state));
}
