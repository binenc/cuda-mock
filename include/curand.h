// curand.h — cumock's native mock of the cuRAND host generator API. Enough of
// the pseudo-random generator surface for CPU-side testing: create/seed/offset,
// uniform/normal/lognormal/raw generation in float, double, and 32-bit int.
// Deterministic (see cumock/rand_core.h). Enum values match the real library.
#pragma once

#include "cuda_runtime.h"
#include "cumock/rand_core.h"

typedef enum {
  CURAND_STATUS_SUCCESS = 0,
  CURAND_STATUS_VERSION_MISMATCH = 100,
  CURAND_STATUS_NOT_INITIALIZED = 101,
  CURAND_STATUS_ALLOCATION_FAILED = 102,
  CURAND_STATUS_TYPE_ERROR = 103,
  CURAND_STATUS_OUT_OF_RANGE = 104,
  CURAND_STATUS_LENGTH_NOT_MULTIPLE = 105,
  CURAND_STATUS_LAUNCH_FAILURE = 201,
  CURAND_STATUS_INTERNAL_ERROR = 999,
} curandStatus_t;

typedef enum {
  CURAND_RNG_TEST = 0,
  CURAND_RNG_PSEUDO_DEFAULT = 100,
  CURAND_RNG_PSEUDO_XORWOW = 101,
  CURAND_RNG_PSEUDO_MRG32K3A = 121,
  CURAND_RNG_PSEUDO_MTGP32 = 141,
  CURAND_RNG_PSEUDO_MT19937 = 142,
  CURAND_RNG_PSEUDO_PHILOX4_32_10 = 161,
  CURAND_RNG_QUASI_DEFAULT = 200,
  CURAND_RNG_QUASI_SOBOL32 = 201,
} curandRngType_t;

typedef enum { CURAND_ORDERING_PSEUDO_BEST = 100, CURAND_ORDERING_PSEUDO_DEFAULT = 101 } curandOrdering_t;

#define CURAND_VERSION 12040

struct curandGenerator_st {
  curandRngType_t type;
  unsigned long long seed;
  unsigned long long offset;
  cudaStream_t stream;
};
typedef struct curandGenerator_st* curandGenerator_t;

inline curandStatus_t curandCreateGenerator(curandGenerator_t* gen, curandRngType_t type) {
  if (!gen) return CURAND_STATUS_ALLOCATION_FAILED;
  *gen = new curandGenerator_st{type, 1234ULL, 0ULL, nullptr};
  return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandCreateGeneratorHost(curandGenerator_t* gen, curandRngType_t type) {
  return curandCreateGenerator(gen, type);
}
inline curandStatus_t curandDestroyGenerator(curandGenerator_t gen) {
  delete gen;
  return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandSetPseudoRandomGeneratorSeed(curandGenerator_t gen,
                                                         unsigned long long seed) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  gen->seed = seed;
  return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandSetGeneratorOffset(curandGenerator_t gen, unsigned long long offset) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  gen->offset = offset;
  return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandSetGeneratorOrdering(curandGenerator_t, curandOrdering_t) {
  return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandSetStream(curandGenerator_t gen, cudaStream_t stream) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  gen->stream = stream;
  return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandGetVersion(int* version) {
  if (!version) return CURAND_STATUS_OUT_OF_RANGE;
  *version = CURAND_VERSION;
  return CURAND_STATUS_SUCCESS;
}

inline curandStatus_t curandGenerate(curandGenerator_t gen, unsigned int* out, size_t n) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  cumock_rand::fill_bits(out, n, gen->seed, gen->offset);
  gen->offset += n;
  return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandGenerateUniform(curandGenerator_t gen, float* out, size_t n) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  cumock_rand::fill_uniform(out, n, gen->seed, gen->offset);
  gen->offset += n;
  return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandGenerateUniformDouble(curandGenerator_t gen, double* out, size_t n) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  cumock_rand::fill_uniform_double(out, n, gen->seed, gen->offset);
  gen->offset += n;
  return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandGenerateNormal(curandGenerator_t gen, float* out, size_t n,
                                           float mean, float stddev) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  cumock_rand::fill_normal(out, n, gen->seed, gen->offset, mean, stddev);
  gen->offset += n;
  return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandGenerateNormalDouble(curandGenerator_t gen, double* out, size_t n,
                                                 double mean, double stddev) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  cumock_rand::fill_normal_double(out, n, gen->seed, gen->offset, mean, stddev);
  gen->offset += n;
  return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandGenerateLogNormal(curandGenerator_t gen, float* out, size_t n,
                                              float mean, float stddev) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  cumock_rand::fill_lognormal(out, n, gen->seed, gen->offset, mean, stddev);
  gen->offset += n;
  return CURAND_STATUS_SUCCESS;
}
