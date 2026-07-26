// curand_shim.cpp — mock libcurand.so.10 for the cuda-mock appliance.
//
// Compiled against NVIDIA's real curand.h, so prototypes/enums match the ABI.
// "Device" pointers are host pointers under the mock runtime, so generation
// runs directly on them via the shared rand_core. Deterministic, API-complete
// for the pseudo-random host generators; not bit-compatible with XORWOW.
//
// Build: g++ -shared -fPIC -O2 -std=c++17 -I/usr/local/cuda/include \
//        curand_shim.cpp -o libcurand.so.10 -Wl,-soname,libcurand.so.10

#include <curand.h>

#include <cstdio>
#include <cstring>
#include <mutex>

#include "rand_core.h"

struct curandGenerator_st {
  curandRngType_t type;
  unsigned long long seed;
  unsigned long long offset;
  cudaStream_t stream;
};

namespace {
void banner() {
  static std::once_flag once;
  std::call_once(once, [] {
    const char* q = getenv("CUMOCK_QUIET");
    if (q && *q && strcmp(q, "0") != 0) return;
    fprintf(stderr, "[cumock appliance] mock libcurand — RNG runs on the host CPU\n");
  });
}
}  // namespace

extern "C" {

curandStatus_t curandCreateGenerator(curandGenerator_t* gen, curandRngType_t type) {
  banner();
  if (!gen) return CURAND_STATUS_ALLOCATION_FAILED;
  *gen = new curandGenerator_st{type, 1234ULL, 0ULL, nullptr};
  return CURAND_STATUS_SUCCESS;
}
curandStatus_t curandCreateGeneratorHost(curandGenerator_t* gen, curandRngType_t type) {
  return curandCreateGenerator(gen, type);
}
curandStatus_t curandDestroyGenerator(curandGenerator_t gen) {
  delete gen;
  return CURAND_STATUS_SUCCESS;
}
curandStatus_t curandSetPseudoRandomGeneratorSeed(curandGenerator_t gen,
                                                  unsigned long long seed) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  gen->seed = seed;
  return CURAND_STATUS_SUCCESS;
}
curandStatus_t curandSetGeneratorOffset(curandGenerator_t gen, unsigned long long offset) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  gen->offset = offset;
  return CURAND_STATUS_SUCCESS;
}
curandStatus_t curandSetGeneratorOrdering(curandGenerator_t, curandOrdering_t) {
  return CURAND_STATUS_SUCCESS;
}
curandStatus_t curandSetStream(curandGenerator_t gen, cudaStream_t stream) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  gen->stream = stream;
  return CURAND_STATUS_SUCCESS;
}
curandStatus_t curandGetVersion(int* version) {
  if (!version) return CURAND_STATUS_OUT_OF_RANGE;
  *version = 12040;
  return CURAND_STATUS_SUCCESS;
}
curandStatus_t curandGenerate(curandGenerator_t gen, unsigned int* out, size_t n) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  cumock_rand::fill_bits(out, n, gen->seed, gen->offset);
  gen->offset += n;
  return CURAND_STATUS_SUCCESS;
}
curandStatus_t curandGenerateUniform(curandGenerator_t gen, float* out, size_t n) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  cumock_rand::fill_uniform(out, n, gen->seed, gen->offset);
  gen->offset += n;
  return CURAND_STATUS_SUCCESS;
}
curandStatus_t curandGenerateUniformDouble(curandGenerator_t gen, double* out, size_t n) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  cumock_rand::fill_uniform_double(out, n, gen->seed, gen->offset);
  gen->offset += n;
  return CURAND_STATUS_SUCCESS;
}
curandStatus_t curandGenerateNormal(curandGenerator_t gen, float* out, size_t n, float mean,
                                    float stddev) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  cumock_rand::fill_normal(out, n, gen->seed, gen->offset, mean, stddev);
  gen->offset += n;
  return CURAND_STATUS_SUCCESS;
}
curandStatus_t curandGenerateNormalDouble(curandGenerator_t gen, double* out, size_t n,
                                          double mean, double stddev) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  cumock_rand::fill_normal_double(out, n, gen->seed, gen->offset, mean, stddev);
  gen->offset += n;
  return CURAND_STATUS_SUCCESS;
}
curandStatus_t curandGenerateLogNormal(curandGenerator_t gen, float* out, size_t n, float mean,
                                       float stddev) {
  if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
  cumock_rand::fill_lognormal(out, n, gen->seed, gen->offset, mean, stddev);
  gen->offset += n;
  return CURAND_STATUS_SUCCESS;
}
}  // extern "C"
