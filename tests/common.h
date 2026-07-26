// Shared assertion helpers for cumock tests.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

#define CHECK_CUDA(call)                                                      \
  do {                                                                        \
    cudaError_t err__ = (call);                                               \
    if (err__ != cudaSuccess) {                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__,      \
                   #call, cudaGetErrorString(err__));                         \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

#define CHECK_NEAR(a, b, eps)                                                \
  do {                                                                       \
    double a__ = (a), b__ = (b);                                             \
    if (std::fabs(a__ - b__) > (eps)) {                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s=%g vs %s=%g\n", __FILE__,         \
                   __LINE__, #a, a__, #b, b__);                              \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)
