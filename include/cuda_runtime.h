// cuda_runtime.h — cumock: a mock CUDA runtime that compiles and executes
// CUDA C++ on the host CPU. No GPU, no nvcc, no Linux required.
//
// https://github.com/ (cuda-mock, phase 1: native runtime)
#pragma once

// Standard headers come first so the CUDA qualifier macros below never leak
// into system headers.
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#define CUMOCK 1
#define CUMOCK_VERSION 100  // 0.1.0

#ifndef __CUDACC__
#define __CUDACC__ 1
#endif
#define __CUDACC_VER_MAJOR__ 12
#define __CUDACC_VER_MINOR__ 4
#ifndef CUDART_VERSION
#define CUDART_VERSION 12040
#endif

// Function/variable qualifiers become no-ops on the CPU. __shared__ maps to
// `static`: correct per-block sharing because cumock runs blocks one at a
// time. (__restrict__ is a real clang keyword and needs no definition.)
#define __global__
#define __device__
#define __host__
#define __constant__
#define __managed__
#define __shared__ static
#define __forceinline__ inline
#define __noinline__
#define __launch_bounds__(...)
#define __grid_constant__

#include "cumock/types.h"
#include "cumock/errors.h"
#include "cumock/device.h"
#include "cumock/streams_events.h"
#include "cumock/memory.h"
#include "cumock/launch.h"
#include "cumock/intrinsics.h"

// Device-code min/max overloads (CUDA provides these unqualified).
inline int min(int a, int b) { return a < b ? a : b; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline unsigned min(int a, unsigned b) { return min((unsigned)a, b); }
inline unsigned min(unsigned a, int b) { return min(a, (unsigned)b); }
inline long min(long a, long b) { return a < b ? a : b; }
inline unsigned long min(unsigned long a, unsigned long b) { return a < b ? a : b; }
inline long long min(long long a, long long b) { return a < b ? a : b; }
inline unsigned long long min(unsigned long long a, unsigned long long b) { return a < b ? a : b; }
inline float min(float a, float b) { return a < b ? a : b; }
inline double min(double a, double b) { return a < b ? a : b; }
inline int max(int a, int b) { return a < b ? b : a; }
inline unsigned max(unsigned a, unsigned b) { return a < b ? b : a; }
inline unsigned max(int a, unsigned b) { return max((unsigned)a, b); }
inline unsigned max(unsigned a, int b) { return max(a, (unsigned)b); }
inline long max(long a, long b) { return a < b ? b : a; }
inline unsigned long max(unsigned long a, unsigned long b) { return a < b ? b : a; }
inline long long max(long long a, long long b) { return a < b ? b : a; }
inline unsigned long long max(unsigned long long a, unsigned long long b) { return a < b ? b : a; }
inline float max(float a, float b) { return a < b ? b : a; }
inline double max(double a, double b) { return a < b ? b : a; }

// ---- kernel attribute / occupancy shims ------------------------------------

struct cudaFuncAttributes {
  size_t sharedSizeBytes;
  size_t constSizeBytes;
  size_t localSizeBytes;
  int maxThreadsPerBlock;
  int numRegs;
  int ptxVersion;
  int binaryVersion;
  int cacheModeCA;
  int maxDynamicSharedSizeBytes;
  int preferredShmemCarveout;
};

enum cudaFuncCache {
  cudaFuncCachePreferNone = 0,
  cudaFuncCachePreferShared = 1,
  cudaFuncCachePreferL1 = 2,
  cudaFuncCachePreferEqual = 3,
};

enum cudaFuncAttribute {
  cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
  cudaFuncAttributePreferredSharedMemoryCarveout = 9,
};

template <class F>
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, F) {
  if (!attr) return cumock::detail::fail(cudaErrorInvalidValue, "cudaFuncGetAttributes: null pointer");
  std::memset(attr, 0, sizeof(*attr));
  attr->maxThreadsPerBlock = 1024;
  attr->numRegs = 32;
  attr->ptxVersion = 80;
  attr->binaryVersion = 80;
  attr->maxDynamicSharedSizeBytes = 48 * 1024;
  return cudaSuccess;
}

template <class F>
cudaError_t cudaFuncSetCacheConfig(F, cudaFuncCache) { return cudaSuccess; }
template <class F>
cudaError_t cudaFuncSetAttribute(F, cudaFuncAttribute, int) { return cudaSuccess; }
inline cudaError_t cudaDeviceSetCacheConfig(cudaFuncCache) { return cudaSuccess; }

template <class F>
cudaError_t cudaOccupancyMaxPotentialBlockSize(int* minGridSize, int* blockSize, F,
                                               size_t = 0, int blockSizeLimit = 0) {
  if (!minGridSize || !blockSize)
    return cumock::detail::fail(cudaErrorInvalidValue, "cudaOccupancyMaxPotentialBlockSize: null pointer");
  *blockSize = (blockSizeLimit > 0 && blockSizeLimit < 256) ? blockSizeLimit : 256;
  *minGridSize = cumock::detail::profile().sms;
  return cudaSuccess;
}

template <class F>
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, F, int, size_t = 0) {
  if (!numBlocks)
    return cumock::detail::fail(cudaErrorInvalidValue,
                                "cudaOccupancyMaxActiveBlocksPerMultiprocessor: null pointer");
  *numBlocks = 8;
  return cudaSuccess;
}
