// cumock/device.h — virtual GPU profiles and device-management API.
//
// Env vars:
//   CUMOCK_DEVICE=a100|a100-80|h100|rtx4090|rtx3090|v100|t4   pick the virtual GPU
//   CUMOCK_MEM_LIMIT=512M   override virtual VRAM size (for OOM testing)
//   CUMOCK_DEVICE_COUNT=N   report N (identical) virtual devices
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <strings.h>

#include "errors.h"
#include "types.h"

struct cudaUUID_t { char bytes[16]; };

struct cudaDeviceProp {
  char name[256];
  cudaUUID_t uuid;
  size_t totalGlobalMem;
  size_t sharedMemPerBlock;
  int regsPerBlock;
  int warpSize;
  size_t memPitch;
  int maxThreadsPerBlock;
  int maxThreadsDim[3];
  int maxGridSize[3];
  int clockRate;
  size_t totalConstMem;
  int major;
  int minor;
  size_t textureAlignment;
  int deviceOverlap;
  int multiProcessorCount;
  int kernelExecTimeoutEnabled;
  int integrated;
  int canMapHostMemory;
  int computeMode;
  int concurrentKernels;
  int ECCEnabled;
  int pciBusID;
  int pciDeviceID;
  int pciDomainID;
  int tccDriver;
  int asyncEngineCount;
  int unifiedAddressing;
  int memoryClockRate;
  int memoryBusWidth;
  int l2CacheSize;
  int maxThreadsPerMultiProcessor;
  int streamPrioritiesSupported;
  int globalL1CacheSupported;
  int localL1CacheSupported;
  size_t sharedMemPerMultiprocessor;
  int regsPerMultiprocessor;
  int managedMemory;
  int isMultiGpuBoard;
  int multiGpuBoardGroupID;
  int concurrentManagedAccess;
  int pageableMemoryAccess;
  size_t sharedMemPerBlockOptin;
  int cooperativeLaunch;
};

enum cudaComputeMode {
  cudaComputeModeDefault = 0,
  cudaComputeModeExclusive = 1,
  cudaComputeModeProhibited = 2,
  cudaComputeModeExclusiveProcess = 3,
};

// Values match the real cudaDeviceAttr enum.
enum cudaDeviceAttr {
  cudaDevAttrMaxThreadsPerBlock = 1,
  cudaDevAttrMaxBlockDimX = 2,
  cudaDevAttrMaxBlockDimY = 3,
  cudaDevAttrMaxBlockDimZ = 4,
  cudaDevAttrMaxGridDimX = 5,
  cudaDevAttrMaxGridDimY = 6,
  cudaDevAttrMaxGridDimZ = 7,
  cudaDevAttrMaxSharedMemoryPerBlock = 8,
  cudaDevAttrTotalConstantMemory = 9,
  cudaDevAttrWarpSize = 10,
  cudaDevAttrMaxRegistersPerBlock = 12,
  cudaDevAttrClockRate = 13,
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrIntegrated = 18,
  cudaDevAttrCanMapHostMemory = 19,
  cudaDevAttrComputeMode = 20,
  cudaDevAttrConcurrentKernels = 31,
  cudaDevAttrEccEnabled = 32,
  cudaDevAttrMemoryClockRate = 36,
  cudaDevAttrGlobalMemoryBusWidth = 37,
  cudaDevAttrL2CacheSize = 38,
  cudaDevAttrMaxThreadsPerMultiProcessor = 39,
  cudaDevAttrUnifiedAddressing = 41,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76,
  cudaDevAttrManagedMemory = 83,
};

namespace cumock {
namespace detail {

struct Profile {
  const char* key;
  const char* name;
  size_t mem_bytes;
  int sms;
  int major, minor;
  int clock_khz;
  int mem_clock_khz;
  int bus_bits;
  int l2_bytes;
  int threads_per_sm;
};

inline const Profile& profile() {
  static const Profile table[] = {
      // key       name                       VRAM                 SMs  cc     clk      memclk    bus   L2          thr/SM
      {"a100",    "NVIDIA A100-SXM4-40GB",    40ull << 30,         108, 8, 0, 1410000,  1215000,  5120, 40 << 20,   2048},
      {"a100-80", "NVIDIA A100-SXM4-80GB",    80ull << 30,         108, 8, 0, 1410000,  1593000,  5120, 40 << 20,   2048},
      {"h100",    "NVIDIA H100 80GB HBM3",    80ull << 30,         132, 9, 0, 1980000,  2619000,  5120, 50 << 20,   2048},
      {"rtx4090", "NVIDIA GeForce RTX 4090",  24ull << 30,         128, 8, 9, 2520000, 10501000,   384, 72 << 20,   1536},
      {"rtx3090", "NVIDIA GeForce RTX 3090",  24ull << 30,          82, 8, 6, 1695000,  9751000,   384,  6 << 20,   1536},
      {"v100",    "Tesla V100-SXM2-16GB",     16ull << 30,          80, 7, 0, 1530000,   877000,  4096,  6 << 20,   2048},
      {"t4",      "Tesla T4",                 16ull << 30,          40, 7, 5, 1590000,  5001000,   256,  4 << 20,   1024},
  };
  static const Profile* sel = [] {
    const char* env = std::getenv("CUMOCK_DEVICE");
    if (!env || !*env) return &table[0];
    for (const auto& p : table)
      if (::strcasecmp(env, p.key) == 0) return &p;
    warn("unknown CUMOCK_DEVICE '%s', using '%s'", env, table[0].key);
    return &table[0];
  }();
  return *sel;
}

inline size_t parse_size(const char* s, bool* ok) {
  char* end = nullptr;
  unsigned long long v = std::strtoull(s, &end, 10);
  if (end == s) { *ok = false; return 0; }
  unsigned long long mult = 1;
  if (*end == 'k' || *end == 'K') mult = 1ull << 10;
  else if (*end == 'm' || *end == 'M') mult = 1ull << 20;
  else if (*end == 'g' || *end == 'G') mult = 1ull << 30;
  *ok = true;
  return (size_t)(v * mult);
}

inline size_t virtual_total() {
  static size_t v = [] {
    if (const char* e = std::getenv("CUMOCK_MEM_LIMIT")) {
      bool ok = false;
      size_t n = parse_size(e, &ok);
      if (ok && n > 0) return n;
      warn("could not parse CUMOCK_MEM_LIMIT '%s'", e);
    }
    return profile().mem_bytes;
  }();
  return v;
}

inline int device_count() {
  static int c = [] {
    if (const char* e = std::getenv("CUMOCK_DEVICE_COUNT")) {
      int n = std::atoi(e);
      if (n >= 1 && n <= 16) return n;
      warn("ignoring CUMOCK_DEVICE_COUNT '%s' (want 1..16)", e);
    }
    return 1;
  }();
  return c;
}

inline int& current_device() {
  static int d = 0;
  return d;
}

inline unsigned hw_threads() {
  unsigned n = std::thread::hardware_concurrency();
  return n ? n : 4;
}

inline void ensure_init() {
  static std::once_flag once;
  std::call_once(once, [] {
    if (quiet()) return;
    const Profile& p = profile();
    std::fprintf(stderr,
                 "[cumock] mock CUDA runtime — device 0: %s (virtual, compute "
                 "%d.%d, %zu MB) — kernels execute on host CPU (%u threads)\n",
                 p.name, p.major, p.minor, virtual_total() >> 20, hw_threads());
  });
}

inline void fill_props(cudaDeviceProp* prop, const Profile& p) {
  std::memset(prop, 0, sizeof(*prop));
  std::snprintf(prop->name, sizeof(prop->name), "%s", p.name);
  prop->totalGlobalMem = virtual_total();
  prop->sharedMemPerBlock = 48 * 1024;
  prop->regsPerBlock = 65536;
  prop->warpSize = 32;
  prop->memPitch = 2147483647u;
  prop->maxThreadsPerBlock = 1024;
  prop->maxThreadsDim[0] = 1024;
  prop->maxThreadsDim[1] = 1024;
  prop->maxThreadsDim[2] = 64;
  prop->maxGridSize[0] = 2147483647;
  prop->maxGridSize[1] = 65535;
  prop->maxGridSize[2] = 65535;
  prop->clockRate = p.clock_khz;
  prop->totalConstMem = 65536;
  prop->major = p.major;
  prop->minor = p.minor;
  prop->textureAlignment = 512;
  prop->deviceOverlap = 1;
  prop->multiProcessorCount = p.sms;
  prop->canMapHostMemory = 1;
  prop->computeMode = cudaComputeModeDefault;
  prop->concurrentKernels = 1;
  prop->asyncEngineCount = 2;
  prop->unifiedAddressing = 1;
  prop->memoryClockRate = p.mem_clock_khz;
  prop->memoryBusWidth = p.bus_bits;
  prop->l2CacheSize = p.l2_bytes;
  prop->maxThreadsPerMultiProcessor = p.threads_per_sm;
  prop->streamPrioritiesSupported = 1;
  prop->globalL1CacheSupported = 1;
  prop->localL1CacheSupported = 1;
  prop->sharedMemPerMultiprocessor = 100 * 1024;
  prop->regsPerMultiprocessor = 65536;
  prop->managedMemory = 1;
  prop->concurrentManagedAccess = 1;
  prop->pageableMemoryAccess = 1;
  prop->sharedMemPerBlockOptin = 100 * 1024;
}

}  // namespace detail
}  // namespace cumock

inline cudaError_t cudaGetDeviceCount(int* count) {
  cumock::detail::ensure_init();
  if (!count) return cumock::detail::fail(cudaErrorInvalidValue, "cudaGetDeviceCount: null pointer");
  *count = cumock::detail::device_count();
  return cudaSuccess;
}

inline cudaError_t cudaGetDevice(int* device) {
  cumock::detail::ensure_init();
  if (!device) return cumock::detail::fail(cudaErrorInvalidValue, "cudaGetDevice: null pointer");
  *device = cumock::detail::current_device();
  return cudaSuccess;
}

inline cudaError_t cudaSetDevice(int device) {
  cumock::detail::ensure_init();
  if (device < 0 || device >= cumock::detail::device_count())
    return cumock::detail::fail(cudaErrorInvalidDevice, "cudaSetDevice(%d): device count is %d",
                                device, cumock::detail::device_count());
  cumock::detail::current_device() = device;
  return cudaSuccess;
}

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
  cumock::detail::ensure_init();
  if (!prop) return cumock::detail::fail(cudaErrorInvalidValue, "cudaGetDeviceProperties: null pointer");
  if (device < 0 || device >= cumock::detail::device_count())
    return cumock::detail::fail(cudaErrorInvalidDevice, "cudaGetDeviceProperties(%d)", device);
  cumock::detail::fill_props(prop, cumock::detail::profile());
  return cudaSuccess;
}

inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
  if (!value) return cumock::detail::fail(cudaErrorInvalidValue, "cudaDeviceGetAttribute: null pointer");
  if (device < 0 || device >= cumock::detail::device_count())
    return cumock::detail::fail(cudaErrorInvalidDevice, "cudaDeviceGetAttribute(%d)", device);
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, device);
  switch (attr) {
    case cudaDevAttrMaxThreadsPerBlock: *value = p.maxThreadsPerBlock; break;
    case cudaDevAttrMaxBlockDimX: *value = p.maxThreadsDim[0]; break;
    case cudaDevAttrMaxBlockDimY: *value = p.maxThreadsDim[1]; break;
    case cudaDevAttrMaxBlockDimZ: *value = p.maxThreadsDim[2]; break;
    case cudaDevAttrMaxGridDimX: *value = p.maxGridSize[0]; break;
    case cudaDevAttrMaxGridDimY: *value = p.maxGridSize[1]; break;
    case cudaDevAttrMaxGridDimZ: *value = p.maxGridSize[2]; break;
    case cudaDevAttrMaxSharedMemoryPerBlock: *value = (int)p.sharedMemPerBlock; break;
    case cudaDevAttrTotalConstantMemory: *value = (int)p.totalConstMem; break;
    case cudaDevAttrWarpSize: *value = p.warpSize; break;
    case cudaDevAttrMaxRegistersPerBlock: *value = p.regsPerBlock; break;
    case cudaDevAttrClockRate: *value = p.clockRate; break;
    case cudaDevAttrMultiProcessorCount: *value = p.multiProcessorCount; break;
    case cudaDevAttrIntegrated: *value = p.integrated; break;
    case cudaDevAttrCanMapHostMemory: *value = p.canMapHostMemory; break;
    case cudaDevAttrComputeMode: *value = p.computeMode; break;
    case cudaDevAttrConcurrentKernels: *value = p.concurrentKernels; break;
    case cudaDevAttrEccEnabled: *value = p.ECCEnabled; break;
    case cudaDevAttrMemoryClockRate: *value = p.memoryClockRate; break;
    case cudaDevAttrGlobalMemoryBusWidth: *value = p.memoryBusWidth; break;
    case cudaDevAttrL2CacheSize: *value = p.l2CacheSize; break;
    case cudaDevAttrMaxThreadsPerMultiProcessor: *value = p.maxThreadsPerMultiProcessor; break;
    case cudaDevAttrUnifiedAddressing: *value = p.unifiedAddressing; break;
    case cudaDevAttrComputeCapabilityMajor: *value = p.major; break;
    case cudaDevAttrComputeCapabilityMinor: *value = p.minor; break;
    case cudaDevAttrManagedMemory: *value = p.managedMemory; break;
    default:
      cumock::detail::warn("cudaDeviceGetAttribute: attribute %d not modeled, returning 0", (int)attr);
      *value = 0;
      break;
  }
  return cudaSuccess;
}

inline cudaError_t cudaChooseDevice(int* device, const cudaDeviceProp*) {
  if (!device) return cumock::detail::fail(cudaErrorInvalidValue, "cudaChooseDevice: null pointer");
  *device = 0;
  return cudaSuccess;
}

inline cudaError_t cudaDeviceSynchronize() {
  // Kernel launches are synchronous in cumock, so there is nothing to wait on.
  cumock::detail::ensure_init();
  return cudaSuccess;
}

inline cudaError_t cudaThreadSynchronize() { return cudaDeviceSynchronize(); }

inline cudaError_t cudaDeviceReset() {
  cumock::detail::t_last_error = cudaSuccess;
  return cudaSuccess;
}

inline cudaError_t cudaDriverGetVersion(int* v) {
  if (!v) return cumock::detail::fail(cudaErrorInvalidValue, "cudaDriverGetVersion: null pointer");
  *v = 12040;
  return cudaSuccess;
}

inline cudaError_t cudaRuntimeGetVersion(int* v) {
  if (!v) return cumock::detail::fail(cudaErrorInvalidValue, "cudaRuntimeGetVersion: null pointer");
  *v = 12040;
  return cudaSuccess;
}

enum cudaLimit {
  cudaLimitStackSize = 0,
  cudaLimitPrintfFifoSize = 1,
  cudaLimitMallocHeapSize = 2,
};

inline cudaError_t cudaDeviceSetLimit(cudaLimit, size_t) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetLimit(size_t* value, cudaLimit) {
  if (!value) return cumock::detail::fail(cudaErrorInvalidValue, "cudaDeviceGetLimit: null pointer");
  *value = 8 << 20;
  return cudaSuccess;
}

inline cudaError_t cudaSetDeviceFlags(unsigned) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceFlags(unsigned* flags) {
  if (!flags) return cumock::detail::fail(cudaErrorInvalidValue, "cudaGetDeviceFlags: null pointer");
  *flags = 0;
  return cudaSuccess;
}
