// cumock/memory.h — device/host/managed memory backed by host RAM.
//
// Every allocation is tracked in a registry so cudaMemcpy can validate copy
// directions and bounds (things a real GPU can't always catch — treat it as a
// lightweight sanitizer). Device allocations count against the virtual VRAM
// budget so OOM code paths are testable via CUMOCK_MEM_LIMIT.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

#include "device.h"
#include "errors.h"

enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaMemcpyDefault = 4,
};

enum cudaMemoryType {
  cudaMemoryTypeUnregistered = 0,
  cudaMemoryTypeHost = 1,
  cudaMemoryTypeDevice = 2,
  cudaMemoryTypeManaged = 3,
};

struct cudaPointerAttributes {
  cudaMemoryType type;
  int device;
  void* devicePointer;
  void* hostPointer;
};

constexpr unsigned cudaHostAllocDefault = 0x0;
constexpr unsigned cudaHostAllocPortable = 0x1;
constexpr unsigned cudaHostAllocMapped = 0x2;
constexpr unsigned cudaHostAllocWriteCombined = 0x4;
constexpr unsigned cudaHostRegisterDefault = 0x0;
constexpr unsigned cudaMemAttachGlobal = 0x1;
constexpr unsigned cudaMemAttachHost = 0x2;

namespace cumock {
namespace detail {

enum class MemClass { Unknown, Device, PinnedHost, Managed };

struct AllocInfo {
  size_t size;
  MemClass cls;
  bool owned;
};

struct MemRegistry {
  std::mutex m;
  std::map<std::uintptr_t, AllocInfo> map;
  size_t device_used = 0;
};

inline MemRegistry& mem_registry() {
  static MemRegistry r;
  return r;
}

struct Located {
  bool found = false;
  std::uintptr_t base = 0;
  size_t offset = 0;
  AllocInfo info{0, MemClass::Unknown, false};
};

inline Located locate(const void* p) {
  Located loc;
  if (!p) return loc;
  auto& reg = mem_registry();
  std::lock_guard<std::mutex> lk(reg.m);
  std::uintptr_t up = (std::uintptr_t)p;
  auto it = reg.map.upper_bound(up);
  if (it == reg.map.begin()) return loc;
  --it;
  if (up >= it->first && up < it->first + it->second.size) {
    loc.found = true;
    loc.base = it->first;
    loc.offset = up - it->first;
    loc.info = it->second;
  }
  return loc;
}

inline const char* mem_class_name(MemClass c) {
  switch (c) {
    case MemClass::Device: return "device";
    case MemClass::PinnedHost: return "pinned host";
    case MemClass::Managed: return "managed";
    default: return "unregistered host";
  }
}

inline cudaError_t alloc_impl(void** out, size_t size, MemClass cls, const char* api) {
  ensure_init();
  if (!out) return fail(cudaErrorInvalidValue, "%s: null output pointer", api);
  auto& reg = mem_registry();
  if (cls == MemClass::Device || cls == MemClass::Managed) {
    std::lock_guard<std::mutex> lk(reg.m);
    if (reg.device_used + size > virtual_total())
      return fail(cudaErrorMemoryAllocation,
                  "%s(%zu bytes): virtual device out of memory (%zu of %zu bytes in use; "
                  "set CUMOCK_MEM_LIMIT to change)",
                  api, size, reg.device_used, virtual_total());
    reg.device_used += size;
  }
  void* p = nullptr;
  if (posix_memalign(&p, 256, size ? size : 1) != 0) {
    if (cls == MemClass::Device || cls == MemClass::Managed) {
      std::lock_guard<std::mutex> lk(reg.m);
      reg.device_used -= size;
    }
    return fail(cudaErrorMemoryAllocation, "%s(%zu bytes): host allocation failed", api, size);
  }
  {
    std::lock_guard<std::mutex> lk(reg.m);
    reg.map[(std::uintptr_t)p] = AllocInfo{size, cls, true};
  }
  info("%s -> %p (%zu bytes)", api, p, size);
  *out = p;
  return cudaSuccess;
}

inline cudaError_t free_impl(void* p, MemClass expected, const char* api) {
  if (!p) return cudaSuccess;
  auto& reg = mem_registry();
  std::lock_guard<std::mutex> lk(reg.m);
  auto it = reg.map.find((std::uintptr_t)p);
  if (it == reg.map.end())
    return fail(cudaErrorInvalidValue, "%s(%p): pointer was not allocated by the CUDA runtime", api, p);
  bool device_side = it->second.cls == MemClass::Device || it->second.cls == MemClass::Managed;
  bool expected_device = expected == MemClass::Device;
  if (device_side != expected_device)
    return fail(cudaErrorInvalidValue, "%s(%p): pointer is %s memory (use the matching free)",
                api, p, mem_class_name(it->second.cls));
  if (device_side) reg.device_used -= it->second.size;
  bool owned = it->second.owned;
  reg.map.erase(it);
  if (owned) std::free(p);
  info("%s(%p)", api, p);
  return cudaSuccess;
}

// Direction mismatches warn (real CUDA with unified addressing tolerates
// them); bounds overflows are hard errors and the copy is skipped.
inline cudaError_t validate_copy(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                                 const char* api) {
  if (count == 0) return cudaSuccess;
  if (!dst || !src) return fail(cudaErrorInvalidValue, "%s: null pointer", api);
  Located d = locate(dst), s = locate(src);
  if (d.found && d.offset + count > d.info.size)
    return fail(cudaErrorInvalidValue,
                "%s: write of %zu bytes overflows destination allocation %p (%zu bytes, offset %zu)",
                api, count, (void*)d.base, d.info.size, d.offset);
  if (s.found && s.offset + count > s.info.size)
    return fail(cudaErrorInvalidValue,
                "%s: read of %zu bytes overflows source allocation %p (%zu bytes, offset %zu)",
                api, count, (void*)s.base, s.info.size, s.offset);
  auto is_dev = [](const Located& l) {
    return l.found && (l.info.cls == MemClass::Device || l.info.cls == MemClass::Managed);
  };
  switch (kind) {
    case cudaMemcpyHostToDevice:
      if (is_dev(s)) warn("%s: kind is HostToDevice but source %p is %s memory", api, src, mem_class_name(s.info.cls));
      if (!is_dev(d)) warn("%s: kind is HostToDevice but destination %p is %s memory", api, dst, mem_class_name(d.info.cls));
      break;
    case cudaMemcpyDeviceToHost:
      if (!is_dev(s)) warn("%s: kind is DeviceToHost but source %p is %s memory", api, src, mem_class_name(s.info.cls));
      if (is_dev(d)) warn("%s: kind is DeviceToHost but destination %p is %s memory", api, dst, mem_class_name(d.info.cls));
      break;
    case cudaMemcpyDeviceToDevice:
      if (!is_dev(s) || !is_dev(d))
        warn("%s: kind is DeviceToDevice but operands are not both device memory", api);
      break;
    case cudaMemcpyHostToHost:
    case cudaMemcpyDefault:
      break;
    default:
      return fail(cudaErrorInvalidMemcpyDirection, "%s: invalid cudaMemcpyKind %d", api, (int)kind);
  }
  return cudaSuccess;
}

}  // namespace detail
}  // namespace cumock

inline cudaError_t cudaMalloc(void** devPtr, size_t size) {
  return cumock::detail::alloc_impl(devPtr, size, cumock::detail::MemClass::Device, "cudaMalloc");
}
template <class T>
cudaError_t cudaMalloc(T** devPtr, size_t size) {
  return cudaMalloc((void**)devPtr, size);
}

inline cudaError_t cudaMallocManaged(void** ptr, size_t size, unsigned = cudaMemAttachGlobal) {
  return cumock::detail::alloc_impl(ptr, size, cumock::detail::MemClass::Managed, "cudaMallocManaged");
}
template <class T>
cudaError_t cudaMallocManaged(T** ptr, size_t size, unsigned flags = cudaMemAttachGlobal) {
  return cudaMallocManaged((void**)ptr, size, flags);
}

inline cudaError_t cudaMallocHost(void** ptr, size_t size) {
  return cumock::detail::alloc_impl(ptr, size, cumock::detail::MemClass::PinnedHost, "cudaMallocHost");
}
template <class T>
cudaError_t cudaMallocHost(T** ptr, size_t size) {
  return cudaMallocHost((void**)ptr, size);
}

inline cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned = cudaHostAllocDefault) {
  return cumock::detail::alloc_impl(ptr, size, cumock::detail::MemClass::PinnedHost, "cudaHostAlloc");
}

inline cudaError_t cudaFree(void* p) {
  return cumock::detail::free_impl(p, cumock::detail::MemClass::Device, "cudaFree");
}

inline cudaError_t cudaFreeHost(void* p) {
  return cumock::detail::free_impl(p, cumock::detail::MemClass::PinnedHost, "cudaFreeHost");
}

inline cudaError_t cudaHostRegister(void* p, size_t size, unsigned = cudaHostRegisterDefault) {
  if (!p) return cumock::detail::fail(cudaErrorInvalidValue, "cudaHostRegister: null pointer");
  auto& reg = cumock::detail::mem_registry();
  std::lock_guard<std::mutex> lk(reg.m);
  reg.map[(std::uintptr_t)p] =
      cumock::detail::AllocInfo{size, cumock::detail::MemClass::PinnedHost, false};
  return cudaSuccess;
}

inline cudaError_t cudaHostUnregister(void* p) {
  auto& reg = cumock::detail::mem_registry();
  std::lock_guard<std::mutex> lk(reg.m);
  auto it = reg.map.find((std::uintptr_t)p);
  if (it == reg.map.end() || it->second.owned)
    return cumock::detail::fail(cudaErrorInvalidValue, "cudaHostUnregister(%p): not registered", p);
  reg.map.erase(it);
  return cudaSuccess;
}

inline cudaError_t cudaHostGetDevicePointer(void** dev, void* host, unsigned = 0) {
  if (!dev || !host) return cumock::detail::fail(cudaErrorInvalidValue, "cudaHostGetDevicePointer: null pointer");
  *dev = host;
  return cudaSuccess;
}

inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  cumock::detail::ensure_init();
  cudaError_t e = cumock::detail::validate_copy(dst, src, count, kind, "cudaMemcpy");
  if (e != cudaSuccess) return e;
  std::memmove(dst, src, count);
  cumock::detail::info("cudaMemcpy %p -> %p (%zu bytes, kind %d)", src, dst, count, (int)kind);
  return cudaSuccess;
}

inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                                   cudaStream_t = nullptr) {
  return cudaMemcpy(dst, src, count, kind);
}

inline cudaError_t cudaMemset(void* dst, int value, size_t count) {
  cumock::detail::ensure_init();
  if (count == 0) return cudaSuccess;
  if (!dst) return cumock::detail::fail(cudaErrorInvalidValue, "cudaMemset: null pointer");
  cumock::detail::Located d = cumock::detail::locate(dst);
  if (d.found && d.offset + count > d.info.size)
    return cumock::detail::fail(cudaErrorInvalidValue,
                                "cudaMemset: %zu bytes overflows allocation %p (%zu bytes)",
                                count, (void*)d.base, d.info.size);
  std::memset(dst, value, count);
  return cudaSuccess;
}

inline cudaError_t cudaMemsetAsync(void* dst, int value, size_t count, cudaStream_t = nullptr) {
  return cudaMemset(dst, value, count);
}

inline cudaError_t cudaMemGetInfo(size_t* free_mem, size_t* total_mem) {
  cumock::detail::ensure_init();
  if (!free_mem || !total_mem)
    return cumock::detail::fail(cudaErrorInvalidValue, "cudaMemGetInfo: null pointer");
  auto& reg = cumock::detail::mem_registry();
  std::lock_guard<std::mutex> lk(reg.m);
  *total_mem = cumock::detail::virtual_total();
  *free_mem = *total_mem - reg.device_used;
  return cudaSuccess;
}

inline cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attr, const void* p) {
  if (!attr) return cumock::detail::fail(cudaErrorInvalidValue, "cudaPointerGetAttributes: null pointer");
  cumock::detail::Located loc = cumock::detail::locate(p);
  attr->device = 0;
  attr->devicePointer = nullptr;
  attr->hostPointer = nullptr;
  switch (loc.found ? loc.info.cls : cumock::detail::MemClass::Unknown) {
    case cumock::detail::MemClass::Device:
      attr->type = cudaMemoryTypeDevice;
      attr->devicePointer = const_cast<void*>(p);
      break;
    case cumock::detail::MemClass::Managed:
      attr->type = cudaMemoryTypeManaged;
      attr->devicePointer = const_cast<void*>(p);
      attr->hostPointer = const_cast<void*>(p);
      break;
    case cumock::detail::MemClass::PinnedHost:
      attr->type = cudaMemoryTypeHost;
      attr->hostPointer = const_cast<void*>(p);
      break;
    default:
      attr->type = cudaMemoryTypeUnregistered;
      attr->hostPointer = const_cast<void*>(p);
      break;
  }
  return cudaSuccess;
}

// __constant__ / __device__ symbols are plain globals in cumock, so symbol
// copies are direct memcpys with bounds checking against sizeof(symbol).
template <class T>
cudaError_t cudaMemcpyToSymbol(T& symbol, const void* src, size_t count, size_t offset = 0,
                               cudaMemcpyKind = cudaMemcpyHostToDevice) {
  if (!src) return cumock::detail::fail(cudaErrorInvalidValue, "cudaMemcpyToSymbol: null source");
  if (offset + count > sizeof(T))
    return cumock::detail::fail(cudaErrorInvalidValue,
                                "cudaMemcpyToSymbol: %zu bytes at offset %zu overflows %zu-byte symbol",
                                count, offset, sizeof(T));
  std::memcpy((char*)&symbol + offset, src, count);
  return cudaSuccess;
}

template <class T>
cudaError_t cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t count, size_t offset = 0,
                                 cudaMemcpyKind = cudaMemcpyDeviceToHost) {
  if (!dst) return cumock::detail::fail(cudaErrorInvalidValue, "cudaMemcpyFromSymbol: null destination");
  if (offset + count > sizeof(T))
    return cumock::detail::fail(cudaErrorInvalidValue,
                                "cudaMemcpyFromSymbol: %zu bytes at offset %zu overflows %zu-byte symbol",
                                count, offset, sizeof(T));
  std::memcpy(dst, (const char*)&symbol + offset, count);
  return cudaSuccess;
}

template <class T>
cudaError_t cudaGetSymbolAddress(void** devPtr, const T& symbol) {
  if (!devPtr) return cumock::detail::fail(cudaErrorInvalidValue, "cudaGetSymbolAddress: null pointer");
  *devPtr = const_cast<void*>((const void*)&symbol);
  return cudaSuccess;
}

template <class T>
cudaError_t cudaGetSymbolSize(size_t* size, const T&) {
  if (!size) return cumock::detail::fail(cudaErrorInvalidValue, "cudaGetSymbolSize: null pointer");
  *size = sizeof(T);
  return cudaSuccess;
}

// ---- pitched 2D memory -------------------------------------------------------

inline cudaError_t cudaMallocPitch(void** devPtr, size_t* pitch, size_t width, size_t height) {
  if (!devPtr || !pitch)
    return cumock::detail::fail(cudaErrorInvalidValue, "cudaMallocPitch: null pointer");
  size_t p = (width + 255) & ~(size_t)255;
  if (p == 0) p = 256;
  cudaError_t e =
      cumock::detail::alloc_impl(devPtr, p * height, cumock::detail::MemClass::Device,
                                 "cudaMallocPitch");
  if (e == cudaSuccess) *pitch = p;
  return e;
}
template <class T>
cudaError_t cudaMallocPitch(T** devPtr, size_t* pitch, size_t width, size_t height) {
  return cudaMallocPitch((void**)devPtr, pitch, width, height);
}

inline cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                                size_t width, size_t height, cudaMemcpyKind /*kind*/) {
  cumock::detail::ensure_init();
  if (width == 0 || height == 0) return cudaSuccess;
  if (!dst || !src) return cumock::detail::fail(cudaErrorInvalidValue, "cudaMemcpy2D: null pointer");
  if (width > dpitch || width > spitch)
    return cumock::detail::fail(cudaErrorInvalidPitchValue,
                                "cudaMemcpy2D: width %zu exceeds pitch (dpitch %zu, spitch %zu)",
                                width, dpitch, spitch);
  size_t dext = dpitch * (height - 1) + width;
  size_t sext = spitch * (height - 1) + width;
  cumock::detail::Located d = cumock::detail::locate(dst);
  cumock::detail::Located s = cumock::detail::locate(src);
  if (d.found && d.offset + dext > d.info.size)
    return cumock::detail::fail(cudaErrorInvalidValue,
                                "cudaMemcpy2D: %zux%zu copy overflows destination allocation (%zu bytes)",
                                width, height, d.info.size);
  if (s.found && s.offset + sext > s.info.size)
    return cumock::detail::fail(cudaErrorInvalidValue,
                                "cudaMemcpy2D: %zux%zu copy overflows source allocation (%zu bytes)",
                                width, height, s.info.size);
  for (size_t row = 0; row < height; ++row)
    std::memmove((char*)dst + row * dpitch, (const char*)src + row * spitch, width);
  return cudaSuccess;
}

inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, cudaMemcpyKind kind,
                                     cudaStream_t = nullptr) {
  return cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}

inline cudaError_t cudaMemset2D(void* devPtr, size_t pitch, int value, size_t width,
                                size_t height) {
  cumock::detail::ensure_init();
  if (width == 0 || height == 0) return cudaSuccess;
  if (!devPtr) return cumock::detail::fail(cudaErrorInvalidValue, "cudaMemset2D: null pointer");
  if (width > pitch)
    return cumock::detail::fail(cudaErrorInvalidPitchValue,
                                "cudaMemset2D: width %zu exceeds pitch %zu", width, pitch);
  cumock::detail::Located d = cumock::detail::locate(devPtr);
  if (d.found && d.offset + pitch * (height - 1) + width > d.info.size)
    return cumock::detail::fail(cudaErrorInvalidValue,
                                "cudaMemset2D: %zux%zu overflows allocation (%zu bytes)", width,
                                height, d.info.size);
  for (size_t row = 0; row < height; ++row)
    std::memset((char*)devPtr + row * pitch, value, width);
  return cudaSuccess;
}

inline cudaError_t cudaMemset2DAsync(void* devPtr, size_t pitch, int value, size_t width,
                                     size_t height, cudaStream_t = nullptr) {
  return cudaMemset2D(devPtr, pitch, value, width, height);
}
