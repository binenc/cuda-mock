// cumock/errors.h — cudaError_t, per-thread last-error, and diagnostics.
//
// Env vars:
//   CUMOCK_STRICT=1   any warning/error aborts the process (sanitizer mode)
//   CUMOCK_QUIET=1    suppress the banner and warning/error prints
//   CUMOCK_VERBOSE=1  log every allocation / copy / launch
#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

enum cudaError_t {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorMemoryAllocation = 2,
  cudaErrorInitializationError = 3,
  cudaErrorInvalidConfiguration = 9,
  cudaErrorInvalidPitchValue = 12,
  cudaErrorInvalidSymbol = 13,
  cudaErrorInvalidMemcpyDirection = 21,
  cudaErrorNoDevice = 100,
  cudaErrorInvalidDevice = 101,
  cudaErrorInvalidResourceHandle = 400,
  cudaErrorNotReady = 600,
  cudaErrorLaunchFailure = 719,
  cudaErrorNotSupported = 801,
  cudaErrorUnknown = 999,
};

namespace cumock {
namespace detail {

inline bool env_flag(const char* name) {
  const char* v = std::getenv(name);
  return v && *v && std::strcmp(v, "0") != 0;
}
inline bool strict() { static bool s = env_flag("CUMOCK_STRICT"); return s; }
inline bool quiet() { static bool s = env_flag("CUMOCK_QUIET"); return s; }
inline bool verbose() { static bool s = env_flag("CUMOCK_VERBOSE"); return s; }

inline thread_local cudaError_t t_last_error = cudaSuccess;

inline void vreport(const char* level, const char* fmt, std::va_list ap) {
  std::fprintf(stderr, "[cumock] %s: ", level);
  std::vfprintf(stderr, fmt, ap);
  std::fputc('\n', stderr);
}

inline cudaError_t fail(cudaError_t err, const char* fmt, ...) {
  if (!quiet() || strict()) {
    std::va_list ap;
    va_start(ap, fmt);
    vreport("error", fmt, ap);
    va_end(ap);
  }
  t_last_error = err;
  if (strict()) {
    std::fprintf(stderr, "[cumock] aborting (CUMOCK_STRICT=1)\n");
    std::abort();
  }
  return err;
}

inline void warn(const char* fmt, ...) {
  if (quiet() && !strict()) return;
  std::va_list ap;
  va_start(ap, fmt);
  vreport("warning", fmt, ap);
  va_end(ap);
  if (strict()) {
    std::fprintf(stderr, "[cumock] aborting (CUMOCK_STRICT=1)\n");
    std::abort();
  }
}

inline void info(const char* fmt, ...) {
  if (!verbose()) return;
  std::va_list ap;
  va_start(ap, fmt);
  vreport("info", fmt, ap);
  va_end(ap);
}

[[noreturn]] inline void unsupported(const char* what) {
  std::fprintf(stderr,
               "[cumock] fatal: %s is not supported by the cumock CPU runtime "
               "(warp-level emulation is on the roadmap). Guard it with #ifdef "
               "CUMOCK or restructure via shared memory.\n",
               what);
  std::abort();
}

}  // namespace detail
}  // namespace cumock

inline const char* cudaGetErrorName(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return "cudaSuccess";
    case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
    case cudaErrorInitializationError: return "cudaErrorInitializationError";
    case cudaErrorInvalidConfiguration: return "cudaErrorInvalidConfiguration";
    case cudaErrorInvalidPitchValue: return "cudaErrorInvalidPitchValue";
    case cudaErrorInvalidSymbol: return "cudaErrorInvalidSymbol";
    case cudaErrorInvalidMemcpyDirection: return "cudaErrorInvalidMemcpyDirection";
    case cudaErrorNoDevice: return "cudaErrorNoDevice";
    case cudaErrorInvalidDevice: return "cudaErrorInvalidDevice";
    case cudaErrorInvalidResourceHandle: return "cudaErrorInvalidResourceHandle";
    case cudaErrorNotReady: return "cudaErrorNotReady";
    case cudaErrorLaunchFailure: return "cudaErrorLaunchFailure";
    case cudaErrorNotSupported: return "cudaErrorNotSupported";
    default: return "cudaErrorUnknown";
  }
}

inline const char* cudaGetErrorString(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInitializationError: return "initialization error";
    case cudaErrorInvalidConfiguration: return "invalid configuration argument";
    case cudaErrorInvalidPitchValue: return "invalid pitch argument";
    case cudaErrorInvalidSymbol: return "invalid device symbol";
    case cudaErrorInvalidMemcpyDirection: return "invalid copy direction for memcpy";
    case cudaErrorNoDevice: return "no CUDA-capable device is detected";
    case cudaErrorInvalidDevice: return "invalid device ordinal";
    case cudaErrorInvalidResourceHandle: return "invalid resource handle";
    case cudaErrorNotReady: return "device not ready";
    case cudaErrorLaunchFailure: return "unspecified launch failure";
    case cudaErrorNotSupported: return "operation not supported";
    default: return "unknown error";
  }
}

inline cudaError_t cudaGetLastError() {
  cudaError_t e = cumock::detail::t_last_error;
  cumock::detail::t_last_error = cudaSuccess;
  return e;
}

inline cudaError_t cudaPeekAtLastError() { return cumock::detail::t_last_error; }
