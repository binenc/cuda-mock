// cumock/streams_events.h — streams (synchronous) and events (wall-clock).
//
// All work in cumock executes synchronously on the calling thread, so streams
// are inert handles and events record steady_clock timestamps.
#pragma once

#include <chrono>

#include "errors.h"

struct CUstream_st {
  unsigned flags;
  int priority;
};
typedef CUstream_st* cudaStream_t;

constexpr unsigned cudaStreamDefault = 0x0;
constexpr unsigned cudaStreamNonBlocking = 0x1;
#define cudaStreamLegacy ((cudaStream_t)0x1)
#define cudaStreamPerThread ((cudaStream_t)0x2)

namespace cumock {
namespace detail {
inline bool builtin_stream(cudaStream_t s) {
  return s == nullptr || s == cudaStreamLegacy || s == cudaStreamPerThread;
}
}  // namespace detail
}  // namespace cumock

inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned flags) {
  if (!s) return cumock::detail::fail(cudaErrorInvalidValue, "cudaStreamCreateWithFlags: null pointer");
  *s = new CUstream_st{flags, 0};
  return cudaSuccess;
}

inline cudaError_t cudaStreamCreate(cudaStream_t* s) {
  return cudaStreamCreateWithFlags(s, cudaStreamDefault);
}

inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned flags, int priority) {
  cudaError_t e = cudaStreamCreateWithFlags(s, flags);
  if (e == cudaSuccess) (*s)->priority = priority;
  return e;
}

inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
  if (cumock::detail::builtin_stream(s))
    return cumock::detail::fail(cudaErrorInvalidResourceHandle, "cudaStreamDestroy: invalid stream");
  delete s;
  return cudaSuccess;
}

inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamQuery(cudaStream_t) { return cudaSuccess; }

inline cudaError_t cudaStreamGetFlags(cudaStream_t s, unsigned* flags) {
  if (!flags) return cumock::detail::fail(cudaErrorInvalidValue, "cudaStreamGetFlags: null pointer");
  *flags = cumock::detail::builtin_stream(s) ? 0u : s->flags;
  return cudaSuccess;
}

struct CUevent_st {
  std::chrono::steady_clock::time_point tp;
  bool recorded;
  unsigned flags;
};
typedef CUevent_st* cudaEvent_t;

constexpr unsigned cudaEventDefault = 0x0;
constexpr unsigned cudaEventBlockingSync = 0x1;
constexpr unsigned cudaEventDisableTiming = 0x2;
constexpr unsigned cudaEventInterprocess = 0x4;

inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned flags) {
  if (!ev) return cumock::detail::fail(cudaErrorInvalidValue, "cudaEventCreateWithFlags: null pointer");
  *ev = new CUevent_st{{}, false, flags};
  return cudaSuccess;
}

inline cudaError_t cudaEventCreate(cudaEvent_t* ev) {
  return cudaEventCreateWithFlags(ev, cudaEventDefault);
}

inline cudaError_t cudaEventRecord(cudaEvent_t ev, cudaStream_t = nullptr) {
  if (!ev) return cumock::detail::fail(cudaErrorInvalidResourceHandle, "cudaEventRecord: null event");
  ev->tp = std::chrono::steady_clock::now();
  ev->recorded = true;
  return cudaSuccess;
}

inline cudaError_t cudaEventSynchronize(cudaEvent_t ev) {
  if (!ev) return cumock::detail::fail(cudaErrorInvalidResourceHandle, "cudaEventSynchronize: null event");
  return cudaSuccess;
}

inline cudaError_t cudaEventQuery(cudaEvent_t ev) {
  if (!ev) return cumock::detail::fail(cudaErrorInvalidResourceHandle, "cudaEventQuery: null event");
  return cudaSuccess;
}

inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
  if (!ms || !start || !end || !start->recorded || !end->recorded)
    return cumock::detail::fail(cudaErrorInvalidResourceHandle,
                                "cudaEventElapsedTime: event not recorded");
  *ms = std::chrono::duration<float, std::milli>(end->tp - start->tp).count();
  return cudaSuccess;
}

inline cudaError_t cudaEventDestroy(cudaEvent_t ev) {
  if (!ev) return cumock::detail::fail(cudaErrorInvalidResourceHandle, "cudaEventDestroy: null event");
  delete ev;
  return cudaSuccess;
}

inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned = 0) {
  return cudaSuccess;
}
