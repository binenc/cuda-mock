// cufft.h — cumock's native mock of the cuFFT API: 1D plans and C2C/R2C/C2R
// (single and double precision), batched. Column-agnostic (1D), forward = -1,
// inverse = +1, inverse UNNORMALIZED — matching cuFFT. Enough for CPU-side
// testing of FFT code paths. Enum values match the real library.
#pragma once

#include <map>

#include "cuda_runtime.h"
#include "cumock/fft_core.h"

typedef int cufftHandle;
typedef float cufftReal;
typedef double cufftDoubleReal;
typedef float2 cufftComplex;
typedef double2 cufftDoubleComplex;

typedef enum cufftResult_t {
  CUFFT_SUCCESS = 0,
  CUFFT_INVALID_PLAN = 1,
  CUFFT_ALLOC_FAILED = 2,
  CUFFT_INVALID_TYPE = 3,
  CUFFT_INVALID_VALUE = 4,
  CUFFT_INTERNAL_ERROR = 5,
  CUFFT_EXEC_FAILED = 6,
  CUFFT_SETUP_FAILED = 7,
  CUFFT_INVALID_SIZE = 8,
  CUFFT_NOT_SUPPORTED = 16,
} cufftResult;

typedef enum cufftType_t {
  CUFFT_R2C = 0x2a,
  CUFFT_C2R = 0x2c,
  CUFFT_C2C = 0x29,
  CUFFT_D2Z = 0x6a,
  CUFFT_Z2D = 0x6c,
  CUFFT_Z2Z = 0x69,
} cufftType;

#define CUFFT_FORWARD (-1)
#define CUFFT_INVERSE (1)

namespace cumock_fft_detail {
struct Plan {
  int nx, batch;
  cufftType type;
};
inline std::map<cufftHandle, Plan>& plans() {
  static std::map<cufftHandle, Plan> m;
  return m;
}
inline cufftHandle& next_handle() {
  static cufftHandle h = 1;
  return h;
}
}  // namespace cumock_fft_detail

inline cufftResult cufftPlan1d(cufftHandle* plan, int nx, cufftType type, int batch) {
  if (!plan || nx <= 0 || batch <= 0) return CUFFT_INVALID_VALUE;
  cufftHandle h = cumock_fft_detail::next_handle()++;
  cumock_fft_detail::plans()[h] = {nx, batch, type};
  *plan = h;
  return CUFFT_SUCCESS;
}
inline cufftResult cufftDestroy(cufftHandle plan) {
  cumock_fft_detail::plans().erase(plan);
  return CUFFT_SUCCESS;
}
inline cufftResult cufftSetStream(cufftHandle, cudaStream_t) { return CUFFT_SUCCESS; }

inline cufftResult cufftExecC2C(cufftHandle plan, cufftComplex* idata, cufftComplex* odata,
                                int direction) {
  auto it = cumock_fft_detail::plans().find(plan);
  if (it == cumock_fft_detail::plans().end()) return CUFFT_INVALID_PLAN;
  cumock_fft::exec_c2c_batched(reinterpret_cast<cumock_fft::Cplx<float>*>(odata),
                               reinterpret_cast<const cumock_fft::Cplx<float>*>(idata),
                               it->second.nx, it->second.batch, direction);
  return CUFFT_SUCCESS;
}
inline cufftResult cufftExecZ2Z(cufftHandle plan, cufftDoubleComplex* idata,
                                cufftDoubleComplex* odata, int direction) {
  auto it = cumock_fft_detail::plans().find(plan);
  if (it == cumock_fft_detail::plans().end()) return CUFFT_INVALID_PLAN;
  cumock_fft::exec_c2c_batched(reinterpret_cast<cumock_fft::Cplx<double>*>(odata),
                               reinterpret_cast<const cumock_fft::Cplx<double>*>(idata),
                               it->second.nx, it->second.batch, direction);
  return CUFFT_SUCCESS;
}
inline cufftResult cufftExecR2C(cufftHandle plan, cufftReal* idata, cufftComplex* odata) {
  auto it = cumock_fft_detail::plans().find(plan);
  if (it == cumock_fft_detail::plans().end()) return CUFFT_INVALID_PLAN;
  int n = it->second.nx;
  for (int b = 0; b < it->second.batch; b++)
    cumock_fft::exec_r2c(reinterpret_cast<cumock_fft::Cplx<float>*>(odata) + (size_t)b * (n / 2 + 1),
                         idata + (size_t)b * n, n);
  return CUFFT_SUCCESS;
}
inline cufftResult cufftExecC2R(cufftHandle plan, cufftComplex* idata, cufftReal* odata) {
  auto it = cumock_fft_detail::plans().find(plan);
  if (it == cumock_fft_detail::plans().end()) return CUFFT_INVALID_PLAN;
  int n = it->second.nx;
  for (int b = 0; b < it->second.batch; b++)
    cumock_fft::exec_c2r(odata + (size_t)b * n,
                         reinterpret_cast<const cumock_fft::Cplx<float>*>(idata) +
                             (size_t)b * (n / 2 + 1),
                         n);
  return CUFFT_SUCCESS;
}
