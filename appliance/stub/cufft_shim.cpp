// cufft_shim.cpp — mock libcufft.so.11 for the cuda-mock appliance.
//
// Compiled against NVIDIA's real cufft.h, so prototypes/enums match the ABI.
// 1D C2C/Z2Z/R2C/C2R (batched) run on the host CPU via the shared fft_core.
// Forward = -1, inverse = +1, inverse unnormalized — matching cuFFT.
//
// Build: g++ -shared -fPIC -O2 -std=c++17 -I/usr/local/cuda/include \
//        cufft_shim.cpp -o libcufft.so.11 -Wl,-soname,libcufft.so.11

#include <cufft.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

#include "fft_core.h"

namespace {
struct Plan {
  int nx, batch;
  cufftType type;
};
std::mutex g_mtx;
std::map<cufftHandle, Plan>& plans() {
  static std::map<cufftHandle, Plan> m;
  return m;
}
cufftHandle new_handle() {
  static cufftHandle h = 1;
  return h++;
}
void banner() {
  static std::once_flag once;
  std::call_once(once, [] {
    const char* q = getenv("CUMOCK_QUIET");
    if (q && *q && strcmp(q, "0") != 0) return;
    fprintf(stderr, "[cumock appliance] mock libcufft — FFTs run on the host CPU\n");
  });
}
bool plan_info(cufftHandle p, Plan* out) {
  std::lock_guard<std::mutex> lk(g_mtx);
  auto it = plans().find(p);
  if (it == plans().end()) return false;
  *out = it->second;
  return true;
}
}  // namespace

extern "C" {

cufftResult cufftPlan1d(cufftHandle* plan, int nx, cufftType type, int batch) {
  banner();
  if (!plan || nx <= 0 || batch <= 0) return CUFFT_INVALID_VALUE;
  std::lock_guard<std::mutex> lk(g_mtx);
  cufftHandle h = new_handle();
  plans()[h] = {nx, batch, type};
  *plan = h;
  return CUFFT_SUCCESS;
}
cufftResult cufftPlanMany(cufftHandle* plan, int rank, int* n, int*, int, int, int*, int, int,
                          cufftType type, int batch) {
  if (rank != 1 || !n) return CUFFT_NOT_SUPPORTED;
  return cufftPlan1d(plan, n[0], type, batch);
}
cufftResult cufftDestroy(cufftHandle plan) {
  std::lock_guard<std::mutex> lk(g_mtx);
  plans().erase(plan);
  return CUFFT_SUCCESS;
}
cufftResult cufftSetStream(cufftHandle, cudaStream_t) { return CUFFT_SUCCESS; }
cufftResult cufftSetAutoAllocation(cufftHandle, int) { return CUFFT_SUCCESS; }
cufftResult cufftGetVersion(int* version) {
  if (version) *version = 11200;
  return CUFFT_SUCCESS;
}

cufftResult cufftExecC2C(cufftHandle plan, cufftComplex* idata, cufftComplex* odata,
                         int direction) {
  Plan p;
  if (!plan_info(plan, &p)) return CUFFT_INVALID_PLAN;
  cumock_fft::exec_c2c_batched(reinterpret_cast<cumock_fft::Cplx<float>*>(odata),
                               reinterpret_cast<const cumock_fft::Cplx<float>*>(idata), p.nx,
                               p.batch, direction);
  return CUFFT_SUCCESS;
}
cufftResult cufftExecZ2Z(cufftHandle plan, cufftDoubleComplex* idata, cufftDoubleComplex* odata,
                         int direction) {
  Plan p;
  if (!plan_info(plan, &p)) return CUFFT_INVALID_PLAN;
  cumock_fft::exec_c2c_batched(reinterpret_cast<cumock_fft::Cplx<double>*>(odata),
                               reinterpret_cast<const cumock_fft::Cplx<double>*>(idata), p.nx,
                               p.batch, direction);
  return CUFFT_SUCCESS;
}
cufftResult cufftExecR2C(cufftHandle plan, cufftReal* idata, cufftComplex* odata) {
  Plan p;
  if (!plan_info(plan, &p)) return CUFFT_INVALID_PLAN;
  for (int b = 0; b < p.batch; b++)
    cumock_fft::exec_r2c(
        reinterpret_cast<cumock_fft::Cplx<float>*>(odata) + (size_t)b * (p.nx / 2 + 1),
        idata + (size_t)b * p.nx, p.nx);
  return CUFFT_SUCCESS;
}
cufftResult cufftExecC2R(cufftHandle plan, cufftComplex* idata, cufftReal* odata) {
  Plan p;
  if (!plan_info(plan, &p)) return CUFFT_INVALID_PLAN;
  for (int b = 0; b < p.batch; b++)
    cumock_fft::exec_c2r(odata + (size_t)b * p.nx,
                         reinterpret_cast<const cumock_fft::Cplx<float>*>(idata) +
                             (size_t)b * (p.nx / 2 + 1),
                         p.nx);
  return CUFFT_SUCCESS;
}
}  // extern "C"
