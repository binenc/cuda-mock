// driver_probe — talks to the stub libcuda.so.1 through the raw driver API,
// the way "is there a GPU?" probes do.
#include <cuda.h>

#include <cstdio>
#include <cstdlib>

#define CHECK_CU(call)                                                    \
  do {                                                                    \
    CUresult r__ = (call);                                                \
    if (r__ != CUDA_SUCCESS) {                                            \
      const char* s = "?";                                                \
      cuGetErrorName(r__, &s);                                            \
      fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #call, s); \
      exit(1);                                                            \
    }                                                                     \
  } while (0)

int main() {
  CHECK_CU(cuInit(0));

  int version = 0;
  CHECK_CU(cuDriverGetVersion(&version));

  int count = 0;
  CHECK_CU(cuDeviceGetCount(&count));
  if (count < 1) {
    fprintf(stderr, "FAIL: no devices\n");
    return 1;
  }

  CUdevice dev;
  CHECK_CU(cuDeviceGet(&dev, 0));
  char name[256] = {0};
  CHECK_CU(cuDeviceGetName(name, sizeof(name), dev));
  size_t mem = 0;
  CHECK_CU(cuDeviceTotalMem(&mem, dev));
  int major = 0, minor = 0;
  CHECK_CU(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
  CHECK_CU(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));

  CUcontext ctx;
  CHECK_CU(cuDevicePrimaryCtxRetain(&ctx, dev));
  CHECK_CU(cuCtxSetCurrent(ctx));

  CUdeviceptr dptr;
  CHECK_CU(cuMemAlloc(&dptr, 4096));
  int host[16] = {42};
  CHECK_CU(cuMemcpyHtoD(dptr, host, sizeof(host)));
  int back[16] = {0};
  CHECK_CU(cuMemcpyDtoH(back, dptr, sizeof(back)));
  if (back[0] != 42) {
    fprintf(stderr, "FAIL: driver memcpy roundtrip\n");
    return 1;
  }
  CHECK_CU(cuMemFree(dptr));

  // The raw driver-API workflow: load PTX text, get the kernel, launch it,
  // and verify the results — no runtime API involved.
  static const char* kPtx =
      ".version 8.4\n"
      ".target sm_52\n"
      ".address_size 64\n"
      ".visible .entry scale(\n"
      "    .param .u64 scale_param_0,\n"
      "    .param .u32 scale_param_1\n"
      ")\n"
      "{\n"
      "    .reg .pred %p<2>;\n"
      "    .reg .f32 %f<3>;\n"
      "    .reg .b32 %r<6>;\n"
      "    .reg .b64 %rd<4>;\n"
      "    ld.param.u64 %rd1, [scale_param_0];\n"
      "    ld.param.u32 %r1, [scale_param_1];\n"
      "    mov.u32 %r2, %ctaid.x;\n"
      "    mov.u32 %r3, %ntid.x;\n"
      "    mov.u32 %r4, %tid.x;\n"
      "    mad.lo.s32 %r5, %r2, %r3, %r4;\n"
      "    setp.ge.s32 %p1, %r5, %r1;\n"
      "    @%p1 bra $L_done;\n"
      "    cvta.to.global.u64 %rd2, %rd1;\n"
      "    mul.wide.s32 %rd3, %r5, 4;\n"
      "    add.s64 %rd2, %rd2, %rd3;\n"
      "    ld.global.f32 %f1, [%rd2];\n"
      "    fma.rn.f32 %f2, %f1, 0f40400000, 0f3F800000;\n"  // y = 3x + 1
      "    st.global.f32 [%rd2], %f2;\n"
      "$L_done:\n"
      "    ret;\n"
      "}\n";

  CUmodule mod;
  CHECK_CU(cuModuleLoadData(&mod, kPtx));
  CUfunction fn;
  CHECK_CU(cuModuleGetFunction(&fn, mod, "scale"));

  const int n = 1000;
  CUdeviceptr data;
  CHECK_CU(cuMemAlloc(&data, n * sizeof(float)));
  float hdata[n];
  for (int i = 0; i < n; i++) hdata[i] = (float)(i % 50);
  CHECK_CU(cuMemcpyHtoD(data, hdata, sizeof(hdata)));

  void* params[] = {&data, (void*)&n};
  CHECK_CU(cuLaunchKernel(fn, (n + 127) / 128, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr));

  CHECK_CU(cuMemcpyDtoH(hdata, data, sizeof(hdata)));
  for (int i = 0; i < n; i++) {
    float want = 3.0f * (float)(i % 50) + 1.0f;
    if (hdata[i] != want) {
      fprintf(stderr, "FAIL: driver-API kernel: data[%d]=%f want %f\n", i, hdata[i], want);
      return 1;
    }
  }
  printf("driver-API kernel launch verified: cuModuleLoadData + cuLaunchKernel executed\n");

  CHECK_CU(cuMemFree(data));
  CHECK_CU(cuModuleUnload(mod));
  CHECK_CU(cuDevicePrimaryCtxRelease(dev));

  printf("DRIVER:%s (compute %d.%d, %zu MB, driver %d)\n", name, major, minor, mem >> 20,
         version);
  printf("PASS\n");
  return 0;
}
