// cuda_stub.cpp — a stub libcuda.so.1 (CUDA driver API) for the appliance.
//
// Compiled against NVIDIA's real <cuda.h>, so prototypes and enums match the
// driver ABI. Covers the surface used by "is there a GPU?" probes and simple
// driver-API programs: init, device enumeration/attributes, contexts, memory,
// modules (loaded, not executed), streams/events, and cuGetProcAddress.
//
// Known limit: cuGetExportTable (the undocumented internal interface used by
// the *statically linked* CUDA runtime) is answered with NOT_SUPPORTED. Use
// the appliance's nvcc wrapper (which links -cudart shared against the mock
// libcudart.so.12) for full runtime-API coverage.
//
// Build: g++ -shared -fPIC -O2 -std=c++17 -I/usr/local/cuda/include \
//        cuda_stub.cpp -o libcuda.so.1 -Wl,-soname,libcuda.so.1

#include <cuda.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <pthread.h>
#include <string>
#include <strings.h>
#include <unistd.h>
#include <vector>

#include "ptxrt.h"

struct CUctx_st { int dev; };
struct ModGlobal {
  std::string name;
  void* storage;
  size_t size;
};
struct CUmod_st {
  PtxModule* ptx = nullptr;
  std::vector<ModGlobal> globals;
  ~CUmod_st() {
    if (ptx) ptxrt_module_free(ptx);
    for (auto& g : globals) free(g.storage);
  }
};
struct CUfunc_st {
  CUmod_st* mod;
  std::string name;
};
// CUDA 12 "library" API handles (opaque in cuda.h): a library wraps a module,
// a kernel names a function within one.
struct CUlib_st {
  CUmod_st* mod;
};
struct CUkern_st {
  CUmod_st* mod;
  std::string name;
};
struct CUstream_st { unsigned flags; };
struct CUevent_st {
  std::chrono::steady_clock::time_point tp;
  bool recorded;
};

namespace {

bool env_flag(const char* name) {
  const char* v = getenv(name);
  return v && *v && strcmp(v, "0") != 0;
}
bool quiet() { static bool s = env_flag("CUMOCK_QUIET"); return s; }
bool verbose() { static bool s = env_flag("CUMOCK_VERBOSE"); return s; }
bool trace_export() { static bool s = getenv("CUMOCK_TRACE_EXPORT") != nullptr; return s; }
#define TR(...) do { if (trace_export()) { fprintf(stderr, "[cumock CALL] " __VA_ARGS__); fputc('\n', stderr); } } while (0)

struct Profile {
  const char* key;
  const char* name;
  size_t mem_bytes;
  int sms, major, minor, clock_khz, mem_clock_khz, bus_bits, l2_bytes, threads_per_sm;
};
const Profile& profile() {
  static const Profile table[] = {
      {"a100",    "NVIDIA A100-SXM4-40GB",   40ull << 30, 108, 8, 0, 1410000,  1215000, 5120, 40 << 20, 2048},
      {"a100-80", "NVIDIA A100-SXM4-80GB",   80ull << 30, 108, 8, 0, 1410000,  1593000, 5120, 40 << 20, 2048},
      {"h100",    "NVIDIA H100 80GB HBM3",   80ull << 30, 132, 9, 0, 1980000,  2619000, 5120, 50 << 20, 2048},
      {"rtx4090", "NVIDIA GeForce RTX 4090", 24ull << 30, 128, 8, 9, 2520000, 10501000,  384, 72 << 20, 1536},
      {"rtx3090", "NVIDIA GeForce RTX 3090", 24ull << 30,  82, 8, 6, 1695000,  9751000,  384,  6 << 20, 1536},
      {"v100",    "Tesla V100-SXM2-16GB",    16ull << 30,  80, 7, 0, 1530000,   877000, 4096,  6 << 20, 2048},
      {"t4",      "Tesla T4",                16ull << 30,  40, 7, 5, 1590000,  5001000,  256,  4 << 20, 1024},
  };
  static const Profile* sel = [] {
    const char* env = getenv("CUMOCK_DEVICE");
    if (!env || !*env) return &table[0];
    for (const auto& p : table)
      if (strcasecmp(env, p.key) == 0) return &p;
    return &table[0];
  }();
  return *sel;
}

size_t virtual_total() {
  static size_t v = [] {
    if (const char* e = getenv("CUMOCK_MEM_LIMIT")) {
      char* end = nullptr;
      unsigned long long n = strtoull(e, &end, 10);
      if (end != e) {
        if (*end == 'k' || *end == 'K') n <<= 10;
        else if (*end == 'm' || *end == 'M') n <<= 20;
        else if (*end == 'g' || *end == 'G') n <<= 30;
        if (n > 0) return (size_t)n;
      }
    }
    return profile().mem_bytes;
  }();
  return v;
}

int device_count() {
  static int c = [] {
    if (const char* e = getenv("CUMOCK_DEVICE_COUNT")) {
      int n = atoi(e);
      if (n >= 1 && n <= 16) return n;
    }
    return 1;
  }();
  return c;
}

std::atomic<bool> g_initialized{false};
thread_local CUcontext t_ctx = nullptr;

CUcontext primary_ctx() {
  static CUctx_st ctx{0};
  return &ctx;
}

struct MemRegistry {
  std::mutex m;
  std::map<CUdeviceptr, size_t> map;
  size_t used = 0;
};
MemRegistry& mem_registry() {
  static MemRegistry r;
  return r;
}

void banner() {
  static std::once_flag once;
  std::call_once(once, [] {
    if (quiet()) return;
    const Profile& p = profile();
    fprintf(stderr,
            "[cumock appliance] stub libcuda (driver API) — device 0: %s (virtual, compute "
            "%d.%d)\n",
            p.name, p.major, p.minor);
  });
}

#define REQUIRE_INIT()                                        \
  do {                                                        \
    if (!g_initialized.load()) return CUDA_ERROR_NOT_INITIALIZED; \
  } while (0)

void log_launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                unsigned bz, unsigned shmem) {
  const char* name = f ? f->name.c_str() : "<null function>";
  static std::once_flag once;
  std::call_once(once, [name] {
    if (!quiet())
      fprintf(stderr,
              "[cumock appliance] first cuLaunchKernel: %s (executed on host CPU via the PTX "
              "interpreter)\n",
              name);
  });
  if (verbose())
    fprintf(stderr, "[cumock appliance] cuLaunchKernel %s grid=(%u,%u,%u) block=(%u,%u,%u) shmem=%u\n",
            name, gx, gy, gz, bx, by, bz, shmem);
  if (const char* path = getenv("CUMOCK_LAUNCH_LOG")) {
    if (FILE* fp = fopen(path, "a")) {
      fprintf(fp, "launch %s grid=(%u,%u,%u) block=(%u,%u,%u) shmem=%u status=executed\n", name,
              gx, gy, gz, bx, by, bz, shmem);
      fclose(fp);
    }
  }
}

// Per-(context,key) local storage, backing the CONTEXT_LOCAL_STORAGE dark-API
// table that static cudart uses for per-context bookkeeping.
std::mutex g_cls_mtx;
std::map<std::pair<void*, void*>, void*>& cls_map() {
  static std::map<std::pair<void*, void*>, void*> m;
  return m;
}

}  // namespace

// ---- integrity_check hash (ZLUDA-ported, verified vs its test vectors) -------
namespace cumock_integrity {
static const unsigned char MIX[256] = {41,46,67,201,162,216,124,1,61,54,84,161,236,240,6,19,98,167,5,243,192,199,115,140,152,147,43,217,188,76,130,202,30,155,87,60,253,212,224,22,103,66,111,24,138,23,229,18,190,78,196,214,218,158,222,73,160,251,245,142,187,47,238,122,169,104,121,145,21,178,7,63,148,194,16,137,11,34,95,33,128,127,93,154,90,144,50,39,53,62,204,231,191,247,151,3,255,25,48,179,72,165,181,209,215,94,146,42,172,86,170,198,79,184,56,210,150,164,125,182,118,252,107,226,156,116,4,241,69,157,112,89,100,113,135,32,134,91,207,101,230,45,168,2,27,96,37,173,174,176,185,246,28,70,97,105,52,64,126,15,85,71,163,35,221,81,175,58,195,92,249,206,186,197,234,38,44,83,13,110,133,40,132,9,211,223,205,244,65,129,77,82,106,220,55,200,108,193,171,250,36,225,123,8,12,189,177,74,120,136,149,139,227,99,232,109,233,203,213,254,59,0,29,57,242,239,183,14,102,88,208,228,166,119,114,248,235,117,75,10,49,68,80,180,143,237,31,26,219,153,141,51,159,17,131,20};
inline void single_pass(unsigned char* a, unsigned char arg2) {
  unsigned char t1 = a[0x40];
  a[t1 + 0x10] = arg2;
  int t2 = t1;
  unsigned char t3 = (unsigned char)((t1 + 1) & 0xf);
  a[t1 + 0x20] = (unsigned char)(a[t2] ^ arg2);
  unsigned char t4 = MIX[(unsigned char)(arg2 ^ a[0x41])];
  unsigned char tt1 = a[t2 + 0x30];
  a[t2 + 0x30] = (unsigned char)(t4 ^ tt1);
  a[0x41] = (unsigned char)(t4 ^ tt1);
  a[0x40] = t3;
  if (t3 != 0) return;
  unsigned char temp1 = 0x29, temp5 = 0x0;
  for (;;) {
    temp1 = (unsigned char)(temp1 ^ a[0]);
    a[0] = temp1;
    unsigned char* temp6 = a + 1;
    for (;;) {
      unsigned char* temp7 = temp6 + 1;
      temp1 = (unsigned char)(*temp6 ^ MIX[temp1]);
      *temp6 = temp1;
      temp6 = temp7;
      if (temp7 == a + 0x30) break;
    }
    temp1 = (unsigned char)(temp1 + temp5);
    temp5 = (unsigned char)(temp5 + 1);
    if (temp5 == 0x12) break;
    temp1 = MIX[temp1];
  }
}
inline void hash_pass(unsigned char* acc, const void* m, size_t n, unsigned char x) {
  const unsigned char* p = (const unsigned char*)m;
  for (size_t i = 0; i < n; i++) single_pass(acc, (unsigned char)(p[i] ^ x));
}
inline void pass5_get(unsigned char* r, unsigned long long out[2]) {
  unsigned char temp = (unsigned char)(16 - r[64]);
  for (unsigned char i = 0; i < temp; i++) single_pass(r, temp);
  unsigned char* tp = r + 0x30;
  for (;;) { unsigned char t = *tp; tp++; single_pass(r, t); if (tp == r + 0x40) break; }
  memcpy(&out[0], r, 8); memcpy(&out[1], r + 8, 8);
}
struct Pass3Input {
  uint32_t driver_version, version, current_process, current_thread;
  const void *cudart_table, *integrity_check_table, *fn_address;
  uint64_t unix_seconds;
};
struct DeviceHashinfo { unsigned char guid[16]; int32_t pci_domain, pci_bus, pci_device; };
static_assert(sizeof(Pass3Input) == 48, "Pass3Input layout");
static_assert(sizeof(DeviceHashinfo) == 28, "DeviceHashinfo layout");
inline void compute(uint32_t version, uint64_t unix_seconds, int ndev,
                    const void* cudart_table, const void* integ_table, const void* fn_addr,
                    unsigned long long out[2]) {
  static const unsigned char pass1[16] = {0x14, 0x6A, 0xDD, 0xAE, 0x53, 0xA9, 0xA7, 0x52,
                                          0xAA, 0x08, 0x41, 0x36, 0x0B, 0xF5, 0x5A, 0x9F};
  unsigned char r[66] = {0};
  hash_pass(r, pass1, 16, 0x36);  // pass2
  Pass3Input in;
  in.driver_version = 12040;
  in.version = version;
  in.current_process = (uint32_t)getpid();
  in.current_thread = (uint32_t)(uintptr_t)pthread_self();
  in.cudart_table = cudart_table;
  in.integrity_check_table = integ_table;
  in.fn_address = fn_addr;
  in.unix_seconds = unix_seconds;
  hash_pass(r, &in, sizeof(in), 0);  // pass3
  for (int d = 0; d < ndev; d++) {   // pass4: our virtual device(s)
    DeviceHashinfo dh;
    memset(&dh, 0, sizeof(dh));
    dh.guid[15] = (unsigned char)d;  // matches cuDeviceGetUuid; PCI ids are 0
    hash_pass(r, &dh, sizeof(dh), 0);
  }
  unsigned long long pass5_1[2];
  pass5_get(r, pass5_1);             // pass5
  memset(r, 0, 16);
  memset(r + 48, 0, 66 - 48);        // zero_result
  hash_pass(r, pass1, 16, 0x5c);     // pass6
  hash_pass(r, pass5_1, 16, 0);      // pass7
  pass5_get(r, out);                 // final
}
}  // namespace cumock_integrity

extern "C" {

// ---- init / version --------------------------------------------------------

CUresult cuInit(unsigned int) {
  banner();
  g_initialized = true;
  return CUDA_SUCCESS;
}

CUresult cuDriverGetVersion(int* driverVersion) {
  TR("cuDriverGetVersion");
  if (!driverVersion) return CUDA_ERROR_INVALID_VALUE;
  *driverVersion = 12040;
  return CUDA_SUCCESS;
}

// ---- device ------------------------------------------------------------------

CUresult cuDeviceGetCount(int* count) {
  REQUIRE_INIT();
  if (!count) return CUDA_ERROR_INVALID_VALUE;
  *count = device_count();
  return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice* device, int ordinal) {
  REQUIRE_INIT();
  if (!device || ordinal < 0 || ordinal >= device_count()) return CUDA_ERROR_INVALID_DEVICE;
  *device = ordinal;
  return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char* name, int len, CUdevice dev) {
  REQUIRE_INIT();
  if (!name || len <= 0 || dev < 0 || dev >= device_count()) return CUDA_ERROR_INVALID_VALUE;
  snprintf(name, (size_t)len, "%s", profile().name);
  return CUDA_SUCCESS;
}

CUresult cuDeviceTotalMem(size_t* bytes, CUdevice dev) {
  REQUIRE_INIT();
  if (!bytes || dev < 0 || dev >= device_count()) return CUDA_ERROR_INVALID_VALUE;
  *bytes = virtual_total();
  return CUDA_SUCCESS;
}

CUresult cuDeviceComputeCapability(int* major, int* minor, CUdevice dev) {
  REQUIRE_INIT();
  if (!major || !minor || dev < 0 || dev >= device_count()) return CUDA_ERROR_INVALID_VALUE;
  *major = profile().major;
  *minor = profile().minor;
  return CUDA_SUCCESS;
}

CUresult cuDeviceGetUuid(CUuuid* uuid, CUdevice dev) {
  REQUIRE_INIT();
  if (!uuid || dev < 0 || dev >= device_count()) return CUDA_ERROR_INVALID_VALUE;
  memset(uuid->bytes, 0, sizeof(uuid->bytes));
  uuid->bytes[15] = (char)dev;
  return CUDA_SUCCESS;
}
#ifndef cuDeviceGetUuid
// Only if the header didn't already rename the base symbol to _v2.
CUresult cuDeviceGetUuid_v2(CUuuid* uuid, CUdevice dev) { return cuDeviceGetUuid(uuid, dev); }
#endif

CUresult cuDeviceGetAttribute(int* pi, CUdevice_attribute attrib, CUdevice dev) {
  REQUIRE_INIT();
  if (!pi || dev < 0 || dev >= device_count()) return CUDA_ERROR_INVALID_VALUE;
  const Profile& p = profile();
  switch ((int)attrib) {
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: *pi = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: *pi = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: *pi = 64; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: *pi = 2147483647; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: *pi = 65535; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: *pi = 65535; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: *pi = 48 * 1024; break;
    case CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_WARP_SIZE: *pi = 32; break;
    case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_CLOCK_RATE: *pi = p.clock_khz; break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *pi = p.sms; break;
    case CU_DEVICE_ATTRIBUTE_INTEGRATED: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_MODE: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_ECC_ENABLED: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: *pi = p.mem_clock_khz; break;
    case CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: *pi = p.bus_bits; break;
    case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: *pi = p.l2_bytes; break;
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: *pi = p.threads_per_sm; break;
    case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *pi = p.major; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *pi = p.minor; break;
    case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS: *pi = 1; break;
    default:
      if (verbose())
        fprintf(stderr, "[cumock appliance] cuDeviceGetAttribute: attribute %d not modeled\n",
                (int)attrib);
      *pi = 0;
      break;
  }
  return CUDA_SUCCESS;
}

// ---- contexts ------------------------------------------------------------------

CUresult cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice) {
  TR("cuDevicePrimaryCtxRetain");
  REQUIRE_INIT();
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  *pctx = primary_ctx();
  return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRelease(CUdevice) { return CUDA_SUCCESS; }
CUresult cuDevicePrimaryCtxGetState(CUdevice, unsigned int* flags, int* active) {
  REQUIRE_INIT();
  if (flags) *flags = 0;
  if (active) *active = 1;
  return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxSetFlags(CUdevice, unsigned int) { return CUDA_SUCCESS; }

CUresult cuCtxCreate(CUcontext* pctx, unsigned int, CUdevice dev) {
  REQUIRE_INIT();
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  *pctx = new CUctx_st{dev};
  t_ctx = *pctx;
  return CUDA_SUCCESS;
}
CUresult cuCtxDestroy(CUcontext ctx) {
  if (ctx && ctx != primary_ctx()) delete ctx;
  if (t_ctx == ctx) t_ctx = nullptr;
  return CUDA_SUCCESS;
}
CUresult cuCtxGetCurrent(CUcontext* pctx) {
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  *pctx = t_ctx;
  return CUDA_SUCCESS;
}
CUresult cuCtxSetCurrent(CUcontext ctx) {
  t_ctx = ctx;
  return CUDA_SUCCESS;
}
CUresult cuCtxPushCurrent(CUcontext ctx) { return cuCtxSetCurrent(ctx); }
CUresult cuCtxPopCurrent(CUcontext* pctx) {
  if (pctx) *pctx = t_ctx;
  t_ctx = nullptr;
  return CUDA_SUCCESS;
}
CUresult cuCtxGetDevice(CUdevice* device) {
  REQUIRE_INIT();
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  *device = t_ctx ? t_ctx->dev : 0;
  return CUDA_SUCCESS;
}
CUresult cuCtxSynchronize(void) { return CUDA_SUCCESS; }
CUresult cuCtxGetApiVersion(CUcontext, unsigned int* version) {
  if (version) *version = 12040;
  return CUDA_SUCCESS;
}
CUresult cuCtxGetStreamPriorityRange(int* least, int* greatest) {
  if (least) *least = 0;
  if (greatest) *greatest = 0;
  return CUDA_SUCCESS;
}

// ---- memory --------------------------------------------------------------------

CUresult cuMemGetInfo(size_t* free_mem, size_t* total) {
  REQUIRE_INIT();
  if (!free_mem || !total) return CUDA_ERROR_INVALID_VALUE;
  auto& reg = mem_registry();
  std::lock_guard<std::mutex> lk(reg.m);
  *total = virtual_total();
  *free_mem = *total - reg.used;
  return CUDA_SUCCESS;
}

CUresult cuMemAlloc(CUdeviceptr* dptr, size_t bytesize) {
  REQUIRE_INIT();
  if (!dptr) return CUDA_ERROR_INVALID_VALUE;
  auto& reg = mem_registry();
  {
    std::lock_guard<std::mutex> lk(reg.m);
    if (reg.used + bytesize > virtual_total()) return CUDA_ERROR_OUT_OF_MEMORY;
    reg.used += bytesize;
  }
  void* p = nullptr;
  if (posix_memalign(&p, 256, bytesize ? bytesize : 1) != 0) {
    std::lock_guard<std::mutex> lk(reg.m);
    reg.used -= bytesize;
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  std::lock_guard<std::mutex> lk(reg.m);
  reg.map[(CUdeviceptr)(uintptr_t)p] = bytesize;
  *dptr = (CUdeviceptr)(uintptr_t)p;
  return CUDA_SUCCESS;
}

CUresult cuMemFree(CUdeviceptr dptr) {
  if (!dptr) return CUDA_SUCCESS;
  auto& reg = mem_registry();
  std::lock_guard<std::mutex> lk(reg.m);
  auto it = reg.map.find(dptr);
  if (it == reg.map.end()) return CUDA_ERROR_INVALID_VALUE;
  reg.used -= it->second;
  free((void*)(uintptr_t)dptr);
  reg.map.erase(it);
  return CUDA_SUCCESS;
}

CUresult cuMemAllocHost(void** pp, size_t bytesize) {
  REQUIRE_INIT();
  if (!pp) return CUDA_ERROR_INVALID_VALUE;
  *pp = malloc(bytesize ? bytesize : 1);
  return *pp ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}
CUresult cuMemFreeHost(void* p) {
  free(p);
  return CUDA_SUCCESS;
}
CUresult cuMemHostAlloc(void** pp, size_t bytesize, unsigned int) {
  return cuMemAllocHost(pp, bytesize);
}
CUresult cuMemAllocManaged(CUdeviceptr* dptr, size_t bytesize, unsigned int) {
  return cuMemAlloc(dptr, bytesize);
}

CUresult cuMemcpyHtoD(CUdeviceptr dst, const void* src, size_t n) {
  REQUIRE_INIT();
  if (!dst || !src) return CUDA_ERROR_INVALID_VALUE;
  memcpy((void*)(uintptr_t)dst, src, n);
  return CUDA_SUCCESS;
}
CUresult cuMemcpyDtoH(void* dst, CUdeviceptr src, size_t n) {
  REQUIRE_INIT();
  if (!dst || !src) return CUDA_ERROR_INVALID_VALUE;
  memcpy(dst, (const void*)(uintptr_t)src, n);
  return CUDA_SUCCESS;
}
CUresult cuMemcpyDtoD(CUdeviceptr dst, CUdeviceptr src, size_t n) {
  REQUIRE_INIT();
  if (!dst || !src) return CUDA_ERROR_INVALID_VALUE;
  memmove((void*)(uintptr_t)dst, (const void*)(uintptr_t)src, n);
  return CUDA_SUCCESS;
}
CUresult cuMemcpyHtoDAsync(CUdeviceptr dst, const void* src, size_t n, CUstream) {
  return cuMemcpyHtoD(dst, src, n);
}
CUresult cuMemcpyDtoHAsync(void* dst, CUdeviceptr src, size_t n, CUstream) {
  return cuMemcpyDtoH(dst, src, n);
}
CUresult cuMemsetD8(CUdeviceptr dst, unsigned char uc, size_t n) {
  REQUIRE_INIT();
  if (!dst) return CUDA_ERROR_INVALID_VALUE;
  memset((void*)(uintptr_t)dst, uc, n);
  return CUDA_SUCCESS;
}
CUresult cuMemsetD32(CUdeviceptr dst, unsigned int ui, size_t n) {
  REQUIRE_INIT();
  if (!dst) return CUDA_ERROR_INVALID_VALUE;
  unsigned int* p = (unsigned int*)(uintptr_t)dst;
  for (size_t i = 0; i < n; i++) p[i] = ui;
  return CUDA_SUCCESS;
}

// ---- modules / kernels -----------------------------------------------------------

// Loads PTX text or a fatbinary into the interpreter and allocates host
// storage for module-scope variables (visible via cuModuleGetGlobal and passed
// to launches as the symbol table).
static CUresult module_from_image(CUmodule* module, const void* image) {
  if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
  char errbuf[512] = {0};
  PtxModule* ptx = nullptr;
  unsigned magic = 0;
  memcpy(&magic, image, 4);
  if (magic == 0xBA55ED50u || magic == 0x466243B1u) {
    ptx = ptxrt_module_from_fatbin(image, errbuf, sizeof(errbuf));
  } else {
    ptx = ptxrt_module_from_ptx((const char*)image, errbuf, sizeof(errbuf));
  }
  if (!ptx) {
    fprintf(stderr, "[cumock appliance] cuModuleLoadData: %s\n", errbuf);
    return CUDA_ERROR_INVALID_IMAGE;
  }
  CUmod_st* m = new CUmod_st;
  m->ptx = ptx;
  size_t nglobals = ptxrt_module_num_globals(ptx);
  for (size_t i = 0; i < nglobals; i++) {
    const char* gname = nullptr;
    unsigned long long gsize = 0;
    if (ptxrt_module_global(ptx, i, &gname, &gsize) == 0 && gname && gsize > 0) {
      m->globals.push_back(ModGlobal{gname, calloc(1, gsize), (size_t)gsize});
    }
  }
  *module = m;
  return CUDA_SUCCESS;
}

CUresult cuModuleLoad(CUmodule* module, const char* fname) {
  REQUIRE_INIT();
  if (!module || !fname) return CUDA_ERROR_INVALID_VALUE;
  FILE* f = fopen(fname, "rb");
  if (!f) return CUDA_ERROR_FILE_NOT_FOUND;
  std::string data;
  char buf[4096];
  size_t got;
  while ((got = fread(buf, 1, sizeof(buf), f)) > 0) data.append(buf, got);
  fclose(f);
  data.push_back('\0');
  return module_from_image(module, data.data());
}
CUresult cuModuleLoadData(CUmodule* module, const void* image) {
  TR("cuModuleLoadData");
  REQUIRE_INIT();
  return module_from_image(module, image);
}
CUresult cuModuleLoadDataEx(CUmodule* module, const void* image, unsigned int, CUjit_option*,
                            void**) {
  REQUIRE_INIT();
  return module_from_image(module, image);
}
CUresult cuModuleLoadFatBinary(CUmodule* module, const void* fatCubin) {
  TR("cuModuleLoadFatBinary");
  REQUIRE_INIT();
  return module_from_image(module, fatCubin);
}
CUresult cuModuleUnload(CUmodule hmod) {
  delete hmod;
  return CUDA_SUCCESS;
}
CUresult cuModuleGetFunction(CUfunction* hfunc, CUmodule hmod, const char* name) {
  TR("cuModuleGetFunction name=%s", name?name:"?");
  REQUIRE_INIT();
  if (!hfunc || !name || !hmod) return CUDA_ERROR_INVALID_VALUE;
  *hfunc = new CUfunc_st{hmod, name};
  return CUDA_SUCCESS;
}
CUresult cuModuleGetGlobal(CUdeviceptr* dptr, size_t* bytes, CUmodule hmod, const char* name) {
  REQUIRE_INIT();
  if (!hmod || !name) return CUDA_ERROR_INVALID_VALUE;
  for (auto& g : hmod->globals) {
    if (g.name == name) {
      if (dptr) *dptr = (CUdeviceptr)(uintptr_t)g.storage;
      if (bytes) *bytes = g.size;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_NOT_FOUND;
}

CUresult cuFuncGetAttribute(int* pi, CUfunction_attribute attrib, CUfunction) {
  if (!pi) return CUDA_ERROR_INVALID_VALUE;
  switch ((int)attrib) {
    case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = 1024; break;
    case CU_FUNC_ATTRIBUTE_NUM_REGS: *pi = 32; break;
    case CU_FUNC_ATTRIBUTE_PTX_VERSION: *pi = 80; break;
    case CU_FUNC_ATTRIBUTE_BINARY_VERSION: *pi = 80; break;
    case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: *pi = 48 * 1024; break;
    default: *pi = 0; break;
  }
  return CUDA_SUCCESS;
}
CUresult cuFuncSetAttribute(CUfunction, CUfunction_attribute, int) { return CUDA_SUCCESS; }
CUresult cuFuncSetCacheConfig(CUfunction, CUfunc_cache) { return CUDA_SUCCESS; }

CUresult cuLaunchKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
                        unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
                        unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream,
                        void** kernelParams, void**) {
  TR("cuLaunchKernel f=%p", (void*)f);
  REQUIRE_INIT();
  size_t nthr = (size_t)blockDimX * blockDimY * blockDimZ;
  if (nthr == 0 || nthr > 1024) return CUDA_ERROR_INVALID_VALUE;
  if (!f || !f->mod || !f->mod->ptx) return CUDA_ERROR_INVALID_HANDLE;

  std::vector<const char*> sym_names;
  std::vector<unsigned long long> sym_addrs;
  for (auto& g : f->mod->globals) {
    sym_names.push_back(g.name.c_str());
    sym_addrs.push_back((unsigned long long)(uintptr_t)g.storage);
  }
  char errbuf[512] = {0};
  int rc = ptxrt_launch(f->mod->ptx, f->name.c_str(), gridDimX, gridDimY, gridDimZ, blockDimX,
                        blockDimY, blockDimZ, sharedMemBytes,
                        (const void* const*)kernelParams, sym_names.data(), sym_addrs.data(),
                        sym_names.size(), errbuf, sizeof(errbuf));
  log_launch(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes);
  if (rc != 0) {
    fprintf(stderr, "[cumock appliance] cuLaunchKernel('%s') failed: %s\n", f->name.c_str(),
            errbuf);
    return CUDA_ERROR_LAUNCH_FAILED;
  }
  return CUDA_SUCCESS;
}

CUresult cuLaunchKernelEx(const CUlaunchConfig* cfg, CUfunction f, void** kernelParams,
                          void** extra) {
  TR("cuLaunchKernelEx");
  if (!cfg || !f) return CUDA_ERROR_INVALID_VALUE;
  return cuLaunchKernel(f, cfg->gridDimX, cfg->gridDimY, cfg->gridDimZ, cfg->blockDimX,
                        cfg->blockDimY, cfg->blockDimZ, cfg->sharedMemBytes, cfg->hStream,
                        kernelParams, extra);
}

// ---- CUDA 12 library API (cudart's primary lazy-load/launch path) -----------------

CUresult cuModuleGetLoadingMode(CUmoduleLoadingMode* mode) {
  if (!mode) return CUDA_ERROR_INVALID_VALUE;
  *mode = CU_MODULE_EAGER_LOADING;
  return CUDA_SUCCESS;
}

CUresult cuLibraryLoadData(CUlibrary* library, const void* code, CUjit_option*, void**,
                           unsigned int, CUlibraryOption*, void**, unsigned int) {
  TR("cuLibraryLoadData");
  REQUIRE_INIT();
  if (!library || !code) return CUDA_ERROR_INVALID_VALUE;
  CUmodule mod = nullptr;
  CUresult r = module_from_image(&mod, code);
  if (r != CUDA_SUCCESS) return r;
  *library = new CUlib_st{mod};
  return CUDA_SUCCESS;
}
CUresult cuLibraryLoadFromFile(CUlibrary* library, const char* fileName, CUjit_option*, void**,
                               unsigned int, CUlibraryOption*, void**, unsigned int) {
  TR("cuLibraryLoadFromFile");
  REQUIRE_INIT();
  if (!library || !fileName) return CUDA_ERROR_INVALID_VALUE;
  CUmodule mod = nullptr;
  CUresult r = cuModuleLoad(&mod, fileName);
  if (r != CUDA_SUCCESS) return r;
  *library = new CUlib_st{mod};
  return CUDA_SUCCESS;
}
CUresult cuLibraryUnload(CUlibrary library) {
  if (library) {
    delete library->mod;
    delete library;
  }
  return CUDA_SUCCESS;
}
CUresult cuLibraryGetModule(CUmodule* pMod, CUlibrary library) {
  if (!pMod || !library) return CUDA_ERROR_INVALID_VALUE;
  *pMod = library->mod;
  return CUDA_SUCCESS;
}
CUresult cuLibraryGetKernel(CUkernel* pKernel, CUlibrary library, const char* name) {
  TR("cuLibraryGetKernel name=%s", name ? name : "?");
  REQUIRE_INIT();
  if (!pKernel || !library || !name) return CUDA_ERROR_INVALID_VALUE;
  *pKernel = new CUkern_st{library->mod, name};
  return CUDA_SUCCESS;
}
CUresult cuKernelGetFunction(CUfunction* pFunc, CUkernel kernel) {
  TR("cuKernelGetFunction");
  if (!pFunc || !kernel) return CUDA_ERROR_INVALID_VALUE;
  *pFunc = new CUfunc_st{kernel->mod, kernel->name};
  return CUDA_SUCCESS;
}
CUresult cuLibraryGetGlobal(CUdeviceptr* dptr, size_t* bytes, CUlibrary library,
                            const char* name) {
  if (!library) return CUDA_ERROR_INVALID_VALUE;
  return cuModuleGetGlobal(dptr, bytes, library->mod, name);
}
CUresult cuLibraryGetManaged(CUdeviceptr* dptr, size_t* bytes, CUlibrary library,
                             const char* name) {
  return cuLibraryGetGlobal(dptr, bytes, library, name);
}
CUresult cuKernelGetAttribute(int* pi, CUfunction_attribute attrib, CUkernel kernel, CUdevice) {
  if (!kernel) return CUDA_ERROR_INVALID_VALUE;
  CUfunc_st f{kernel->mod, kernel->name};
  return cuFuncGetAttribute(pi, attrib, &f);
}
CUresult cuKernelSetAttribute(CUfunction_attribute, int, CUkernel, CUdevice) {
  return CUDA_SUCCESS;
}

// ---- streams / events --------------------------------------------------------------

CUresult cuStreamCreate(CUstream* phStream, unsigned int flags) {
  REQUIRE_INIT();
  if (!phStream) return CUDA_ERROR_INVALID_VALUE;
  *phStream = new CUstream_st{flags};
  return CUDA_SUCCESS;
}
CUresult cuStreamDestroy(CUstream hStream) {
  delete hStream;
  return CUDA_SUCCESS;
}
CUresult cuStreamSynchronize(CUstream) { return CUDA_SUCCESS; }
CUresult cuStreamQuery(CUstream) { return CUDA_SUCCESS; }

CUresult cuEventCreate(CUevent* phEvent, unsigned int) {
  REQUIRE_INIT();
  if (!phEvent) return CUDA_ERROR_INVALID_VALUE;
  *phEvent = new CUevent_st{{}, false};
  return CUDA_SUCCESS;
}
CUresult cuEventRecord(CUevent hEvent, CUstream) {
  if (!hEvent) return CUDA_ERROR_INVALID_HANDLE;
  hEvent->tp = std::chrono::steady_clock::now();
  hEvent->recorded = true;
  return CUDA_SUCCESS;
}
CUresult cuEventSynchronize(CUevent hEvent) {
  return hEvent ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}
CUresult cuEventQuery(CUevent hEvent) {
  return hEvent ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}
CUresult cuEventElapsedTime(float* pMilliseconds, CUevent hStart, CUevent hEnd) {
  if (!pMilliseconds || !hStart || !hEnd || !hStart->recorded || !hEnd->recorded)
    return CUDA_ERROR_INVALID_HANDLE;
  *pMilliseconds = std::chrono::duration<float, std::milli>(hEnd->tp - hStart->tp).count();
  return CUDA_SUCCESS;
}
CUresult cuEventDestroy(CUevent hEvent) {
  delete hEvent;
  return CUDA_SUCCESS;
}

// ---- errors ---------------------------------------------------------------------------

CUresult cuGetErrorName(CUresult error, const char** pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  switch (error) {
    case CUDA_SUCCESS: *pStr = "CUDA_SUCCESS"; break;
    case CUDA_ERROR_INVALID_VALUE: *pStr = "CUDA_ERROR_INVALID_VALUE"; break;
    case CUDA_ERROR_OUT_OF_MEMORY: *pStr = "CUDA_ERROR_OUT_OF_MEMORY"; break;
    case CUDA_ERROR_NOT_INITIALIZED: *pStr = "CUDA_ERROR_NOT_INITIALIZED"; break;
    case CUDA_ERROR_INVALID_DEVICE: *pStr = "CUDA_ERROR_INVALID_DEVICE"; break;
    case CUDA_ERROR_NOT_FOUND: *pStr = "CUDA_ERROR_NOT_FOUND"; break;
    case CUDA_ERROR_NOT_SUPPORTED: *pStr = "CUDA_ERROR_NOT_SUPPORTED"; break;
    default: *pStr = "CUDA_ERROR_UNKNOWN"; break;
  }
  return CUDA_SUCCESS;
}
CUresult cuGetErrorString(CUresult error, const char** pStr) {
  return cuGetErrorName(error, pStr);
}

// ---- proc address / export table -------------------------------------------------------

// Generic fallback for any driver entry point resolved but not implemented.
// Static cudart requires its full required entry set to resolve to non-null
// pointers during init (else it aborts before we can even report why); routing
// unknowns here lets init proceed far enough to reach cuGetExportTable, where
// we emit the actionable "statically linked cudart" guidance. Returning
// NOT_SUPPORTED (rather than a garbage success) keeps any incidental call
// clean. Set CUMOCK_NO_STUB=1 to resolve unknowns as NOT_FOUND instead.
extern "C" CUresult cumock_unimpl_stub() {
  if (getenv("CUMOCK_TRACE_EXPORT"))
    fprintf(stderr, "[cumock CALL] generic-stub invoked (unimplemented driver fn)\n");
  return CUDA_ERROR_NOT_SUPPORTED;
}

// CUDA 12 headers #define cuGetProcAddress cuGetProcAddress_v2; drop the
// rename so we can export both the v1 (4-arg) and v2 (5-arg) symbols.
#ifdef cuGetProcAddress
#undef cuGetProcAddress
#endif

CUresult cuGetProcAddress_v2(const char* symbol, void** pfn, int cudaVersion, cuuint64_t flags,
                             CUdriverProcAddressQueryResult* symbolStatus);

CUresult cuGetProcAddress(const char* symbol, void** pfn, int cudaVersion, cuuint64_t flags) {
  return cuGetProcAddress_v2(symbol, pfn, cudaVersion, flags, nullptr);
}

CUresult cuGetProcAddress_v2(const char* symbol, void** pfn, int cudaVersion,
                             cuuint64_t /*flags*/,
                             CUdriverProcAddressQueryResult* symbolStatus) {
  if (!symbol || !pfn) return CUDA_ERROR_INVALID_VALUE;
  bool trace = getenv("CUMOCK_TRACE_EXPORT") != nullptr;
  struct Entry {
    const char* name;
    void* fn;
  };
  // #name stringizes the pre-expansion (base) name; &name resolves to the
  // versioned (_v2) symbol when cuda.h maps it — exactly the pairing the
  // runtime asks for.
#define CUMOCK_ENTRY(sym) {#sym, (void*)&sym}
  static const Entry table[] = {
      CUMOCK_ENTRY(cuInit), CUMOCK_ENTRY(cuDriverGetVersion),
      CUMOCK_ENTRY(cuDeviceGetCount), CUMOCK_ENTRY(cuDeviceGet),
      CUMOCK_ENTRY(cuDeviceGetName), CUMOCK_ENTRY(cuDeviceTotalMem),
      CUMOCK_ENTRY(cuDeviceGetAttribute), CUMOCK_ENTRY(cuDeviceGetUuid),
      CUMOCK_ENTRY(cuDeviceComputeCapability),
      CUMOCK_ENTRY(cuDevicePrimaryCtxRetain), CUMOCK_ENTRY(cuDevicePrimaryCtxRelease),
      CUMOCK_ENTRY(cuDevicePrimaryCtxGetState), CUMOCK_ENTRY(cuDevicePrimaryCtxSetFlags),
      CUMOCK_ENTRY(cuCtxCreate), CUMOCK_ENTRY(cuCtxDestroy),
      CUMOCK_ENTRY(cuCtxGetCurrent), CUMOCK_ENTRY(cuCtxSetCurrent),
      CUMOCK_ENTRY(cuCtxPushCurrent), CUMOCK_ENTRY(cuCtxPopCurrent),
      CUMOCK_ENTRY(cuCtxGetDevice), CUMOCK_ENTRY(cuCtxSynchronize),
      CUMOCK_ENTRY(cuCtxGetApiVersion), CUMOCK_ENTRY(cuCtxGetStreamPriorityRange),
      CUMOCK_ENTRY(cuMemGetInfo), CUMOCK_ENTRY(cuMemAlloc), CUMOCK_ENTRY(cuMemFree),
      CUMOCK_ENTRY(cuMemAllocHost), CUMOCK_ENTRY(cuMemFreeHost),
      CUMOCK_ENTRY(cuMemHostAlloc), CUMOCK_ENTRY(cuMemAllocManaged),
      CUMOCK_ENTRY(cuMemcpyHtoD), CUMOCK_ENTRY(cuMemcpyDtoH), CUMOCK_ENTRY(cuMemcpyDtoD),
      CUMOCK_ENTRY(cuMemcpyHtoDAsync), CUMOCK_ENTRY(cuMemcpyDtoHAsync),
      CUMOCK_ENTRY(cuMemsetD8), CUMOCK_ENTRY(cuMemsetD32),
      CUMOCK_ENTRY(cuModuleLoad), CUMOCK_ENTRY(cuModuleLoadData),
      CUMOCK_ENTRY(cuModuleLoadDataEx), CUMOCK_ENTRY(cuModuleLoadFatBinary),
      CUMOCK_ENTRY(cuModuleUnload), CUMOCK_ENTRY(cuModuleGetFunction),
      CUMOCK_ENTRY(cuModuleGetGlobal), CUMOCK_ENTRY(cuModuleGetLoadingMode),
      CUMOCK_ENTRY(cuLibraryLoadData), CUMOCK_ENTRY(cuLibraryLoadFromFile),
      CUMOCK_ENTRY(cuLibraryUnload), CUMOCK_ENTRY(cuLibraryGetModule),
      CUMOCK_ENTRY(cuLibraryGetKernel), CUMOCK_ENTRY(cuLibraryGetGlobal),
      CUMOCK_ENTRY(cuLibraryGetManaged), CUMOCK_ENTRY(cuKernelGetFunction),
      CUMOCK_ENTRY(cuKernelGetAttribute), CUMOCK_ENTRY(cuKernelSetAttribute),
      CUMOCK_ENTRY(cuLaunchKernelEx),
      CUMOCK_ENTRY(cuFuncGetAttribute), CUMOCK_ENTRY(cuFuncSetAttribute),
      CUMOCK_ENTRY(cuFuncSetCacheConfig), CUMOCK_ENTRY(cuLaunchKernel),
      CUMOCK_ENTRY(cuStreamCreate), CUMOCK_ENTRY(cuStreamDestroy),
      CUMOCK_ENTRY(cuStreamSynchronize), CUMOCK_ENTRY(cuStreamQuery),
      CUMOCK_ENTRY(cuEventCreate), CUMOCK_ENTRY(cuEventRecord),
      CUMOCK_ENTRY(cuEventSynchronize), CUMOCK_ENTRY(cuEventQuery),
      CUMOCK_ENTRY(cuEventElapsedTime), CUMOCK_ENTRY(cuEventDestroy),
      CUMOCK_ENTRY(cuGetErrorName), CUMOCK_ENTRY(cuGetErrorString),
      CUMOCK_ENTRY(cuGetProcAddress), CUMOCK_ENTRY(cuGetExportTable),
  };
#undef CUMOCK_ENTRY
  for (const Entry& e : table) {
    if (strcmp(symbol, e.name) == 0) {
      *pfn = e.fn;
      if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS;
      if (trace) fprintf(stderr, "[cumock trace] cuGetProcAddress('%s', v=%d) -> OK\n", symbol, cudaVersion);
      return CUDA_SUCCESS;
    }
  }
  // Route unknown-but-requested driver functions to a benign stub so cudart's
  // init gate (which requires its entry set to resolve) passes. This is what
  // lets STATICALLY-linked cudart binaries run against the mock driver.
  if (getenv("CUMOCK_NO_STUB") == nullptr) {
    if (trace)
      fprintf(stderr, "[cumock trace] cuGetProcAddress('%s', v=%d) -> STUB\n", symbol, cudaVersion);
    *pfn = (void*)&cumock_unimpl_stub;
    if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS;
    return CUDA_SUCCESS;
  }
  if (trace || verbose())
    fprintf(stderr, "[cumock trace] cuGetProcAddress('%s', v=%d) -> NOT_FOUND\n", symbol, cudaVersion);
  *pfn = nullptr;
  if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  return CUDA_ERROR_NOT_FOUND;
}

// ---- CUDA dark-API export tables (statically-linked cudart) -----------------
//
// CUDA's static cudart reaches the driver through undocumented "export tables"
// (cuGetExportTable), not the public cu* API. The table UUIDs and slot
// signatures below are the ones reverse-engineered by the ZLUDA project
// (github.com/vosen/ZLUDA, dark_api/src/lib.rs), matched against what CUDA 12.4
// cudart actually calls (traced empirically). Implementing the slots it uses
// routes its module loading + context/bookkeeping through the mock, after
// which it launches via the public cuLaunchKernel we already provide — so
// statically-linked binaries execute on the interpreter like any other.

// CUDART_INTERFACE slot 1/6/8: load a module from a fatbin(-wrapper); delegate
// to the interpreter's fatbin parser (it accepts wrapper or raw fatbin).
CUresult dark_get_module_from_cubin(CUmodule* module, const void* fatbinc_wrapper) {
  return module_from_image(module, fatbinc_wrapper);
}
CUresult dark_get_module_from_cubin_ext1(CUmodule* module, const void* wrapper, void*, void*,
                                         unsigned) {
  return module_from_image(module, wrapper);
}
CUresult dark_get_module_from_cubin_ext2(const void* fatbin_header, CUmodule* module, void*,
                                         void*, unsigned) {
  return module_from_image(module, fatbin_header);
}
// CUDART_INTERFACE slot 2: hand cudart the primary context for a device.
CUresult dark_cudart_interface_fn2(CUcontext* pctx, CUdevice /*dev*/) {
  if (pctx) *pctx = primary_ctx();
  t_ctx = primary_ctx();
  return CUDA_SUCCESS;
}
void dark_cudart_interface_fn7(size_t) {}
CUresult dark_load_compilers() { return CUDA_SUCCESS; }  // PTX is interpreted; no real compiler
CUresult dark_ok() { return CUDA_SUCCESS; }              // benign filler for unused slots

// CTX_CREATE_BYPASS slot 1: cudart's fast path to a context — give it primary.
CUresult dark_ctx_create_bypass(CUcontext* pctx, unsigned, CUdevice) {
  if (pctx) *pctx = primary_ctx();
  t_ctx = primary_ctx();
  return CUDA_SUCCESS;
}

const void** table_cudart_interface();  // forward decls (defined below)
const void** table_integrity_check();

// INTEGRITY_CHECK slot 1: NVIDIA's anti-tamper hash. For the two protocol
// "test" versions (version % 10 in {0,1}) the reference hash is a fixed
// constant; otherwise it is a full multi-pass hash over the driver version,
// process/thread ids, the export-table addresses, and per-device info — which
// cudart recomputes and compares. Every input is one both sides observe
// identically (same process/thread, our table pointers, our virtual device),
// so the mock's hash matches cudart's. Algorithm reverse-engineered by ZLUDA
// (dark_api/src/lib.rs) and ported byte-for-byte (verified vs its vectors).
CUresult dark_integrity_check(unsigned version, unsigned long long unix_seconds,
                              unsigned long long* result) {
  if (getenv("CUMOCK_TRACE_EXPORT"))
    fprintf(stderr, "[cumock CALL] integrity_check version=%u (mod10=%u)\n", version,
            version % 10);
  if (!result) return CUDA_SUCCESS;
  if (version % 10 == 0) {
    result[0] = 0x3341181C03CB675CULL;
    result[1] = 0x8ED383AA1F4CD1E8ULL;
  } else if (version % 10 == 1) {
    result[0] = 0x1841181C03CB675CULL;
    result[1] = 0x8ED383AA1F4CD1E8ULL;
  } else {
    const void** ci = table_cudart_interface();
    const void** ic = table_integrity_check();
    cumock_integrity::compute((uint32_t)version, unix_seconds, device_count(),
                              (const void*)ci, (const void*)ic, ic[1], result);
  }
  return CUDA_SUCCESS;
}
// CONTEXT_CHECKS slot 2: the checked bits are never set — return zeros.
CUresult dark_context_check(CUcontext, unsigned* result1, const void** result2) {
  if (result1) *result1 = 0;
  if (result2) *result2 = nullptr;
  return CUDA_SUCCESS;
}

// TOOLS_RUNTIME_CALLBACK_HOOKS slot 2/6: give cudart a zeroed scratch buffer.
void dark_get_unknown_buffer(void** ptr, size_t* size) {
  static char buf[1 << 16];
  if (ptr) *ptr = buf;
  if (size) *size = sizeof(buf);
}

// CONTEXT_LOCAL_STORAGE slots 0/1/2: put / delete / get.
CUresult dark_cls_put(CUcontext ctx, void* key, void* value, void* /*dtor*/) {
  std::lock_guard<std::mutex> lk(g_cls_mtx);
  cls_map()[{(void*)ctx, key}] = value;
  return CUDA_SUCCESS;
}
CUresult dark_cls_delete(CUcontext ctx, void* key) {
  std::lock_guard<std::mutex> lk(g_cls_mtx);
  cls_map().erase({(void*)ctx, key});
  return CUDA_SUCCESS;
}
CUresult dark_cls_get(void** value, CUcontext ctx, void* key) {
  std::lock_guard<std::mutex> lk(g_cls_mtx);
  auto it = cls_map().find({(void*)ctx, key});
  if (it == cls_map().end()) {
    if (value) *value = nullptr;
    return CUDA_ERROR_NOT_FOUND;
  }
  if (value) *value = it->second;
  return CUDA_SUCCESS;
}

const void** table_cudart_interface() {
  static const void* t[13] = {};
  t[0] = (const void*)(uintptr_t)(13 * sizeof(void*));
  t[1] = (const void*)&dark_get_module_from_cubin;
  t[2] = (const void*)&dark_cudart_interface_fn2;
  t[6] = (const void*)&dark_get_module_from_cubin_ext1;
  t[7] = (const void*)&dark_cudart_interface_fn7;
  t[8] = (const void*)&dark_get_module_from_cubin_ext2;
  t[12] = (const void*)&dark_load_compilers;
  for (int i = 1; i < 13; i++)
    if (!t[i]) t[i] = (const void*)&dark_ok;
  return t;
}
const void** table_callback_hooks() {
  static const void* t[7] = {};
  t[0] = (const void*)(uintptr_t)(7 * sizeof(void*));
  t[2] = (const void*)&dark_get_unknown_buffer;
  t[6] = (const void*)&dark_get_unknown_buffer;
  for (int i = 1; i < 7; i++)
    if (!t[i]) t[i] = (const void*)&dark_ok;
  return t;
}
const void** table_context_local_storage() {
  static const void* t[4];
  t[0] = (const void*)&dark_cls_put;
  t[1] = (const void*)&dark_cls_delete;
  t[2] = (const void*)&dark_cls_get;
  t[3] = (const void*)&dark_ok;
  return t;
}
const void** table_ctx_create_bypass() {
  static const void* t[2];
  t[0] = (const void*)(uintptr_t)(2 * sizeof(void*));
  t[1] = (const void*)&dark_ctx_create_bypass;
  return t;
}
const void** table_integrity_check() {
  static const void* t[3];
  t[0] = (const void*)(uintptr_t)(3 * sizeof(void*));
  t[1] = (const void*)&dark_integrity_check;
  t[2] = (const void*)&dark_ok;
  return t;
}
const void** table_context_checks() {
  static const void* t[4];
  t[0] = (const void*)(uintptr_t)(4 * sizeof(void*));
  t[1] = (const void*)&dark_ok;
  t[2] = (const void*)&dark_context_check;
  t[3] = (const void*)&dark_ok;  // check_fn3 returns 0
  return t;
}
// Size-only table of N slots ([0] = byte size, rest benign) for the tables
// cudart requires to exist but whose functions it doesn't call on our paths.
const void** generic_table(int n) {
  static std::mutex m;
  static std::map<int, const void**> cache;
  std::lock_guard<std::mutex> lk(m);
  auto it = cache.find(n);
  if (it != cache.end()) return it->second;
  const void** t = new const void*[n];
  t[0] = (const void*)(uintptr_t)(n * sizeof(void*));
  for (int i = 1; i < n; i++) t[i] = (const void*)&dark_ok;
  cache[n] = t;
  return t;
}
static bool uuid_eq(const CUuuid* id, const unsigned char (&k)[16]) {
  return id && memcmp(id->bytes, k, 16) == 0;
}

CUresult cuGetExportTable(const void** ppExportTable, const CUuuid* id) {
  if (id && (verbose() || getenv("CUMOCK_TRACE_EXPORT"))) {
    const unsigned char* b = (const unsigned char*)id->bytes;
    fprintf(stderr, "[cumock appliance] cuGetExportTable uuid=");
    for (int i = 0; i < 16; i++) fprintf(stderr, "%02x", b[i]);
    fprintf(stderr, "\n");
  }
  if (!ppExportTable) return CUDA_ERROR_INVALID_VALUE;

  // UUIDs and slot counts reverse-engineered by ZLUDA (dark_api/src/lib.rs).
  static const unsigned char U_CUDART_INTERFACE[16] = {0x6b, 0xd5, 0xfb, 0x6c, 0x5b, 0xf4,
                                                       0xe7, 0x4a, 0x89, 0x87, 0xd9, 0x39,
                                                       0x12, 0xfd, 0x9d, 0xf9};
  static const unsigned char U_CALLBACK_HOOKS[16] = {0xa0, 0x94, 0x79, 0x8c, 0x2e, 0x74,
                                                     0x2e, 0x74, 0x93, 0xf2, 0x08, 0x00,
                                                     0x20, 0x0c, 0x0a, 0x66};
  static const unsigned char U_CTX_LOCAL_STORAGE[16] = {0xc6, 0x93, 0x33, 0x6e, 0x11, 0x21,
                                                        0xdf, 0x11, 0xa8, 0xc3, 0x68, 0xf3,
                                                        0x55, 0xd8, 0x95, 0x93};
  static const unsigned char U_CTX_CREATE_BYPASS[16] = {0x0c, 0xa5, 0x0b, 0x8c, 0x10, 0x04,
                                                        0x92, 0x9a, 0x89, 0xa7, 0xd0, 0xdf,
                                                        0x10, 0xe7, 0x72, 0x86};
  if (uuid_eq(id, U_CUDART_INTERFACE)) {
    *ppExportTable = (const void*)table_cudart_interface();
    return CUDA_SUCCESS;
  }
  if (uuid_eq(id, U_CALLBACK_HOOKS)) {
    *ppExportTable = (const void*)table_callback_hooks();
    return CUDA_SUCCESS;
  }
  if (uuid_eq(id, U_CTX_LOCAL_STORAGE)) {
    *ppExportTable = (const void*)table_context_local_storage();
    return CUDA_SUCCESS;
  }
  if (uuid_eq(id, U_CTX_CREATE_BYPASS)) {
    *ppExportTable = (const void*)table_ctx_create_bypass();
    return CUDA_SUCCESS;
  }
  static const unsigned char U_INTEGRITY_CHECK[16] = {0xd4, 0x08, 0x20, 0x55, 0xbd, 0xe6,
                                                      0x70, 0x4b, 0x8d, 0x34, 0xba, 0x12,
                                                      0x3c, 0x66, 0xe1, 0xf2};
  static const unsigned char U_CONTEXT_CHECKS[16] = {0x26, 0x3e, 0x88, 0x60, 0x7c, 0xd2,
                                                     0x61, 0x43, 0x92, 0xf6, 0xbb, 0xd5,
                                                     0x00, 0x6d, 0xfa, 0x7e};
  if (uuid_eq(id, U_INTEGRITY_CHECK)) {
    *ppExportTable = (const void*)table_integrity_check();
    return CUDA_SUCCESS;
  }
  if (uuid_eq(id, U_CONTEXT_CHECKS)) {
    *ppExportTable = (const void*)table_context_checks();
    return CUDA_SUCCESS;
  }
  // The remaining tables cudart may require to exist: TOOLS_TLS[4],
  // HEAP_ACCESS[3], DEVICE_EXTENDED_RT[26], INTEGRITY_CHECK[3],
  // CONTEXT_CHECKS[4], HYBRID_CUDART[3]. Their functions aren't called on the
  // malloc/module/launch path, so a size-only table satisfies the handshake.
  struct Generic {
    unsigned char uuid[16];
    int n;
  };
  static const Generic generics[] = {
      {{0x42, 0xd8, 0x5a, 0x81, 0x23, 0xf6, 0xcb, 0x47, 0x82, 0x98, 0xf6, 0xe7, 0x8a, 0x3a,
        0xec, 0xdc}, 4},  // TOOLS_TLS
      {{0x19, 0x5b, 0xcb, 0xf4, 0xd6, 0x7d, 0x02, 0x4a, 0xac, 0xc5, 0x1d, 0x29, 0xce, 0xa6,
        0x31, 0xae}, 3},  // HEAP_ACCESS
      {{0xb1, 0x05, 0x41, 0xe1, 0xf7, 0xc7, 0xc7, 0x4a, 0x9f, 0x64, 0xf2, 0x23, 0xbe, 0x99,
        0xf1, 0xe2}, 26},  // DEVICE_EXTENDED_RT
      {{0xdd, 0x9e, 0x98, 0xa4, 0xf4, 0x10, 0x48, 0x44, 0x99, 0xb0, 0xe2, 0xae, 0xb7, 0xb4,
        0x32, 0xb5}, 3},  // HYBRID_CUDART
  };
  for (const auto& g : generics) {
    if (uuid_eq(id, g.uuid)) {
      *ppExportTable = (const void*)generic_table(g.n);
      return CUDA_SUCCESS;
    }
  }

  *ppExportTable = nullptr;
  return CUDA_ERROR_NOT_SUPPORTED;
}

}  // extern "C"
