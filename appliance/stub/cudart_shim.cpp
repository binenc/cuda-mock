// cudart_shim.cpp — a mock libcudart.so.12 for the cuda-mock appliance.
//
// Compiled INSIDE the container against NVIDIA's real CUDA headers, so every
// struct layout, enum value, and prototype matches the real runtime ABI by
// construction. Binaries built with the (wrapped) real nvcc load this library
// and see a working CUDA device: allocations, copies, symbols, streams, and
// events all function; kernel launches are validated and RECORDED (name +
// geometry) but not executed — this is compile/flow fidelity, not compute.
//
// Env (same as the native cumock runtime):
//   CUMOCK_DEVICE, CUMOCK_MEM_LIMIT, CUMOCK_DEVICE_COUNT,
//   CUMOCK_QUIET, CUMOCK_VERBOSE, CUMOCK_LAUNCH_LOG=<file>
//
// Build: g++ -shared -fPIC -O2 -std=c++17 -I/usr/local/cuda/include \
//        cudart_shim.cpp -o libcudart.so.12 -Wl,-soname,libcudart.so.12

#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <strings.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ptxrt.h"

// cudaStream_t / cudaEvent_t are opaque in the public headers; we complete
// them here.
struct CUstream_st {
  unsigned flags;
  int priority;
};
struct CUevent_st {
  std::chrono::steady_clock::time_point tp;
  bool recorded;
  unsigned flags;
};

namespace {

// ---- diagnostics -----------------------------------------------------------

bool env_flag(const char* name) {
  const char* v = getenv(name);
  return v && *v && strcmp(v, "0") != 0;
}
bool quiet() { static bool s = env_flag("CUMOCK_QUIET"); return s; }
bool verbose() { static bool s = env_flag("CUMOCK_VERBOSE"); return s; }

thread_local cudaError_t t_last_error = cudaSuccess;

void vreport(const char* level, const char* fmt, va_list ap) {
  fprintf(stderr, "[cumock appliance] %s: ", level);
  vfprintf(stderr, fmt, ap);
  fputc('\n', stderr);
}
cudaError_t fail(cudaError_t err, const char* fmt, ...) {
  if (!quiet()) {
    va_list ap;
    va_start(ap, fmt);
    vreport("error", fmt, ap);
    va_end(ap);
  }
  t_last_error = err;
  return err;
}
void warn(const char* fmt, ...) {
  if (quiet()) return;
  va_list ap;
  va_start(ap, fmt);
  vreport("warning", fmt, ap);
  va_end(ap);
}
void info(const char* fmt, ...) {
  if (!verbose()) return;
  va_list ap;
  va_start(ap, fmt);
  vreport("info", fmt, ap);
  va_end(ap);
}

// ---- virtual device --------------------------------------------------------

struct Profile {
  const char* key;
  const char* name;
  size_t mem_bytes;
  int sms;
  int major, minor;
  int clock_khz, mem_clock_khz, bus_bits, l2_bytes, threads_per_sm;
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
    warn("unknown CUMOCK_DEVICE '%s', using '%s'", env, table[0].key);
    return &table[0];
  }();
  return *sel;
}

size_t parse_size(const char* s, bool* ok) {
  char* end = nullptr;
  unsigned long long v = strtoull(s, &end, 10);
  if (end == s) { *ok = false; return 0; }
  unsigned long long mult = 1;
  if (*end == 'k' || *end == 'K') mult = 1ull << 10;
  else if (*end == 'm' || *end == 'M') mult = 1ull << 20;
  else if (*end == 'g' || *end == 'G') mult = 1ull << 30;
  *ok = true;
  return (size_t)(v * mult);
}

size_t virtual_total() {
  static size_t v = [] {
    if (const char* e = getenv("CUMOCK_MEM_LIMIT")) {
      bool ok = false;
      size_t n = parse_size(e, &ok);
      if (ok && n > 0) return n;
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

int& current_device() {
  static int d = 0;
  return d;
}

void ensure_init() {
  static std::once_flag once;
  std::call_once(once, [] {
    if (quiet()) return;
    const Profile& p = profile();
    fprintf(stderr,
            "[cumock appliance] mock libcudart — device 0: %s (virtual, compute %d.%d, "
            "%zu MB) — kernels execute on the host CPU via the built-in PTX interpreter "
            "(CUMOCK_PTX=0 to disable)\n",
            p.name, p.major, p.minor, virtual_total() >> 20);
  });
}

// ---- allocation registry ---------------------------------------------------

enum class MemClass { Unknown, Device, PinnedHost, Managed };
struct AllocInfo {
  size_t size;
  MemClass cls;
};
struct MemRegistry {
  std::mutex m;
  std::map<uintptr_t, AllocInfo> map;
  size_t used = 0;
};
MemRegistry& mem_registry() {
  static MemRegistry r;
  return r;
}

cudaError_t alloc_impl(void** out, size_t size, MemClass cls, const char* api) {
  ensure_init();
  if (!out) return fail(cudaErrorInvalidValue, "%s: null output pointer", api);
  auto& reg = mem_registry();
  if (cls != MemClass::PinnedHost) {
    std::lock_guard<std::mutex> lk(reg.m);
    if (reg.used + size > virtual_total())
      return fail(cudaErrorMemoryAllocation,
                  "%s(%zu): virtual device out of memory (%zu of %zu bytes in use)", api,
                  size, reg.used, virtual_total());
    reg.used += size;
  }
  void* p = nullptr;
  if (posix_memalign(&p, 256, size ? size : 1) != 0) {
    if (cls != MemClass::PinnedHost) {
      std::lock_guard<std::mutex> lk(reg.m);
      reg.used -= size;
    }
    return fail(cudaErrorMemoryAllocation, "%s(%zu): host allocation failed", api, size);
  }
  {
    std::lock_guard<std::mutex> lk(reg.m);
    reg.map[(uintptr_t)p] = AllocInfo{size, cls};
  }
  info("%s -> %p (%zu bytes)", api, p, size);
  *out = p;
  return cudaSuccess;
}

cudaError_t free_impl(void* p, bool device_side, const char* api) {
  if (!p) return cudaSuccess;
  auto& reg = mem_registry();
  std::lock_guard<std::mutex> lk(reg.m);
  auto it = reg.map.find((uintptr_t)p);
  if (it == reg.map.end())
    return fail(cudaErrorInvalidValue, "%s(%p): not a CUDA allocation", api, p);
  bool is_dev = it->second.cls != MemClass::PinnedHost;
  if (is_dev != device_side)
    return fail(cudaErrorInvalidValue, "%s(%p): wrong free for this allocation type", api, p);
  if (is_dev) reg.used -= it->second.size;
  reg.map.erase(it);
  free(p);
  return cudaSuccess;
}

struct Located {
  bool found = false;
  uintptr_t base = 0;
  size_t offset = 0;
  AllocInfo inf{0, MemClass::Unknown};
};
Located locate(const void* p) {
  Located loc;
  if (!p) return loc;
  auto& reg = mem_registry();
  std::lock_guard<std::mutex> lk(reg.m);
  auto it = reg.map.upper_bound((uintptr_t)p);
  if (it == reg.map.begin()) return loc;
  --it;
  uintptr_t up = (uintptr_t)p;
  if (up >= it->first && up < it->first + it->second.size) {
    loc.found = true;
    loc.base = it->first;
    loc.offset = up - it->first;
    loc.inf = it->second;
  }
  return loc;
}

cudaError_t bounded_copy(void* dst, const void* src, size_t count, const char* api) {
  if (count == 0) return cudaSuccess;
  if (!dst || !src) return fail(cudaErrorInvalidValue, "%s: null pointer", api);
  Located d = locate(dst), s = locate(src);
  if (d.found && d.offset + count > d.inf.size)
    return fail(cudaErrorInvalidValue, "%s: %zu bytes overflows destination allocation (%zu bytes)",
                api, count, d.inf.size);
  if (s.found && s.offset + count > s.inf.size)
    return fail(cudaErrorInvalidValue, "%s: %zu bytes overflows source allocation (%zu bytes)",
                api, count, s.inf.size);
  memmove(dst, src, count);
  return cudaSuccess;
}

// ---- fatbinary / kernel / symbol registration ------------------------------

// One per __cudaRegisterFatBinary handle: the fatbin blob plus the lazily
// loaded PTX interpreter module for it.
struct ModuleState {
  const void* fatbin = nullptr;
  PtxModule* ptx = nullptr;
  bool load_attempted = false;
  std::string load_error;
};

struct FuncInfo {
  std::string name;
  ModuleState* mod;
};

struct SymbolInfo {
  std::string name;
  size_t size;
};
struct Registry {
  std::mutex m;
  std::unordered_map<const void*, FuncInfo> funcs;      // host stub -> kernel
  std::unordered_map<const void*, SymbolInfo> vars;     // host shadow -> symbol
  std::unordered_set<const void*> warned;               // fallback warned per kernel
};
Registry& registry() {
  static Registry r;
  return r;
}

// CUMOCK_PTX: 1/unset = interpret kernels; 0/off = record only;
// require = interpreter failures become launch errors.
enum class PtxMode { On, Off, Require };
PtxMode ptx_mode() {
  static PtxMode m = [] {
    const char* e = getenv("CUMOCK_PTX");
    if (!e || !*e) return PtxMode::On;
    if (strcmp(e, "0") == 0 || strcasecmp(e, "off") == 0) return PtxMode::Off;
    if (strcasecmp(e, "require") == 0) return PtxMode::Require;
    return PtxMode::On;
  }();
  return m;
}

struct CallCfg {
  dim3 g, b;
  size_t sh;
  cudaStream_t st;
};
thread_local std::vector<CallCfg> t_cfg;

std::atomic<long long> g_launch_count{0};

void log_launch(const char* name, dim3 g, dim3 b, size_t sh, bool executed) {
  const char* status = executed ? "executed" : "recorded";
  long long n = ++g_launch_count;
  if (n == 1 && !quiet())
    fprintf(stderr,
            "[cumock appliance] first kernel launch: %s (%s%s)\n", name, status,
            executed ? " on host CPU via the PTX interpreter" : ", not executed");
  if (verbose())
    fprintf(stderr,
            "[cumock appliance] launch %s grid=(%u,%u,%u) block=(%u,%u,%u) shmem=%zu status=%s\n",
            name, g.x, g.y, g.z, b.x, b.y, b.z, sh, status);
  if (const char* path = getenv("CUMOCK_LAUNCH_LOG")) {
    if (FILE* f = fopen(path, "a")) {
      fprintf(f, "launch %s grid=(%u,%u,%u) block=(%u,%u,%u) shmem=%zu status=%s\n", name, g.x,
              g.y, g.z, b.x, b.y, b.z, sh, status);
      fclose(f);
    }
  }
}

void fill_props(cudaDeviceProp* prop) {
  const Profile& p = profile();
  memset(prop, 0, sizeof(*prop));
  snprintf(prop->name, sizeof(prop->name), "%s", p.name);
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
  prop->cooperativeLaunch = 1;
  prop->maxBlocksPerMultiProcessor = 32;
}

cudaError_t check_device(int device, const char* api) {
  if (device < 0 || device >= device_count())
    return fail(cudaErrorInvalidDevice, "%s(%d): device count is %d", api, device,
                device_count());
  return cudaSuccess;
}

}  // namespace

// ============================================================================
// nvcc host-stub registration ABI
// ============================================================================

extern "C" {

void** __cudaRegisterFatBinary(void* fatCubin) {
  ensure_init();
  ModuleState* state = new ModuleState;
  state->fatbin = fatCubin;
  return (void**)state;
}

void __cudaRegisterFatBinaryEnd(void**) {}

void __cudaUnregisterFatBinary(void** handle) {
  ModuleState* state = (ModuleState*)handle;
  if (state && state->ptx) ptxrt_module_free(state->ptx);
  delete state;
}

void __cudaRegisterFunction(void** handle, const char* hostFun, char*, const char* deviceName,
                            int, uint3*, uint3*, dim3*, dim3*, int*) {
  auto& r = registry();
  std::lock_guard<std::mutex> lk(r.m);
  r.funcs[(const void*)hostFun] =
      FuncInfo{deviceName ? deviceName : "<anonymous>", (ModuleState*)handle};
}

void __cudaRegisterVar(void**, char* hostVar, char*, const char* deviceName, int, size_t size,
                       int, int) {
  auto& r = registry();
  std::lock_guard<std::mutex> lk(r.m);
  r.vars[(const void*)hostVar] = SymbolInfo{deviceName ? deviceName : "<var>", size};
}

void __cudaRegisterManagedVar(void**, void** hostVarPtrAddress, char*, const char* deviceName,
                              int, size_t size, int, int) {
  // Managed vars get real backing storage so host code can dereference them.
  void* p = nullptr;
  if (alloc_impl(&p, size, MemClass::Managed, "__cudaRegisterManagedVar") == cudaSuccess) {
    *hostVarPtrAddress = p;
    auto& r = registry();
    std::lock_guard<std::mutex> lk(r.m);
    r.vars[(const void*)p] = SymbolInfo{deviceName ? deviceName : "<managed>", size};
  }
}

char __cudaInitModule(void**) { return 0; }

unsigned __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem,
                                     struct CUstream_st* stream) {
  t_cfg.push_back(CallCfg{gridDim, blockDim, sharedMem, stream});
  return 0;
}

cudaError_t __cudaPopCallConfiguration(dim3* gridDim, dim3* blockDim, size_t* sharedMem,
                                       void* stream) {
  if (t_cfg.empty()) return cudaErrorUnknown;
  CallCfg c = t_cfg.back();
  t_cfg.pop_back();
  *gridDim = c.g;
  *blockDim = c.b;
  *sharedMem = c.sh;
  *(cudaStream_t*)stream = c.st;
  return cudaSuccess;
}

// ============================================================================
// runtime API
// ============================================================================

cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args,
                             size_t sharedMem, cudaStream_t /*stream*/) {
  ensure_init();
  size_t nthr = (size_t)blockDim.x * blockDim.y * blockDim.z;
  if (nthr == 0 || nthr > 1024 || blockDim.z > 64 || gridDim.x == 0 || gridDim.y == 0 ||
      gridDim.z == 0 || gridDim.y > 65535u || gridDim.z > 65535u)
    return fail(cudaErrorInvalidConfiguration, "cudaLaunchKernel: invalid launch geometry");
  if (sharedMem > 48 * 1024)
    return fail(cudaErrorInvalidConfiguration,
                "cudaLaunchKernel: %zu bytes dynamic shared memory exceeds 49152", sharedMem);

  FuncInfo fi{"<unregistered kernel>", nullptr};
  {
    auto& r = registry();
    std::lock_guard<std::mutex> lk(r.m);
    auto it = r.funcs.find(func);
    if (it != r.funcs.end()) fi = it->second;
  }

  bool executed = false;
  std::string why;
  if (fi.mod && ptx_mode() != PtxMode::Off) {
    ModuleState* ms = fi.mod;
    {
      auto& r = registry();
      std::lock_guard<std::mutex> lk(r.m);
      if (!ms->load_attempted) {
        ms->load_attempted = true;
        char errbuf[512] = {0};
        ms->ptx = ptxrt_module_from_fatbin(ms->fatbin, errbuf, sizeof(errbuf));
        if (!ms->ptx) ms->load_error = errbuf;
      }
    }
    if (ms->ptx) {
      // Build the symbol table (name -> host shadow address) from all
      // registered __constant__/__device__ variables so the interpreter can
      // read them.
      std::vector<const char*> sym_names;
      std::vector<unsigned long long> sym_addrs;
      {
        auto& r = registry();
        std::lock_guard<std::mutex> lk(r.m);
        sym_names.reserve(r.vars.size());
        sym_addrs.reserve(r.vars.size());
        for (auto& kv : r.vars) {
          sym_names.push_back(kv.second.name.c_str());
          sym_addrs.push_back((unsigned long long)(uintptr_t)kv.first);
        }
      }
      char errbuf[512] = {0};
      int rc = ptxrt_launch(ms->ptx, fi.name.c_str(), gridDim.x, gridDim.y, gridDim.z,
                            blockDim.x, blockDim.y, blockDim.z, (unsigned)sharedMem,
                            (const void* const*)args, sym_names.data(), sym_addrs.data(),
                            sym_names.size(), errbuf, sizeof(errbuf));
      if (rc == PTXRT_OK) {
        executed = true;
      } else {
        why = errbuf;
      }
    } else {
      why = ms->load_error;
    }
  } else if (!fi.mod) {
    why = "kernel was not registered with a fatbinary";
  } else {
    why = "PTX execution disabled (CUMOCK_PTX=0)";
  }

  log_launch(fi.name.c_str(), gridDim, blockDim, sharedMem, executed);
  if (!executed) {
    bool first_for_kernel;
    {
      auto& r = registry();
      std::lock_guard<std::mutex> lk(r.m);
      first_for_kernel = r.warned.insert(func).second;
    }
    if (first_for_kernel)
      warn("kernel '%s' recorded but NOT executed: %s", fi.name.c_str(), why.c_str());
    if (ptx_mode() == PtxMode::Require)
      return fail(cudaErrorLaunchFailure, "CUMOCK_PTX=require and interpreter failed: %s",
                  why.c_str());
  }
  return cudaSuccess;
}

// ---- errors ----------------------------------------------------------------

cudaError_t cudaGetLastError(void) {
  cudaError_t e = t_last_error;
  t_last_error = cudaSuccess;
  return e;
}
cudaError_t cudaPeekAtLastError(void) { return t_last_error; }

const char* cudaGetErrorName(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return "cudaSuccess";
    case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
    case cudaErrorInvalidConfiguration: return "cudaErrorInvalidConfiguration";
    case cudaErrorInvalidDevice: return "cudaErrorInvalidDevice";
    case cudaErrorInvalidResourceHandle: return "cudaErrorInvalidResourceHandle";
    case cudaErrorNotSupported: return "cudaErrorNotSupported";
    default: return "cudaErrorUnknown";
  }
}
const char* cudaGetErrorString(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInvalidConfiguration: return "invalid configuration argument";
    case cudaErrorInvalidDevice: return "invalid device ordinal";
    case cudaErrorInvalidResourceHandle: return "invalid resource handle";
    case cudaErrorNotSupported: return "operation not supported";
    default: return "unknown error";
  }
}

// ---- device management -------------------------------------------------------

cudaError_t cudaGetDeviceCount(int* count) {
  ensure_init();
  if (!count) return fail(cudaErrorInvalidValue, "cudaGetDeviceCount: null pointer");
  *count = device_count();
  return cudaSuccess;
}

cudaError_t cudaGetDevice(int* device) {
  ensure_init();
  if (!device) return fail(cudaErrorInvalidValue, "cudaGetDevice: null pointer");
  *device = current_device();
  return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) {
  ensure_init();
  cudaError_t e = check_device(device, "cudaSetDevice");
  if (e != cudaSuccess) return e;
  current_device() = device;
  return cudaSuccess;
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
  ensure_init();
  if (!prop) return fail(cudaErrorInvalidValue, "cudaGetDeviceProperties: null pointer");
  cudaError_t e = check_device(device, "cudaGetDeviceProperties");
  if (e != cudaSuccess) return e;
  fill_props(prop);
  return cudaSuccess;
}

#ifdef cudaGetDeviceProperties
// CUDA 12 headers alias cudaGetDeviceProperties to _v2; export the legacy
// unversioned symbol too so CUDA 11-built binaries still resolve.
#undef cudaGetDeviceProperties
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
  return cudaGetDeviceProperties_v2(prop, device);
}
#else
// Header kept the unversioned name; export _v2 as well for CUDA 12 binaries.
cudaError_t cudaGetDeviceProperties_v2(cudaDeviceProp* prop, int device) {
  return cudaGetDeviceProperties(prop, device);
}
#endif

cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
  if (!value) return fail(cudaErrorInvalidValue, "cudaDeviceGetAttribute: null pointer");
  cudaError_t e = check_device(device, "cudaDeviceGetAttribute");
  if (e != cudaSuccess) return e;
  cudaDeviceProp p;
  fill_props(&p);
  switch ((int)attr) {
    case cudaDevAttrMaxThreadsPerBlock: *value = p.maxThreadsPerBlock; break;
    case cudaDevAttrMaxBlockDimX: *value = p.maxThreadsDim[0]; break;
    case cudaDevAttrMaxBlockDimY: *value = p.maxThreadsDim[1]; break;
    case cudaDevAttrMaxBlockDimZ: *value = p.maxThreadsDim[2]; break;
    case cudaDevAttrMaxGridDimX: *value = p.maxGridSize[0]; break;
    case cudaDevAttrMaxGridDimY: *value = p.maxGridSize[1]; break;
    case cudaDevAttrMaxGridDimZ: *value = p.maxGridSize[2]; break;
    case cudaDevAttrMaxSharedMemoryPerBlock: *value = (int)p.sharedMemPerBlock; break;
    case cudaDevAttrWarpSize: *value = p.warpSize; break;
    case cudaDevAttrMultiProcessorCount: *value = p.multiProcessorCount; break;
    case cudaDevAttrClockRate: *value = p.clockRate; break;
    case cudaDevAttrMemoryClockRate: *value = p.memoryClockRate; break;
    case cudaDevAttrGlobalMemoryBusWidth: *value = p.memoryBusWidth; break;
    case cudaDevAttrL2CacheSize: *value = p.l2CacheSize; break;
    case cudaDevAttrMaxThreadsPerMultiProcessor: *value = p.maxThreadsPerMultiProcessor; break;
    case cudaDevAttrUnifiedAddressing: *value = 1; break;
    case cudaDevAttrComputeCapabilityMajor: *value = p.major; break;
    case cudaDevAttrComputeCapabilityMinor: *value = p.minor; break;
    case cudaDevAttrManagedMemory: *value = 1; break;
    case cudaDevAttrConcurrentManagedAccess: *value = 1; break;
    case cudaDevAttrPageableMemoryAccess: *value = 1; break;
    case cudaDevAttrMaxSharedMemoryPerBlockOptin: *value = (int)p.sharedMemPerBlockOptin; break;
    case cudaDevAttrMaxBlocksPerMultiprocessor: *value = p.maxBlocksPerMultiProcessor; break;
    case cudaDevAttrMemoryPoolsSupported: *value = 0; break;
    case cudaDevAttrCooperativeLaunch: *value = 1; break;
    default:
      info("cudaDeviceGetAttribute: attribute %d not modeled, returning 0", (int)attr);
      *value = 0;
      break;
  }
  return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize(void) {
  ensure_init();
  return cudaSuccess;
}
cudaError_t cudaDeviceReset(void) {
  t_last_error = cudaSuccess;
  return cudaSuccess;
}
cudaError_t cudaDriverGetVersion(int* v) {
  if (!v) return fail(cudaErrorInvalidValue, "cudaDriverGetVersion: null pointer");
  *v = 12040;
  return cudaSuccess;
}
cudaError_t cudaRuntimeGetVersion(int* v) {
  if (!v) return fail(cudaErrorInvalidValue, "cudaRuntimeGetVersion: null pointer");
  *v = 12040;
  return cudaSuccess;
}
cudaError_t cudaDeviceSetLimit(cudaLimit, size_t) { return cudaSuccess; }
cudaError_t cudaDeviceGetLimit(size_t* value, cudaLimit) {
  if (!value) return fail(cudaErrorInvalidValue, "cudaDeviceGetLimit: null pointer");
  *value = 8 << 20;
  return cudaSuccess;
}
cudaError_t cudaSetDeviceFlags(unsigned) { return cudaSuccess; }
cudaError_t cudaGetDeviceFlags(unsigned* flags) {
  if (!flags) return fail(cudaErrorInvalidValue, "cudaGetDeviceFlags: null pointer");
  *flags = 0;
  return cudaSuccess;
}
cudaError_t cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
  if (leastPriority) *leastPriority = 0;
  if (greatestPriority) *greatestPriority = 0;
  return cudaSuccess;
}
cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int, int) {
  if (!canAccessPeer) return fail(cudaErrorInvalidValue, "cudaDeviceCanAccessPeer: null pointer");
  *canAccessPeer = 0;
  return cudaSuccess;
}
cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { return cudaSuccess; }
cudaError_t cudaDeviceSetCacheConfig(cudaFuncCache) { return cudaSuccess; }

// ---- memory ------------------------------------------------------------------

cudaError_t cudaMalloc(void** devPtr, size_t size) {
  return alloc_impl(devPtr, size, MemClass::Device, "cudaMalloc");
}
cudaError_t cudaMallocManaged(void** devPtr, size_t size, unsigned) {
  return alloc_impl(devPtr, size, MemClass::Managed, "cudaMallocManaged");
}
cudaError_t cudaMallocHost(void** ptr, size_t size) {
  return alloc_impl(ptr, size, MemClass::PinnedHost, "cudaMallocHost");
}
cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned) {
  return alloc_impl(ptr, size, MemClass::PinnedHost, "cudaHostAlloc");
}
cudaError_t cudaMallocAsync(void** devPtr, size_t size, cudaStream_t) {
  return alloc_impl(devPtr, size, MemClass::Device, "cudaMallocAsync");
}
cudaError_t cudaFree(void* p) { return free_impl(p, true, "cudaFree"); }
cudaError_t cudaFreeAsync(void* p, cudaStream_t) { return free_impl(p, true, "cudaFreeAsync"); }
cudaError_t cudaFreeHost(void* p) { return free_impl(p, false, "cudaFreeHost"); }

cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind) {
  ensure_init();
  return bounded_copy(dst, src, count, "cudaMemcpy");
}
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind,
                            cudaStream_t) {
  ensure_init();
  return bounded_copy(dst, src, count, "cudaMemcpyAsync");
}
cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
  ensure_init();
  if (count == 0) return cudaSuccess;
  if (!devPtr) return fail(cudaErrorInvalidValue, "cudaMemset: null pointer");
  Located d = locate(devPtr);
  if (d.found && d.offset + count > d.inf.size)
    return fail(cudaErrorInvalidValue, "cudaMemset: %zu bytes overflows allocation (%zu bytes)",
                count, d.inf.size);
  memset(devPtr, value, count);
  return cudaSuccess;
}
cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t) {
  return cudaMemset(devPtr, value, count);
}
cudaError_t cudaMemGetInfo(size_t* free_mem, size_t* total_mem) {
  ensure_init();
  if (!free_mem || !total_mem) return fail(cudaErrorInvalidValue, "cudaMemGetInfo: null pointer");
  auto& reg = mem_registry();
  std::lock_guard<std::mutex> lk(reg.m);
  *total_mem = virtual_total();
  *free_mem = *total_mem - reg.used;
  return cudaSuccess;
}
cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned) {
  if (!ptr) return fail(cudaErrorInvalidValue, "cudaHostRegister: null pointer");
  auto& reg = mem_registry();
  std::lock_guard<std::mutex> lk(reg.m);
  reg.map[(uintptr_t)ptr] = AllocInfo{size, MemClass::PinnedHost};
  return cudaSuccess;
}
cudaError_t cudaHostUnregister(void* ptr) {
  auto& reg = mem_registry();
  std::lock_guard<std::mutex> lk(reg.m);
  reg.map.erase((uintptr_t)ptr);
  return cudaSuccess;
}
cudaError_t cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned) {
  if (!pDevice || !pHost)
    return fail(cudaErrorInvalidValue, "cudaHostGetDevicePointer: null pointer");
  *pDevice = pHost;
  return cudaSuccess;
}
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* ptr) {
  if (!attributes) return fail(cudaErrorInvalidValue, "cudaPointerGetAttributes: null pointer");
  Located loc = locate(ptr);
  memset(attributes, 0, sizeof(*attributes));
  if (!loc.found) {
    attributes->type = cudaMemoryTypeUnregistered;
    attributes->hostPointer = const_cast<void*>(ptr);
  } else if (loc.inf.cls == MemClass::Device) {
    attributes->type = cudaMemoryTypeDevice;
    attributes->devicePointer = const_cast<void*>(ptr);
  } else if (loc.inf.cls == MemClass::Managed) {
    attributes->type = cudaMemoryTypeManaged;
    attributes->devicePointer = const_cast<void*>(ptr);
    attributes->hostPointer = const_cast<void*>(ptr);
  } else {
    attributes->type = cudaMemoryTypeHost;
    attributes->hostPointer = const_cast<void*>(ptr);
  }
  return cudaSuccess;
}

// ---- symbols -----------------------------------------------------------------

cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* src, size_t count, size_t offset,
                               cudaMemcpyKind) {
  ensure_init();
  if (!symbol || !src) return fail(cudaErrorInvalidValue, "cudaMemcpyToSymbol: null pointer");
  {
    auto& r = registry();
    std::lock_guard<std::mutex> lk(r.m);
    auto it = r.vars.find(symbol);
    if (it != r.vars.end() && offset + count > it->second.size)
      return fail(cudaErrorInvalidValue, "cudaMemcpyToSymbol: overflows symbol '%s' (%zu bytes)",
                  it->second.name.c_str(), it->second.size);
  }
  memcpy((char*)symbol + offset, src, count);
  return cudaSuccess;
}
cudaError_t cudaMemcpyFromSymbol(void* dst, const void* symbol, size_t count, size_t offset,
                                 cudaMemcpyKind) {
  ensure_init();
  if (!symbol || !dst) return fail(cudaErrorInvalidValue, "cudaMemcpyFromSymbol: null pointer");
  memcpy(dst, (const char*)symbol + offset, count);
  return cudaSuccess;
}
cudaError_t cudaGetSymbolAddress(void** devPtr, const void* symbol) {
  if (!devPtr) return fail(cudaErrorInvalidValue, "cudaGetSymbolAddress: null pointer");
  *devPtr = const_cast<void*>(symbol);
  return cudaSuccess;
}
cudaError_t cudaGetSymbolSize(size_t* size, const void* symbol) {
  if (!size) return fail(cudaErrorInvalidValue, "cudaGetSymbolSize: null pointer");
  auto& r = registry();
  std::lock_guard<std::mutex> lk(r.m);
  auto it = r.vars.find(symbol);
  if (it == r.vars.end())
    return fail(cudaErrorInvalidSymbol, "cudaGetSymbolSize: unknown symbol %p", symbol);
  *size = it->second.size;
  return cudaSuccess;
}

// ---- streams / events ----------------------------------------------------------

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned flags) {
  if (!pStream) return fail(cudaErrorInvalidValue, "cudaStreamCreateWithFlags: null pointer");
  *pStream = new CUstream_st{flags, 0};
  return cudaSuccess;
}
cudaError_t cudaStreamCreate(cudaStream_t* pStream) {
  return cudaStreamCreateWithFlags(pStream, 0);
}
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned flags, int priority) {
  cudaError_t e = cudaStreamCreateWithFlags(pStream, flags);
  if (e == cudaSuccess) (*pStream)->priority = priority;
  return e;
}
cudaError_t cudaStreamDestroy(cudaStream_t stream) {
  if (!stream || stream == (cudaStream_t)0x1 || stream == (cudaStream_t)0x2)
    return fail(cudaErrorInvalidResourceHandle, "cudaStreamDestroy: invalid stream");
  delete stream;
  return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamQuery(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* pCaptureStatus) {
  if (!pCaptureStatus)
    return fail(cudaErrorInvalidValue, "cudaStreamIsCapturing: null pointer");
  *pCaptureStatus = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned flags) {
  if (!event) return fail(cudaErrorInvalidValue, "cudaEventCreateWithFlags: null pointer");
  *event = new CUevent_st{{}, false, flags};
  return cudaSuccess;
}
cudaError_t cudaEventCreate(cudaEvent_t* event) { return cudaEventCreateWithFlags(event, 0); }
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t) {
  if (!event) return fail(cudaErrorInvalidResourceHandle, "cudaEventRecord: null event");
  event->tp = std::chrono::steady_clock::now();
  event->recorded = true;
  return cudaSuccess;
}
cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned) {
  return cudaEventRecord(event, stream);
}
cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  if (!event) return fail(cudaErrorInvalidResourceHandle, "cudaEventSynchronize: null event");
  return cudaSuccess;
}
cudaError_t cudaEventQuery(cudaEvent_t event) {
  if (!event) return fail(cudaErrorInvalidResourceHandle, "cudaEventQuery: null event");
  return cudaSuccess;
}
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
  if (!ms || !start || !end || !start->recorded || !end->recorded)
    return fail(cudaErrorInvalidResourceHandle, "cudaEventElapsedTime: event not recorded");
  *ms = std::chrono::duration<float, std::milli>(end->tp - start->tp).count();
  return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t event) {
  if (!event) return fail(cudaErrorInvalidResourceHandle, "cudaEventDestroy: null event");
  delete event;
  return cudaSuccess;
}

// ---- function attributes / occupancy -------------------------------------------

cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void* func) {
  if (!attr) return fail(cudaErrorInvalidValue, "cudaFuncGetAttributes: null pointer");
  memset(attr, 0, sizeof(*attr));
  attr->maxThreadsPerBlock = 1024;
  attr->numRegs = 32;
  attr->ptxVersion = 80;
  attr->binaryVersion = 80;
  attr->maxDynamicSharedSizeBytes = 48 * 1024;
  (void)func;
  return cudaSuccess;
}
cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { return cudaSuccess; }
cudaError_t cudaFuncSetCacheConfig(const void*, cudaFuncCache) { return cudaSuccess; }

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* numBlocks, const void*,
                                                                   int, size_t, unsigned) {
  if (!numBlocks)
    return fail(cudaErrorInvalidValue,
                "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags: null pointer");
  *numBlocks = 8;
  return cudaSuccess;
}
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, const void* func,
                                                          int blockSize, size_t dynamicSMemSize) {
  return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, func, blockSize,
                                                                dynamicSMemSize, 0);
}

// ---- deprecated-but-common shims ------------------------------------------------

cudaError_t cudaThreadSynchronize(void) { return cudaSuccess; }
cudaError_t cudaProfilerStart(void) { return cudaSuccess; }
cudaError_t cudaProfilerStop(void) { return cudaSuccess; }

}  // extern "C"
