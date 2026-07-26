/* ptxrt.h — C interface to the Rust PTX interpreter (appliance/ptxrt). */
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PtxModule PtxModule;

/* blob: fatbinary container or __fatBinC_Wrapper_t. NULL on failure (err filled). */
PtxModule* ptxrt_module_from_fatbin(const void* blob, char* err, size_t errlen);
PtxModule* ptxrt_module_from_ptx(const char* text, char* err, size_t errlen);
void ptxrt_module_free(PtxModule* m);

/* Module-scope .global/.const variable enumeration (for cuModuleGetGlobal
   and symbol tables). name points into module-owned storage. */
size_t ptxrt_module_num_globals(PtxModule* m);
int ptxrt_module_global(PtxModule* m, size_t i, const char** name,
                        unsigned long long* size);

enum {
  PTXRT_OK = 0,
  PTXRT_KERNEL_NOT_FOUND = 1,
  PTXRT_UNSUPPORTED = 2,
  PTXRT_ERROR = 3,
};

/* args as in cudaLaunchKernel: one pointer per kernel parameter value.
   sym_names/sym_addrs (length nsyms) map module-scope __constant__/__device__
   symbol names to their host shadow addresses. */
int ptxrt_launch(PtxModule* m, const char* kernel_name,
                 unsigned gx, unsigned gy, unsigned gz,
                 unsigned bx, unsigned by, unsigned bz,
                 unsigned shmem,
                 const void* const* args,
                 const char* const* sym_names, const unsigned long long* sym_addrs,
                 size_t nsyms,
                 char* err, size_t errlen);

#ifdef __cplusplus
}
#endif
