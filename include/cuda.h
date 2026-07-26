// cuda.h — cumock shim. The CUDA driver API is not implemented; this exists so
// sources including <cuda.h> for runtime types still compile.
#pragma once
#include "cuda_runtime.h"
