# cuda-mock (cumock)

[![CI](https://github.com/binenc/cuda-mock/actions/workflows/ci.yml/badge.svg)](https://github.com/binenc/cuda-mock/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Compile and run CUDA C++ on any machine with no GPU — a Mac, a Linux box, a
Windows PC. All you need is a C++ compiler or a container runtime, and enough
RAM to stand in for VRAM.**

cuda-mock gives GPU-less machines a full CUDA experience on two fronts:

- **Native runtime** — a mock `cuda_runtime.h` plus a tiny compiler driver:
  compiles CUDA sources with the system clang/gcc and **actually executes
  kernels on your CPU cores**, with a virtual GPU whose identity, VRAM budget,
  and error behavior you control. Includes `nvcc` and `nvidia-smi` shims so
  scripts and AI agents that probe for CUDA find a working environment instead
  of "command not found".
- **Docker appliance** — a container with the **genuine NVIDIA nvcc** plus
  ABI-compatible mock `libcudart.so.12` / `libcuda.so.1` / `libcublas.so.12` /
  `libcurand.so.10` / `libcufft.so.11` / `libcusparse.so.12`: real-toolchain compile fidelity, and a Rust PTX
  interpreter that **actually runs the kernels** on the CPU. Even a pre-built,
  fully statically-linked CUDA binary — one you have no source for — executes,
  via the reverse-engineered driver dark-API (see "Statically linked cudart").

It is a *testing appliance*, not a performance simulator: correctness,
API-semantics, and error paths run for real; speed does not pretend to.

## Where it runs

| Platform | Native runtime (`bin/cumock`) | Appliance (container) |
|---|---|---|
| macOS (Apple Silicon / Intel) | ✅ clang (verified) | ✅ via podman/Docker (verified arm64) |
| Linux x86_64 / arm64 | ✅ gcc 12+ or clang (verified gcc 13) | ✅ (arm64: full suite; amd64: interpreter/cudart/cuBLAS verified under emulation — `make appliance-amd64` from arm64 hosts) |
| Windows | via WSL2 (native) | ✅ Docker Desktop |

Nothing in the code is architecture-specific: the interpreter is portable
Rust, the shims are portable C++ (with software fp16 and bit-reverse fallbacks
for older toolchains), and the driver auto-detects clang++/g++. `make
test-linux` runs the native suite in a Linux container from any host.
"Device" memory is host RAM: set `CUMOCK_MEM_LIMIT` at or below your real RAM
if kernels touch every byte (untouched pages cost nothing).

```
$ bin/cumock run examples/saxpy.cu
[cumock] mock CUDA runtime — device 0: NVIDIA A100-SXM4-40GB (virtual, compute 8.0, 40960 MB) — kernels execute on host CPU (18 threads)
device 0        : NVIDIA A100-SXM4-40GB
compute         : 8.0, 108 SMs
saxpy<<<1024, 256>>>: 262144 elements in 702.68 ms (CPU-emulated)
max abs error   : 0
PASS
```

## Quickstart

```sh
# no install step — clang++ and python3 are the only dependencies
git clone https://github.com/binenc/cuda-mock && cd cuda-mock
make test                     # build & run the full suite (21 tests)
make example                  # the saxpy demo above

bin/cumock build my_kernels.cu -o my_app     # nvcc-style build
bin/cumock run my_kernels.cu -- arg1 arg2    # build + run in one step
```

Unmodified CUDA source works: `__global__` kernels, `<<<grid, block, shmem,
stream>>>` launches, `threadIdx`/`blockIdx`/`blockDim`/`gridDim`, static and
`extern __shared__` memory, `__syncthreads()` (+`_count/_and/_or`), atomics,
**warp primitives** (`__shfl_sync/up/down/xor`, `__ballot_sync`,
`__any/all_sync`, `__activemask`, `__syncwarp` — real rendezvous among the
warp's threads, partial warps handled), template kernels (explicit *and*
deduced), `__constant__` symbols, half precision (`cuda_fp16.h`: `__half`,
`__half2` — hardware fp16 on Apple Silicon), pitched 2D memory
(`cudaMallocPitch`/`cudaMemcpy2D`/`cudaMemset2D`), `printf` from kernels.

## nvcc and nvidia-smi shims (no more "CUDA not found")

Add `bin/` to `PATH` and the usual environment probes just work:

```sh
export PATH="$PWD/bin:$PATH"
nvcc -O2 -arch=sm_80 kernels.cu -o app   # GPU codegen flags accepted & ignored
nvidia-smi                                # standard table for the virtual GPU
nvidia-smi -L
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
```

The `nvcc` shim maps common flags to `cumock build` (stdout mimics the real
`--version` banner; a `[cumock]` note goes to stderr). The `nvidia-smi` shim
renders the standard table for the configured `CUMOCK_DEVICE`.

## The Docker appliance (real nvcc, mock driver)

For compile fidelity that clang can't give you (real PTX generation, real nvcc
diagnostics, `-rdc`, toolkit headers), build the appliance — it works on Apple
Silicon because NVIDIA ships nvcc for Linux-on-ARM:

```sh
make appliance        # docker/podman build (multi-GB base image)
make appliance-test   # run its in-container test suite

# compile & run your project with the genuine nvcc, no GPU:
docker run --rm -v "$PWD":/src -w /src cuda-mock-appliance \
  bash -c "nvcc kernels.cu -o app && ./app"
```

Inside the container:

- `nvcc` is the **real NVIDIA compiler** (a thin wrapper adds
  `-cudart shared --no-compress`).
- **Kernels execute.** A Rust PTX interpreter ([appliance/ptxrt](appliance/ptxrt))
  is linked into the mock `libcudart.so.12`: `cudaLaunchKernel` extracts the
  PTX from the binary's fatbinary (LZ4-compressed stock-nvcc fatbins are
  decompressed by a built-in pure-Rust LZ4 decoder — no wrapper flags needed)
  and interprets every CUDA thread on the host CPU, blocks parallelized
  across cores, atomics real. `__syncthreads`, `__shared__` memory (static and
  dynamic), `__constant__`/`__device__` symbols, **warp collectives**
  (`__shfl_*_sync`, `__ballot_sync`, `__any/all_sync`, `__activemask`), and
  per-thread local memory all work — reductions, tiled kernels, and
  warp-shuffle algorithms run and are numerically verified in the suite.
- **cuBLAS, cuRAND, cuFFT, and cuSPARSE work on both fronts**: natively via header-only
  [cublas_v2.h](include/cublas_v2.h) / [curand.h](include/curand.h) /
  [cufft.h](include/cufft.h) / [cusparse.h](include/cusparse.h), and in the appliance via mock `libcublas.so.12` /
  `libcurand.so.10` / `libcufft.so.11` / `libcusparse.so.12` (compiled against
  NVIDIA's real headers, matching ABIs). cuBLAS: S/D gemm (+ strided- and pointer-batched), gemmEx,
  gemv, geam, ger, syrk, trsm, axpy, dot, scal, nrm2, asum, copy. cuRAND: host
  generators (uniform/normal/lognormal, float/double/int) + device API
  (`curand_init`/`curand_uniform`/`curand_normal`). cuFFT: 1D C2C/Z2Z/R2C/C2R,
  batched (radix-2 FFT + exact DFT fallback). cuSPARSE: generic API — CSR
  SpMV (normal/transpose) and SpMM. All deterministic and verified against
  references.
- **Cooperative groups**: [cooperative_groups.h](include/cooperative_groups.h)
  — `thread_block`, warp tiles (`tiled_partition`), `sync`/`shfl`/`reduce`.
- **Device-function calls execute** too: each thread carries a stack of call
  frames (registers/params/locals per frame), so `__noinline__` functions,
  loops inside callees, and recursion all run. `match.sync` and `redux.sync`
  are implemented as warp rendezvous. The **driver API executes as well** —
  `cuModuleLoadData` accepts PTX text or fatbinaries, `cuModuleGetGlobal`
  returns real storage, and `cuLaunchKernel` runs kernels through the same
  interpreter. `CUMOCK_PTX=0` reverts to record-only; `CUMOCK_LAUNCH_LOG=<file>`
  logs every launch with its geometry and status.
- The mock `libcudart.so.12` is compiled against NVIDIA's own headers so every
  struct/enum matches the real ABI, and carries the real lib's symbol-version
  node. Allocations, copies, symbols, streams, and events all behave.
- A stub `libcuda.so.1` **executes** driver-API programs: `cuInit`, device
  enumeration/attributes, memory, `cuModuleLoadData`/`cuLibraryLoadData`,
  `cuLaunchKernel`/`cuLaunchKernelEx` (the CUDA 12 library API included) all run
  through the same interpreter.
- The same `CUMOCK_*` env vars and the `nvidia-smi` shim work here too.

### Statically linked cudart (yes, even those run)

nvcc's *default* is to link cudart statically. A statically-linked binary
reaches the driver through NVIDIA's **undocumented internal export tables**
(`cuGetExportTable`), not the public `cuda*` API. cuda-mock implements those
tables, so **even a pre-built, fully static third-party binary — one you have
no source for — executes on the mock**:

```sh
# real nvcc, statically linked cudart, no cuda-mock involvement at build time
nvcc -cudart static kernels.cu -o app     # `ldd app` shows zero cudart libs
docker run --rm -v "$PWD":/w -w /w cuda-mock-appliance ./app   # …runs anyway
```

The driver stub answers the dark-API tables cudart demands at init
(`cudart_interface`, `context-local-storage`, tools/callback hooks,
ctx-create-bypass), routes `get_module_from_cubin` through the interpreter's
fatbin parser, and — the hard part — reproduces NVIDIA's **anti-tamper
integrity-check hash** so cudart trusts the mock driver. The table layouts and
that hash come from the [ZLUDA](https://github.com/vosen/ZLUDA) project's
reverse engineering; the hash is ported byte-for-byte and verified against
ZLUDA's own test vectors. Compressed fatbins are handled too.

(Binaries built with the appliance's own `nvcc` take a simpler path: the
wrapper forces `-cudart shared` so they bind the mock `libcudart.so.12`
directly. Both routes execute.)

## The virtual GPU

| Env var | Effect |
|---|---|
| `CUMOCK_DEVICE=a100\|a100-80\|h100\|rtx4090\|rtx3090\|v100\|t4` | pick the reported GPU (name, SMs, compute capability, VRAM, clocks) |
| `CUMOCK_MEM_LIMIT=512M` | shrink virtual VRAM — makes `cudaErrorMemoryAllocation` paths testable |
| `CUMOCK_DEVICE_COUNT=N` | report N identical devices |
| `CUMOCK_STRICT=1` | sanitizer mode: any warning/error aborts the process |
| `CUMOCK_VERBOSE=1` | log every allocation, copy, and launch |
| `CUMOCK_QUIET=1` | suppress the banner and warnings |

Allocation tracking gives you checks a real GPU can't: copies that overflow a
`cudaMalloc` allocation are hard errors (the copy is skipped), and
direction/kind mismatches (`cudaMemcpyDeviceToHost` from host memory, …) warn —
or abort under `CUMOCK_STRICT=1`.

## Execution model

- A launch runs **synchronously**; blocks execute one at a time.
- The threads of a block run **concurrently as a team of OS threads**, so
  `__syncthreads()` is a real barrier — barrier-dependent algorithms
  (tree reductions, tiling) behave correctly, and a thread that returns early
  counts as "arrived" (Volta+ semantics), so guarded early-exit kernels don't
  deadlock.
- `__shared__` maps to function-local `static` storage: correct per-block
  sharing because blocks are serialized.
- Streams are inert handles (everything is in-order); events record wall-clock
  time so `cudaEventElapsedTime` works.

Because each block barrier is an OS-level rendezvous, huge grids of tiny
blocks are slow. Grid-stride loops (fewer blocks, more work per thread) run
dramatically faster and are good CUDA style anyway.

## How the driver works

clang cannot parse `kernel<<<grid, block>>>(args)`, so `bin/cumock`:

1. preprocesses the `.cu` with `clang -E`, force-including cumock's
   `cuda_runtime.h` (this is where `__global__`, `__shared__`, etc. expand),
2. rewrites each launch into
   `::cumock::make_launcher((grid), (block), (shmem), (stream), λ)(args)` and
   each `extern __shared__ T name[]` into a pointer to the launch's dynamic
   shared buffer,
3. compiles the result as ordinary C++17.

Line markers survive preprocessing, so compiler errors still point at your
original source. `.cpp`/`.cc` files on the command line skip the rewrite and
just get `-I include/`; other flags pass through to clang.

## Not supported (yet)

- **Libraries**: cuDNN, Thrust, CUB, texture objects.
  (cuBLAS + cuRAND + cuFFT + cuSPARSE + cooperative groups ARE supported on both fronts; the
  driver API `cuXxx` executes in the appliance.)
- `__CUDA_ARCH__` is intentionally undefined: `#if __CUDA_ARCH__` blocks take
  their host/fallback branch.
- Async is simulated as in-order synchronous execution — overlap bugs and race
  conditions between streams will not reproduce.
- Warp note: threads run concurrently rather than in lockstep, so
  `__activemask()` reflects the lanes still alive *at call time* — read it
  before the warp's first rendezvous for deterministic results, exactly as
  well-written CUDA already does. A shuffle from a nonexistent lane returns
  the caller's own value (matching Volta+ hardware).

## Roadmap

- cuDNN surface; a Thrust subset; cuFFT 2D/3D.
- Interpreter perf (interned dispatch in the hot loop).
- The moonshot: PTX → Metal, so kernels run on the Apple GPU.

Licensed [MIT](LICENSE); portions derived from ZLUDA — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Phase status, decision log,
and next steps live in [PROGRESS.md](PROGRESS.md).

## Layout

```
bin/cumock             the compiler driver (python, no deps)
bin/nvcc               nvcc-compatible shim over cumock build
bin/nvidia-smi         nvidia-smi shim for the virtual GPU
include/               mock cuda_runtime.h + cumock/* implementation headers
tests/run_tests.sh     native 21-test suite (make test)
examples/saxpy.cu      demo (make example)
appliance/             Dockerfile, mock libcudart/libcuda, in-container tests
appliance/ptxrt/       Rust PTX interpreter (executes nvcc-compiled kernels)
```

---

Made by **BinEnc**. MIT licensed — see [LICENSE](LICENSE), [AUTHORS](AUTHORS),
and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
