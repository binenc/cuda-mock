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
**It will not accelerate AI inference or any GPU workload** — see
[Is this for me?](#is-this-for-me) for what it is and isn't good for.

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

## Is this for me?

**In one line:** cuda-mock lets you *write, run, and test CUDA code* on a machine
with no NVIDIA GPU. It is a **correctness** tool, not an accelerator.

### ❌ It will NOT speed up AI inference, training, or any GPU workload

This is the most common misunderstanding, so it's worth being blunt: running
your LLM, PyTorch training, or any compute job through cuda-mock would make it
**dramatically slower**, not faster.

The appliance executes kernels by *interpreting* PTX — walking one virtual GPU
instruction at a time on your CPU. A 30-billion-parameter LLM needs roughly
**60 billion floating-point operations per token**. A real GPU does that in
milliseconds; an interpreter would need hours. There is no path where this
helps inference.

**If you want to run a local LLM on a GPU-less machine**, use
[llama.cpp](https://github.com/ggml-org/llama.cpp) or
[Ollama](https://ollama.com) with a quantized GGUF model. They use
hand-optimized CPU (AVX/NEON) kernels — orders of magnitude faster than any
emulator. On 16 GB of RAM, a 30B model needs roughly Q3_K_M/Q4_K_S quantization
to fit alongside your context. That is the right tool for that job; cuda-mock
has nothing to add there.

### ✅ You *will* benefit if any of these describe you

**You write CUDA (or want to learn it) and don't have a GPU.**
Get the hard part right locally — indexing, `__syncthreads()`, shared-memory
tiling, reductions, atomics, race conditions — with real execution and real
numbers. Then rent a cloud GPU only for the performance run. Most of the work
happens before you ever need the hardware.

**An AI coding agent writes CUDA for you.**
This is the strongest fit if you already run a local LLM. Normally a model
emits a kernel and *nobody can check it* without a GPU — so bugs sail through.
With cuda-mock on the PATH, the agent loop becomes
`write → compile → run → compare results → fix`, which is a genuine feedback
signal instead of a guess. It also removes the failure mode where an agent hits
"no CUDA-capable device is detected" and either gives up or invents a
workaround.

**You need CI for a CUDA project.**
GitHub-hosted runners have no GPUs. This repo's own CI compiles with the real
`nvcc` and runs its whole kernel suite on standard x86_64 runners — the same
pattern works for your project.

**You teach or study GPU programming.**
A whole class can run real CUDA on laptops. `CUMOCK_STRICT=1` turns
out-of-bounds copies and wrong `cudaMemcpyKind` directions into hard errors —
catching mistakes a real GPU would silently tolerate.

**You have a CUDA binary and want to see what it does.**
Even a pre-built, statically-linked third-party binary runs, and
`CUMOCK_LAUNCH_LOG=file` records every kernel launch with its grid/block
geometry.

**You need to test paths your hardware can't reproduce.**
Pretend you have an H100, or eight GPUs, or only 64 MB of VRAM
(`CUMOCK_MEM_LIMIT=64M`) to exercise out-of-memory handling — in seconds,
without owning any of it.

### How fast is it, really?

Slow, by design — it optimizes for correctness, not speed. Expect kernels that
take *microseconds* on a real GPU to take *milliseconds to seconds* here. That
is fine for test suites and debugging (this repo's own 39-check appliance suite
finishes in about two minutes) and useless for production work.

One practical tip for the native runtime: grid-stride loops (fewer blocks, more
work per thread) run dramatically faster than huge grids of tiny blocks,
because each block boundary costs a real thread rendezvous. That also happens
to be good CUDA style.

### How much RAM do I need?

"Device" memory **is** your host RAM. Pages are allocated lazily, so a large
`cudaMalloc` costs nothing until the kernel touches it — but a kernel that
writes every byte really does use that much.

On a 16 GB laptop, cap it explicitly so a runaway allocation can't swap your
machine to a standstill:

```sh
export CUMOCK_MEM_LIMIT=2G   # cudaMalloc past this returns cudaErrorMemoryAllocation
export CUMOCK_DEVICE=a100    # what your code *believes* it is running on
```

Those two are independent on purpose: your program can think it has a 40 GB
A100 while you test the OOM path against a 2 GB ceiling.

### Will my PyTorch / TensorFlow code work?

No. Frameworks need far more surface than this project mocks (cuDNN, the full
cuBLAS/cuSOLVER API, memory pools, streams-per-thread semantics, and much
more). cuda-mock targets **your own CUDA C++ code** and the common math
libraries (cuBLAS, cuRAND, cuFFT, cuSPARSE). For PyTorch without a GPU, just
use its native CPU backend — it is well optimized and already built in.

### Are the results trustworthy?

Yes for correctness — that is the entire point. Kernels genuinely execute:
every thread runs, `__syncthreads()` is a real barrier, atomics are real atomic
operations, and the test suites verify numerical results against independent
references rather than just checking that calls return success.

What it does **not** reproduce: performance, warp-level timing races, and
cross-stream overlap bugs (streams are synchronous here). Anything the project
cannot execute correctly is refused loudly rather than approximated — a wrong
answer is worse than an honest error.

### Do I need Docker?

No. The native runtime needs only `clang++` or `g++` and `python3`, and it
executes kernels on your CPU. The Docker appliance is optional and adds
*toolchain fidelity*: the genuine NVIDIA `nvcc`, real PTX generation, real
compiler diagnostics, and the ability to run pre-built CUDA binaries.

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

Planned next, in order (details in [PROGRESS.md](PROGRESS.md)):

1. **Real-world validation** — build and run third-party open-source CUDA
   projects in the appliance and fix what breaks. Everything executed so far
   was written for this project; the next honest step is code we didn't write,
   ending in a compatibility table of real projects that pass.
2. **Thrust subset** — `device_vector`, `sort`, `reduce`, `transform`, scans.
   Currently the most likely blocker for compiling an existing project.
3. **Interpreter speed** — the ambitious one. Today it interprets one PTX
   instruction per CUDA thread. The plan: strip the hot loop, switch to
   threaded dispatch and closure compilation, then execute a **whole warp's 32
   lanes at once in SIMD** (AVX2/AVX-512/NEON) with a divergence mask — which
   is exactly how the real hardware thinks — and finally JIT hot kernels with
   Cranelift. Target: fast enough that a CPU-hosted GPU emulator stops feeling
   like one.

Later: cuDNN surface, cuFFT 2D/3D, async stream semantics, native Windows
(MSVC), and the moonshot — PTX → Metal, so kernels run on the Apple GPU.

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
