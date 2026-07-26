# cuda-mock — Progress

**Mission:** any machine — and the AI agents working on it — gets a full CUDA
experience without an NVIDIA GPU: no `nvcc: command not found`, no "no
CUDA-capable device is detected", ever. Kernels actually run; results are real.

_Last updated: 2026-07-16_

## Status at a glance

| Phase | Deliverable | Status | Tests |
|---|---|---|---|
| 1 | Native mock runtime — CUDA C++ compiles with clang, kernels **execute on CPU** | ✅ Done (2026-07-12) | part of 15/15 (`make test`) |
| 1.5 | `nvcc` + `nvidia-smi` shims on PATH — environment probes always succeed | ✅ Done (2026-07-13) | verified manually |
| 2 | Docker appliance — **genuine NVIDIA nvcc** + ABI-compatible mock `libcudart.so.12` / `libcuda.so.1` | ✅ Done (2026-07-13) | 13/13 pass (`make appliance-test`) |
| 3 | Warp primitives + fp16 + pitched 2D memory (caveat cleanup, no Rust needed) | ✅ Done (2026-07-14) | 15/15 pass (`make test`) |
| 4 | **PTX interpreter (Rust)** — appliance kernels *execute* on the host CPU | ✅ MVP (2026-07-14) | 4/4 crate + 15/15 container |
| 4.1 | Interpreter: `bar.sync` + shared memory + `__constant__`/`__device__` symbols | ✅ Done (2026-07-15) | 8/8 crate + 17/17 container |
| 4.2 | Interpreter: warp collectives (shfl/vote/activemask), local memory, **LZ4 fatbins** (stock nvcc works, no wrapper needed) | ✅ Done (2026-07-15) | 11/11 crate |
| 3.5 | **cuBLAS**: native `cublas_v2.h` + appliance `libcublas.so.12` (gemm/gemv/axpy/dot/scal/nrm2/strided-batched, S+D) | ✅ Done (2026-07-15) | 16/16 native + 23/23 container |
| 4.3 | **No fallbacks**: device-function calls (frame stacks), match/redux.sync, driver-API execution (cuModuleLoadData/cuLaunchKernel) | ✅ Done (2026-07-16) | 13/13 crate + 25/25 container |
| P | **Portability — "any PC, no GPU"**: gcc/clang, x86_64/arm64, macOS/Linux/Windows-via-container | ✅ Done (2026-07-16) | Linux gcc 13: 16/16; amd64: see decision log |
| 4.4 | **Static cudart**: Layer-1 wrapper forces shared; driver stub gains CUDA 12 library API | ✅ Done (2026-07-16) | part of 28/28 |
| 4.5 | **Dark-ABI cracked**: implement cuGetExportTable tables + port NVIDIA's integrity-check hash → arbitrary pre-built fully-static binaries EXECUTE | ✅ Done (2026-07-16) | part of 33/33 |
| 3.6 | **Library breadth**: cuRAND (host + device), wider cuBLAS (geam/ger/syrk/trsm/gemmBatched/gemmEx), cooperative groups; + LICENSE/THIRD_PARTY_NOTICES | ✅ Done (2026-07-16) | native 19/19, container 33/33 |
| 3.7 | **cuFFT** (1D C2C/Z2Z/R2C/C2R, batched) both fronts; **GitHub Actions CI**; published to github.com/binenc/cuda-mock | ✅ Done (2026-07-16) | native 20/20, container 36/36 |
| 3.8 | **cuSPARSE** generic API (CSR SpMV N/T, SpMM) both fronts — completes the math-library set | ✅ Done (2026-07-16) | native 21/21, container 39/39 |
| 6 | **Real-world validation** — build & run third-party open-source CUDA projects, fix what breaks | 📋 Planned | — |
| 7 | **Thrust subset** — device_vector/host_vector, sort, reduce, transform, fill, sequence | 📋 Planned | — |
| 8 | **Interpreter speed** — warp-SIMD execution + JIT; the "nobody expects this to be fast" target | 📋 Planned | — |
| 5 | Moonshot: PTX → Metal (kernels on the Apple GPU) | 💭 Idea | — |

## What works today

### Native (macOS, no container)
- `bin/cumock build/run` — compiles unmodified `.cu` source with system clang;
  `<<<grid, block, shmem, stream>>>` launches are rewritten source-to-source.
- Kernels really run: blocks execute serially, block threads run as an OS
  thread team with true `__syncthreads()` barriers (Volta-style
  "exited threads count as arrived" — guarded early-exit kernels don't deadlock).
- **Warp primitives** (new in Phase 3): `__shfl_sync/up/down/xor`,
  `__ballot_sync`, `__any/all_sync`, `__activemask`, real `__syncwarp`, and
  `__syncthreads_count/and/or`. Implemented as mask-keyed rendezvous among the
  warp's OS threads (no fibers needed); partial warps and early-exited lanes
  are excused; shuffles from nonexistent lanes return the caller's value,
  matching Volta+ hardware.
- **Half precision** (new): `cuda_fp16.h` with `__half`/`__half2`, conversions,
  arithmetic, comparisons — hardware fp16 via `_Float16` on Apple Silicon.
- **Pitched 2D memory** (new): `cudaMallocPitch`, `cudaMemcpy2D(-Async)`,
  `cudaMemset2D(-Async)`, with the same bounds enforcement as 1D copies.
- Static + `extern __shared__` memory, atomics under real contention, template
  kernels (explicit *and* deduced), `__constant__` symbols, streams/events,
  2D/3D grids, grid-stride loops.
- Virtual GPU: `CUMOCK_DEVICE=a100|a100-80|h100|rtx4090|rtx3090|v100|t4`,
  `CUMOCK_MEM_LIMIT` (testable OOM), `CUMOCK_DEVICE_COUNT`.
- Sanitizer behaviors real GPUs can't give: copy bounds enforced against
  tracked allocations, direction-mismatch warnings, `CUMOCK_STRICT=1` aborts.
- `bin/nvcc` (accepts/ignores GPU codegen flags, forwards the rest) and
  `bin/nvidia-smi` (table, `-L`, `--query-gpu` CSV) — put `bin/` on PATH.

### Appliance (`make appliance`, linux/arm64 via podman/docker)
- Base `nvidia/cuda:12.4.1-devel-ubuntu22.04` → **real nvcc**, real headers,
  real PTX generation; wrapper forces `-cudart shared --no-compress`.
- **Kernels EXECUTE** (new in Phase 4): a Rust PTX interpreter
  (`appliance/ptxrt`, no external crates) is linked into the mock
  `libcudart.so.12`. `cudaLaunchKernel` extracts the PTX from the registered
  fatbinary, packs the args per the PTX `.param` declarations, and interprets
  every CUDA thread — blocks parallelized across CPU cores, atomics via real
  atomic instructions. vectorAdd over 100k elements: ~2 ms, numerically
  verified in the test suite.
- Interpreter coverage: arithmetic/logic/shifts (s/u/f 32/64), branches +
  predicates (incl. combined setp), mad/fma/mul.wide, selp, cvt with rounding
  modes, sqrt/rsqrt/ex2/lg2/sin/cos, global loads/stores (incl. v2/v4),
  atom/red (add/min/max/exch/cas). **Phase 4.1 adds `bar.sync`
  (__syncthreads), `__shared__` memory (static + dynamic/extern), and
  module-scope `__constant__`/`__device__` symbols** — so tree reductions and
  tiled kernels execute. Cooperative block scheduling: a block's threads run
  on one OS thread, each until it parks at a barrier or returns; the block
  advances past the barrier once every live thread arrives (Volta semantics).
  Blocks still parallelize across cores. `cudaMemcpyToSymbol` data is read via
  a launch-time symbol table (name→host shadow address).
- **Phase 4.2 adds warp collectives, local memory, and LZ4.** Warp shuffles
  (`shfl.sync` up/down/bfly/idx with dual `d|p` destinations and the
  clamp/segmask `c` encoding), votes (`ballot`/`any`/`all`/`uni`), and
  `activemask` resolve as warp-granular rendezvous in the cooperative
  scheduler (Volta semantics for exited lanes). Stack arrays / spills get a
  per-thread `.local` depot. A pure-Rust LZ4 block decompressor reads
  stock-nvcc compressed fatbins — binaries built WITHOUT the wrapper's
  `--no-compress` execute too.
- **cuBLAS (Phase 3.5)**: one math core (`include/cumock/blas_core.h`) feeds
  both fronts — the native header-only `include/cublas_v2.h` and the
  appliance's `libcublas.so.12` (compiled against NVIDIA's real header, so
  the `_v2` ABI symbols match). Covers create/destroy/stream/pointer-mode/
  math-mode, S/D gemm (+strided-batched), gemv, axpy, dot, scal, nrm2, asum,
  copy, Set/GetVector/Matrix. Column-major with BLAS beta==0 semantics.
- **No fallbacks left (Phase 4.3)**: device functions execute via per-thread
  call-frame stacks (own registers/params/locals per frame; recursion and
  barriers inside callees work; PTX call ABI: scoped `.param` scratch +
  `st.param`/`ld.param` marshalling + `func_retval0`). `match.sync` and
  `redux.sync` resolve as warp rendezvous. The **driver API executes**:
  `cuModuleLoadData` takes PTX text or fatbins, module globals get real
  storage (`cuModuleGetGlobal`), `cuLaunchKernel` runs the interpreter.
  `CUMOCK_PTX=0` reverts everything to record-only.
- Mock `libcudart.so.12` compiled in-container against NVIDIA's headers
  (~50 runtime entry points + the nvcc fatbinary-registration ABI), with the
  real lib's `libcudart.so.12` symbol-version node (no loader warnings).
- Stub `libcuda.so.1` for raw driver-API probes: `cuInit`, device
  enumeration/attributes, contexts, memory, module load, `cuGetProcAddress`.
- NGC entrypoint's "NVIDIA Driver was not detected" banner removed.
- Same `CUMOCK_*` env vars and the `nvidia-smi` shim inside the container.

## Remaining limitations
- Native: no cuBLAS/cuDNN/Thrust/CUB/cooperative-groups/textures (→ Phase 3.5).
  `__CUDA_ARCH__` undefined (host branches taken — inherent to single-pass
  compilation). Streams synchronous — cross-stream races won't reproduce.
  `__activemask()` reflects lanes alive at call time (read before the warp's
  first rendezvous for determinism).
- Appliance interpreter: only device-function calls (`call`) and
  `match/redux.sync` still fall back to record-only. Statically linked cudart
  binaries unsupported (`cuGetExportTable` dark API); link `-cudart shared`
  (the wrapper does).
- cuBLAS subset is the workhorse tier (gemm/gemv/L1); no cuDNN, cuFFT,
  cuSPARSE, Thrust/CUB. PyTorch itself needs far more surface than this.
- (Pre-built third-party statically-linked binaries now EXECUTE — Phase 4.5,
  the dark-ABI export tables + integrity-hash port. No remaining static wall.)

## Decision log
- **2026-07-12** — Phased plan chosen: native runtime first, appliance second.
- **2026-07-12** — `__shared__ → static` + serialized blocks: correct sharing
  without cross-block races; perf traded for correctness (it's a test tool).
- **2026-07-13** — Product goal sharpened: *no tool or LLM agent may ever see a
  "CUDA not found" error* → added nvcc/nvidia-smi shims on both fronts; shim
  stdout stays parseable-real, `[cumock]` notes go to stderr only.
- **2026-07-13** — **Rust: not needed for Phases 1–2.** Phase 1 must be C++
  (it *is* the header the user's code compiles against); Phase 2 is C ABI work
  where compiling against NVIDIA's real headers gives exact struct layouts for
  free. Rust becomes attractive for the Phase 4 PTX interpreter (ZLUDA precedent).
- **2026-07-13** — Silently-wrong is worse than loudly-absent: unsupported
  intrinsics abort at runtime instead of returning garbage.
- **2026-07-13** — Container runtime on this machine is **podman** (no Docker);
  Makefile auto-detects.
- **2026-07-14** — **Warp ops did not need fibers or Rust.** Because block
  threads already run truly concurrently, warp intrinsics are implementable as
  mask-keyed two-phase rendezvous (deposit → collect → depart) with exited
  lanes excused. Fibers demoted to a pure performance optimization.
- **2026-07-14** — fp16 via clang's `_Float16` (hardware on Apple Silicon);
  storage layout matches real `__half` (u16 field).
- **2026-07-14** — **Phase 4 written in Rust as planned** (`appliance/ptxrt`,
  zero external crates): parsing untrusted-ish binary/text formats is where
  Rust earns its seat. Fatbin entry layout reverse-engineered empirically
  (kind u16@0, header_size u32@+4, payload u64@+8, flags u32@+0x28,
  bit 0x2000 = LZ4). `nvcc --no-compress` keeps PTX plaintext — the wrapper
  adds it, sidestepping LZ4 entirely.
- **2026-07-14** — Interpreter refuses what it can't run (fallback to
  record-only + one loud warning) rather than approximating: same
  "silently-wrong is worse than loudly-absent" rule as the warp stubs had.
- **2026-07-14** — podman VM networking flaked ("connection refused" pulling
  from docker.io that later succeeded); on pull failures, retry `podman pull`
  directly before changing anything.
- **2026-07-15** — Phase 4.1 stayed pure Rust; **Zig was declined** — the
  interpreter is already Rust and extending it (not adding a language) is the
  value. Zig would only earn a place for a from-scratch libc-free static build,
  which is cosmetic next to kernel coverage.
- **2026-07-15** — `bar.sync` via cooperative scheduling, NOT OS-thread-per-
  CUDA-thread: keep every thread's register state alive, run each to its next
  barrier/return, release when all live threads arrive. Recon confirmed shared
  addresses are 32-bit window offsets (`mov %r, sharedvar` → offset;
  ld/st.shared resolve against the per-block buffer) while `__constant__` uses
  real 64-bit host addresses (`mov %rd, coef`) — so shared and const need
  different resolution, wired via a launch-time symbol table.
- **2026-07-15** — Warp collectives park AT the instruction and resolve as
  groups keyed by (warp, pc) once every live lane named in the mask arrives;
  no value copies needed — the resolver reads deposited values straight from
  each parked thread's register file. `__activemask` is emitted by nvcc as
  inline asm and needs no rendezvous (snapshot of live lanes).
- **2026-07-15** — LZ4 block decompression hand-rolled (~60 lines, no crates):
  compressed size at entry+0x10, uncompressed at +0x38, payload is a raw LZ4
  block. Verified against genuine nvcc-compressed fatbins; stock nvcc
  binaries (no wrapper) now execute.
- **2026-07-15** — cuBLAS math lives once in `include/cumock/blas_core.h`,
  consumed by both the native header shim and the appliance .so — two ABIs,
  one implementation of the actual arithmetic.
- **2026-07-16** — Portability audit found exactly three real bugs for
  "any PC": clang-only `__builtin_bitreverse`, `_Float16` on older gcc, and
  the driver hardcoding clang++ without `-pthread`. All fixed with fallbacks;
  native suite verified 16/16 on Linux with gcc 13 in a container.
- **2026-07-16** — x86_64 **rustc and nvcc's cicc both segfault under
  qemu-user** (known qemu limitation with large binaries — an emulator bug,
  not ours), so amd64 appliance images from arm64 hosts use
  `Dockerfile.prebuilt` + a cross-compiled staticlib (`make appliance-amd64`;
  staticlibs need no cross-linker). On a real x86_64 host the normal
  Dockerfile works as-is and nvcc runs natively (x86_64 Linux is CUDA's
  primary platform).
- **2026-07-16** — **x86_64 verified under emulation** for every component we
  own: the amd64 image built (g++ under qemu), and inside it the full
  driver-API test passed — `cuModuleLoadData` + `cuLaunchKernel` executed a
  kernel through the x86_64-compiled Rust interpreter with numerically
  verified results — plus mock cudart device/memory APIs and cuBLAS
  gemm/axpy/dot (g++-compiled, kernel-free paths). Only nvcc-dependent suite
  entries are untestable under qemu.
- **2026-07-16** — Device-function calls needed no new tech (user asked about
  Zig again): frame stacks in the existing Rust interpreter. Call frames also
  made recursion and per-frame locals correct by construction.
- **2026-07-16 — static-cudart reverse engineering (the last "fallback").**
  Empirically traced a real `-cudart static` binary against the mock driver:
  * CUDA 12's static cudart resolves the ENTIRE driver by name via
    `cuGetProcAddress` (versioned) — `cuGetExportTable` is NOT the primary
    mechanism (it's for two specific tables).
  * With entry points missing it aborts init with `cudaErrorCallRequiresNewerDriver`
    (36) before any call. Routing unknowns to a benign stub (resolve to
    non-null) gets it past the init gate.
  * It then calls `cuGetExportTable` for exactly two undocumented tables:
    `6bd5fb6c-5bf4-e74a-8987-d93912fd9df9` (cudart_interface) and
    `a094798c-2e74-2e74-93f2-0800200c0a66` (context-local-storage). Handing back
    a trampoline table, cudart calls **slot 2** of each; a no-op success leaves
    out-params garbage → segfault, and even after a version write it fails with
    `cudaErrorInsufficientDriver` (35) — the tables' slot ABIs must be truly
    implemented (ZLUDA territory), version-specific and undocumented.
  * **Decision:** do NOT guess the dark-ABI slots in shipped code — a wrong
    out-param write silently corrupts results, violating the project's core
    rule (loudly-absent > silently-wrong). Ship: (1) Layer-1 wrapper forces
    shared so every appliance build runs even when it asks for static; (2) the
    driver stub gained the real CUDA 12 library API (cuLibraryLoadData/
    cuKernelGetFunction/cuLaunchKernelEx/cuModuleGetLoadingMode) which DO
    execute; (3) pre-built static binaries detect the `6bd5fb6c` request and
    fail clean+loud with relink guidance. The RE map above is the recipe for
    Phase 4.5 if ever wanted.
- **2026-07-16** — Research workflow for the dark ABI mostly failed (session
  limit + safety-classifier blocks on subagents); empirical container tracing
  was the reliable path and delivered the exact UUIDs and call sequence.
- **2026-07-16 — PHASE 4.5: the static wall CRACKED.** Rather than guess the
  dark-ABI slots, fetched ZLUDA's reverse-engineered definitions
  (github.com/vosen/ZLUDA, dark_api/src/lib.rs) — the missing "deep in the net"
  piece — and implemented `cuGetExportTable` for real:
  * Tables cudart 12.4 demands at init (traced empirically): CUDART_INTERFACE
    (6bd5fb6c), TOOLS_RUNTIME_CALLBACK_HOOKS (a094798c), TOOLS_TLS (42d85a81),
    CONTEXT_LOCAL_STORAGE (c693336e), CONTEXT_CHECKS (263e8860), INTEGRITY_CHECK
    (d4082055), CTX_CREATE_BYPASS (0ca50b8c). Each is a `[size, fn-ptrs...]`
    vtable; slot indices matched my earlier empirical "SLOT n" trace exactly.
  * `CUDART_INTERFACE.get_module_from_cubin` (slot 1) routes the fatbin wrapper
    straight into the interpreter's parser → modules load through ptxrt; cudart
    then launches via the public cuLaunchKernel we already had.
  * The real gate is `INTEGRITY_CHECK.integrity_check` (slot 1) — NVIDIA's
    anti-tamper hash. For version%10 in {0,1} it's a fixed constant; otherwise
    a full multi-pass custom hash over driver_version, getpid, pthread_self
    (as u32), the export-table addresses, and per-device UUID/PCI. cudart
    recomputes and compares it. Ported byte-for-byte from ZLUDA and VERIFIED
    against ZLUDA's unit-test vectors (single_pass, pass2) before integrating.
    It matches because every input is observed identically by both sides (same
    process/thread, our table pointers, our virtual device's zero UUID/PCI).
  * RESULT: a real nvcc `-cudart static` binary with ZERO cudart libs (and even
    an LZ4-compressed fatbin) executes on the mock with numerically-verified
    results. The "never silently wrong" rule is intact — this is an exact ABI
    implementation, not a guess (the integrity hash is deterministic and
    test-vector-verified; if it were wrong cudart would reject it outright).
  * Recon technique that worked: per-slot template trampolines logging index +
    args, driven by CUMOCK_TRACE_EXPORT, to identify which slots cudart calls.

## Licensing
- MIT ([LICENSE](LICENSE)). The dark-API export-table layouts and the ported
  integrity-check hash in `appliance/stub/cuda_stub.cpp` are derived from ZLUDA
  (Apache-2.0/MIT, used under MIT); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## How to run everything

```sh
make test             # native suite   (21 tests: incl. cuBLAS, cuRAND, cuFFT, cuSPARSE, coop groups)
make example          # saxpy demo on the CPU
make appliance        # build the container image (multi-GB base pull)
make appliance-test   # in-container suite (39 checks)
export PATH="$PWD/bin:$PATH"   # nvcc + nvidia-smi shims for this shell
```

## Roadmap (planned phases, in order)

### Phase 6 — Real-world validation
Everything this project has executed so far was written *for* it. The next
honest step is code we didn't write: clone real open-source CUDA projects,
build and run their test suites in the appliance, and fix what breaks.

- Good candidates: small-to-mid CUDA libraries and samples with their own test
  suites (kernel-heavy, few external deps). Start with projects that use plain
  CUDA C++ before ones pulling cuDNN/Thrust.
- Method: `docker run -v $PWD:/src -w /src cuda-mock-appliance bash -c "make && ./tests"`.
  Capture every failure; each one becomes a work item.
- Expected finds: missing runtime/driver entry points, unsupported PTX
  instructions, texture/surface usage, stream-ordering assumptions, and
  libraries we don't mock yet.
- Success = a short compatibility table in the README listing real projects
  that build and pass, which is a far stronger claim than self-written tests.

### Phase 7 — Thrust subset
Thrust appears in a large share of real CUDA code and is currently the most
likely single blocker for "will my project compile".

- Scope: `thrust::device_vector` / `host_vector`, `sort`, `sort_by_key`,
  `reduce`, `transform`, `fill`, `sequence`, `copy`, `inner_product`,
  `exclusive_scan` / `inclusive_scan`, plus the `thrust::device` execution
  policy.
- Header-only, matching the existing pattern: a shared core plus
  `include/thrust/*.h`. Native front first; in the appliance, first check
  whether NVIDIA's *real* Thrust headers already work on top of the mock
  cudart (they may — Thrust is header-only and sits on the runtime API), and
  only ship our own if they don't.

### Phase 8 — Interpreter speed ("the magic point")
Today the interpreter walks one PTX instruction per CUDA thread. The goal is
to make a CPU-hosted GPU emulator fast enough that people don't expect it.
A ladder of increasingly ambitious steps, each independently shippable:

1. **Kill the hot-loop waste.** `run_slice` currently clones each
   instruction's operand vector per execution — remove it, flatten registers,
   and precompute operand slots at parse time. Cheap, likely 2-3x.
2. **Threaded dispatch.** Replace the big `match` with a precomputed jump
   table / tail-call dispatch so branch prediction stops thrashing. ~1.5-2x.
3. **Closure compilation.** Translate each basic block once into a `Vec` of
   small closures (or a bytecode with fused operands), so per-instruction
   decoding disappears entirely. ~2-3x on top.
4. **Warp-SIMD execution — the real prize.** CUDA's own model is SIMT: the 32
   threads of a warp execute the *same* instruction. Instead of interpreting
   them one at a time, execute all 32 lanes at once in SIMD registers
   (AVX2/AVX-512 on x86_64, NEON on arm64), with a lane mask for divergence
   (`@p` predicates and branches become mask operations, exactly as real
   hardware does it). This matches the architecture instead of fighting it and
   is where an 8-32x step change lives.
5. **JIT.** Compile hot kernels to native code with Cranelift (small, pure-Rust
   backend) instead of interpreting. Combined with (4) this is the point where
   CPU-side CUDA stops feeling emulated.

Honest framing: even at its best this targets *usable* speed for test suites
and small workloads — not GPU parity, and never a reason to run production
inference here.

### Later / lower priority
- cuDNN surface (large, low ROI for a mock); cuFFT 2D/3D.
- Async stream semantics, so cross-stream races can reproduce.
- Native Windows (MSVC) support; today Windows goes through WSL2 or Docker.
- Fiber scheduling for the native runtime's block barriers.
- The moonshot: PTX → Metal, so kernels run on the Apple GPU.
