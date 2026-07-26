#!/usr/bin/env bash
# In-container test suite for the cuda-mock appliance.
set -u
cd "$(dirname "$0")"
export CUMOCK_QUIET=1

pass=0
fail=0

check() {
  local name="$1"
  shift
  local out
  if out="$("$@" 2>&1)"; then
    echo "PASS: $name"
    pass=$((pass + 1))
  else
    echo "FAIL: $name"
    printf '%s\n' "$out" | sed 's/^/    /' | head -30
    fail=$((fail + 1))
  fi
}

# The toolchain is the real thing.
check "nvcc --version (genuine NVIDIA nvcc)" nvcc --version
check "nvidia-smi table" nvidia-smi
check "nvidia-smi -L" nvidia-smi -L

# Compile with real nvcc, run against the mock runtime.
check "compile device_query.cu (real nvcc)" nvcc device_query.cu -o /tmp/device_query
check "compile vector_add.cu (real nvcc)" nvcc vector_add.cu -o /tmp/vector_add
check "compile reduction.cu (real nvcc)" nvcc reduction.cu -o /tmp/reduction
check "compile warp_local.cu (real nvcc)" nvcc warp_local.cu -o /tmp/warp_local
check "compile device_fn.cu (real nvcc, __noinline__ calls)" \
  nvcc device_fn.cu -o /tmp/device_fn
check "compile cublas_test.cu (real nvcc -lcublas)" \
  nvcc cublas_test.cu -o /tmp/cublas_test -lcublas
check "compile cublas_ext_test.cu (real nvcc -lcublas)" \
  nvcc cublas_ext_test.cu -o /tmp/cublas_ext_test -lcublas
check "compile curand_test.cu (real nvcc -lcurand)" \
  nvcc curand_test.cu -o /tmp/curand_test -lcurand
check "compile cufft_test.cu (real nvcc -lcufft)" \
  nvcc cufft_test.cu -o /tmp/cufft_test -lcufft
check "compile cusparse_test.cu (real nvcc -lcusparse)" \
  nvcc cusparse_test.cu -o /tmp/cusparse_test -lcusparse
check "compile driver_probe.cpp (g++ -lcuda)" \
  g++ -O2 driver_probe.cpp -o /tmp/driver_probe -I/usr/local/cuda/include \
  -L/opt/cumock/lib -lcuda

check "binary resolves mock libcudart.so.12" \
  bash -c "ldd /tmp/device_query | grep -q '/opt/cumock/lib/libcudart.so.12'"

check "run device_query" /tmp/device_query
rm -f /tmp/launches.log
check "run vector_add (results VERIFIED: PTX-interpreted)" \
  env CUMOCK_LAUNCH_LOG=/tmp/launches.log /tmp/vector_add
check "kernel launch logged" grep -q vectorAdd /tmp/launches.log
check "launch log says status=executed" grep -q "status=executed" /tmp/launches.log
check "run reduction (shared mem + __syncthreads + __constant__, VERIFIED)" \
  /tmp/reduction
check "run warp_local (shfl/ballot + local memory, VERIFIED)" /tmp/warp_local
check "run device_fn (device-function call frames, VERIFIED)" /tmp/device_fn
check "run cublas_test (mock libcublas, VERIFIED)" /tmp/cublas_test
check "run cublas_ext_test (geam + batched gemm, VERIFIED)" /tmp/cublas_ext_test
check "run curand_test (mock libcurand, VERIFIED)" /tmp/curand_test
check "run cufft_test (mock libcufft, VERIFIED)" /tmp/cufft_test
check "run cusparse_test (mock libcusparse, VERIFIED)" /tmp/cusparse_test
check "binary resolves mock libcublas.so.12" \
  bash -c "ldd /tmp/cublas_test | grep -q '/opt/cumock/lib/libcublas.so.12'"
check "binary resolves mock libcurand.so.10" \
  bash -c "ldd /tmp/curand_test | grep -q '/opt/cumock/lib/libcurand.so.10'"
check "binary resolves mock libcufft.so.11" \
  bash -c "ldd /tmp/cufft_test | grep -q '/opt/cumock/lib/libcufft.so.11'"
check "binary resolves mock libcusparse.so.12" \
  bash -c "ldd /tmp/cusparse_test | grep -q '/opt/cumock/lib/libcusparse.so.12'"
check "stock nvcc without wrapper (LZ4 fatbin) still executes" bash -c \
  '/usr/local/cuda/bin/nvcc -cudart shared warp_local.cu -o /tmp/wl2 \
   && CUMOCK_LAUNCH_LOG=/tmp/l2.log /tmp/wl2 >/dev/null \
   && grep -q "status=executed" /tmp/l2.log'
# Explicit -cudart static through the appliance nvcc wrapper is forced to
# shared, so it binds the mock and executes.
check "explicit -cudart static via wrapper -> forced shared, executes" bash -c \
  'nvcc -cudart static vector_add.cu -o /tmp/vs \
   && ldd /tmp/vs | grep -q "/opt/cumock/lib/libcudart.so.12" \
   && /tmp/vs >/dev/null'
# A genuinely static-linked binary (real nvcc, bypassing the wrapper, 0 cudart
# libs) EXECUTES on the mock via the reverse-engineered dark-API export tables
# + integrity-check hash — kernels run and results are verified.
check "pre-built static-cudart binary EXECUTES (dark-API + integrity hash)" bash -c \
  '/usr/local/cuda/bin/nvcc -cudart static vector_add.cu -o /tmp/vstat 2>/dev/null \
   && [ "$(ldd /tmp/vstat | grep -c cudart)" = 0 ] \
   && /tmp/vstat >/tmp/vstat.out 2>&1 && grep -q PASS /tmp/vstat.out'
# ...also when the fatbin is LZ4-compressed (stock nvcc, no --no-compress).
check "pre-built static binary with COMPRESSED fatbin executes" bash -c \
  '/usr/local/cuda/bin/nvcc -cudart static -arch=sm_52 reduction.cu -o /tmp/rstat 2>/dev/null \
   && /tmp/rstat >/tmp/rstat.out 2>&1 && grep -q PASS /tmp/rstat.out'
check "CUMOCK_PTX=0 falls back to record-only" bash -c \
  'CUMOCK_LAUNCH_LOG=/tmp/rec.log CUMOCK_PTX=0 /tmp/device_query && rm -f /tmp/rec.log'
check "run driver_probe (stub libcuda)" /tmp/driver_probe

if out="$(CUMOCK_DEVICE=rtx4090 /tmp/device_query 2>/dev/null)" \
    && printf '%s' "$out" | grep -q "RTX 4090"; then
  echo "PASS: virtual device swap (rtx4090)"
  pass=$((pass + 1))
else
  echo "FAIL: virtual device swap (rtx4090)"
  fail=$((fail + 1))
fi

if out="$(CUMOCK_MEM_LIMIT=64M /tmp/device_query 2>/dev/null)" \
    && printf '%s' "$out" | grep -q "64 MB"; then
  echo "PASS: VRAM limit override (64M)"
  pass=$((pass + 1))
else
  echo "FAIL: VRAM limit override (64M)"
  fail=$((fail + 1))
fi

echo "----------------------------------------"
echo "appliance tests: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
