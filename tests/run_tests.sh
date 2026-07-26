#!/usr/bin/env bash
# Builds and runs every test_*.cu with the cumock driver.
set -u
cd "$(dirname "$0")"

CUMOCK="../bin/cumock"
BUILD="build"
mkdir -p "$BUILD"
export CUMOCK_QUIET=1

pass=0
fail=0

for src in test_*.cu; do
  name="${src%.cu}"
  if ! "$CUMOCK" build "$src" -o "$BUILD/$name" 2>"$BUILD/$name.build.log"; then
    echo "FAIL(build): $name"
    sed 's/^/    /' "$BUILD/$name.build.log" | head -30
    fail=$((fail + 1))
    continue
  fi
  if out="$("./$BUILD/$name" 2>&1)"; then
    echo "PASS: $name"
    pass=$((pass + 1))
  else
    echo "FAIL(run): $name"
    printf '%s\n' "$out" | sed 's/^/    /' | head -30
    fail=$((fail + 1))
  fi
done

# Swapping the virtual GPU via env var must be reflected in device properties.
if out="$(CUMOCK_DEVICE=rtx4090 "./$BUILD/test_device_props" 2>/dev/null)" \
    && printf '%s' "$out" | grep -q "RTX 4090"; then
  echo "PASS: device profile swap (rtx4090)"
  pass=$((pass + 1))
else
  echo "FAIL: device profile swap (rtx4090)"
  fail=$((fail + 1))
fi

echo "----------------------------------------"
echo "cumock tests: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
