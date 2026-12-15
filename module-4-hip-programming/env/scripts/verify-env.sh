#!/usr/bin/env bash
set -u

FAILURES=0

echo "=== ROCm HIP Environment Verification ==="

# 1. hipcc --version
if hipcc --version >/dev/null 2>&1; then
    echo "[PASS] hipcc --version"
    hipcc --version | head -n 2
else
    echo "[FAIL] hipcc --version"
    FAILURES=$((FAILURES + 1))
fi

# 2. rocminfo | grep gfx
if rocminfo 2>/dev/null | grep -q "gfx"; then
    echo "[PASS] rocminfo | grep gfx"
    rocminfo | grep "gfx" | head -n 4
else
    echo "[FAIL] rocminfo | grep gfx"
    FAILURES=$((FAILURES + 1))
fi

# 3. rocm-smi
if rocm-smi >/dev/null 2>&1; then
    echo "[PASS] rocm-smi"
else
    echo "[FAIL] rocm-smi"
    FAILURES=$((FAILURES + 1))
fi

# 4. Compile and run a tiny HIP hello kernel
TMP_DIR=$(mktemp -d)
TMP_SRC="$TMP_DIR/hip_hello.hip"
TMP_BIN="$TMP_DIR/hip_hello.out"
cat <<'EOF' > "$TMP_SRC"
#include <hip/hip_runtime.h>
#include <stdio.h>

__global__ void hello_kernel(int* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out = 42;
    }
}

int main() {
    int* d_out = nullptr;
    int h_out = 0;
    if (hipMalloc(&d_out, sizeof(int)) != hipSuccess) return 1;
    hello_kernel<<<1, 1>>>(d_out);
    if (hipGetLastError() != hipSuccess) return 1;
    if (hipDeviceSynchronize() != hipSuccess) return 1;
    if (hipMemcpy(&h_out, d_out, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) return 1;
    hipFree(d_out);
    return (h_out == 42) ? 0 : 1;
}
EOF

if hipcc -O3 "$TMP_SRC" -o "$TMP_BIN" && "$TMP_BIN"; then
    echo "[PASS] tiny HIP hello kernel"
else
    echo "[FAIL] tiny HIP hello kernel"
    FAILURES=$((FAILURES + 1))
fi

rm -rf "$TMP_DIR"

echo "========================================="
if [ "$FAILURES" -eq 0 ]; then
    echo "OVERALL: PASS"
    exit 0
else
    echo "OVERALL: FAIL ($FAILURES check(s) failed)"
    exit 1
fi
