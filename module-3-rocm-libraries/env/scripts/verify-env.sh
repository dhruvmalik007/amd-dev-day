#!/usr/bin/env bash
set -u

PASS_COUNT=0
FAIL_COUNT=0

report_pass() {
    printf "[PASS] %s\n" "$1"
    PASS_COUNT=$((PASS_COUNT + 1))
}

report_fail() {
    printf "[FAIL] %s\n" "$1"
    FAIL_COUNT=$((FAIL_COUNT + 1))
}

echo "=== ROCm Module 3 Lab Environment Verification ==="

# 1. Check rocminfo for AMD GPU gfx target
if command -v rocminfo >/dev/null 2>&1 && rocminfo | grep -q "gfx"; then
    GFX_TARGETS=$(rocminfo | grep -oE "gfx[0-9a-z]+" | sort -u | tr '\n' ' ')
    report_pass "rocminfo detected GPU target(s): ${GFX_TARGETS}"
else
    report_fail "rocminfo did not detect a gfx target (check /dev/kfd, /dev/dri, and GPU permissions)"
fi

# 2. Check rocblas-bench
if command -v rocblas-bench >/dev/null 2>&1 && rocblas-bench --help >/dev/null 2>&1; then
    report_pass "rocblas-bench is available"
else
    report_fail "rocblas-bench not found or failed to run"
fi

# 3. Check presence of MIOpen
if ldconfig -p 2>/dev/null | grep -q "libMIOpen" || ls /opt/rocm/lib/libMIOpen.so* >/dev/null 2>&1; then
    report_pass "MIOpen library (libMIOpen) is present"
else
    report_fail "MIOpen library (libMIOpen) not found"
fi

# 4. Check PyTorch HIP version and GPU availability
PYTORCH_OUT=$(python3 -c "import torch; print(torch.version.hip, torch.cuda.is_available())" 2>/dev/null || true)
if [ -n "${PYTORCH_OUT}" ] && echo "${PYTORCH_OUT}" | grep -q "True"; then
    report_pass "PyTorch ROCm check (torch.version.hip, torch.cuda.is_available()): ${PYTORCH_OUT}"
else
    report_fail "PyTorch ROCm check failed (output: '${PYTORCH_OUT}')"
fi

# 5. List key ROCm Compute Libraries from Module 3
echo "--- Checking ROCm Libraries in /opt/rocm/lib ---"
LIBS_FOUND=0
for lib in librocblas libhipblaslt libMIOpen librocfft librocsolver librocrand librocsparse librccl; do
    if ls /opt/rocm/lib/${lib}.so* >/dev/null 2>&1; then
        printf "  found: %s\n" "${lib}"
        LIBS_FOUND=$((LIBS_FOUND + 1))
    else
        printf "  missing: %s\n" "${lib}"
    fi
done

if [ "${LIBS_FOUND}" -gt 0 ]; then
    report_pass "Listed ROCm libraries (${LIBS_FOUND}/8 core libraries present in /opt/rocm/lib)"
else
    report_fail "No expected ROCm libraries found in /opt/rocm/lib"
fi

echo "=== Summary: ${PASS_COUNT} passed, ${FAIL_COUNT} failed ==="
if [ "${FAIL_COUNT}" -ne 0 ]; then
    exit 1
fi
