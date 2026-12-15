# CUDA → HIP Porting Cheatsheet (HIPIFY)

## CUDA → HIP API, Type, and Keyword Mapping

| Category | CUDA | HIP | Notes (from Module 4) |
| :--- | :--- | :--- | :--- |
| **Header** | `#include <cuda_runtime.h>` | `#include <hip/hip_runtime.h>` | Makes HIP memory management, transfers, kernel launches, and GPU kernel constructs available |
| **Device Allocation** | `cudaMalloc(&ptr, bytes)` | `hipMalloc(&ptr, bytes)` | Executed on host to allocate device (GPU) memory |
| **Memory Copy** | `cudaMemcpy(dst, src, bytes, kind)` | `hipMemcpy(dst, src, bytes, kind)` | Blocking call; no explicit synchronization needed after kernel launch before copying results back |
| **Memcpy Kinds** | `cudaMemcpyHostToDevice`<br>`cudaMemcpyDeviceToHost` | `hipMemcpyHostToDevice`<br>`hipMemcpyDeviceToHost` | Explicit data transfer direction between host (DRAM) and device (HBM) |
| **Device Free** | `cudaFree(ptr)` | `hipFree(ptr)` | Frees device memory buffer |
| **Kernel Qualifier** | `__global__` | `__global__` | Unchanged; marks a `void` GPU function launched from the host |
| **Kernel Launch** | `kernel<<<grid, block>>>(...)` | `kernel<<<blocks_in_grid, threads_per_block, [bytes_of_dynamic_shared_memory], [stream_id]>>>(...)` | Unchanged; asynchronous with respect to the host; optional 3rd and 4th parameters default to `0` |
| **Thread / Block Built-ins** | `threadIdx`, `blockIdx`, `blockDim` | `threadIdx`, `blockIdx`, `blockDim` | Unchanged; each is a `dim3` with `.x`, `.y`, and `.z` components |
| **Error Handling** | Recognized CUDA runtime error APIs/types | `hipError_t`, `hipSuccess`, `hipGetErrorString(e)`, `hipGetLastError()`, `hipDeviceSynchronize()` | API calls return `hipError_t`; use `hipGetLastError()` for launch errors and `hipDeviceSynchronize()` for asynchronous execution errors |
| **Events & Streams** | Recognized CUDA event/stream APIs/types | `hipEvent_t`, `hipEventCreate()`, `hipEventRecord()`, `hipEventSynchronize()`, `hipEventElapsedTime()`, `hipEventDestroy()`, stream `0` (default stream) | Events mark points in a HIP stream (an ordered queue of GPU work) to measure elapsed time in `ms` |

> **Note:** `hipify-perl` and `hipify-clang` automate translation of recognized CUDA APIs, types, keywords, include directives, and kernel-launch syntax. Platform-specific code should be isolated when needed.

---

## `hipify-perl` vs. `hipify-clang`

| Feature | `hipify-perl` | `hipify-clang` |
| :--- | :--- | :--- |
| **How it works** | Regex-based translation; uses regular-expression rules to replace recognized CUDA APIs and syntax with HIP equivalents | Clang-based translation; uses Clang to parse CUDA as C++ before translating it to HIP |
| **CUDA installation required?** | No | Yes |
| **What it handles** | Most CUDA APIs, types, keywords, include directives, and kernel-launch syntax | Supported CUDA APIs and syntax in code that uses templates, namespaces, and other complex constructs |
| **When to use it** | Code uses common CUDA features that translate cleanly to HIP and minimal setup is preferred | Code uses complex C++ and a CUDA installation is available |

---

## Commands and Flags

Exact `hipify-perl` and `hipcc` commands shown in Module 4 (no `hipify-clang` CLI flags are shown in the slides):

```bash
# Report translation statistics without writing output
$ hipify-perl -examine vec_add.cu

# Translate the CUDA source to HIP
$ hipify-perl vec_add.cu -o vec_add.hip

# Build and run the HIP program
$ hipcc -o vec_add vec_add.hip && ./vec_add
```

- On **AMD GPUs**, `hipcc` compiles via `amdclang++` → **AMD ISA**.
- On **NVIDIA GPUs**, `hipcc` compiles via `nvcc` → **NVIDIA PTX**.

---

## Side-by-Side Example: Vector Addition

### CUDA (`vec_add.cu`)

```cpp
#include <cuda_runtime.h>
__global__ void vec_add(const float* A, const float* B, float* C, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}
// Abbreviated host code
int main() {
    ...
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);
    ...
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);
    ...
    vec_add<<<blk_in_grid, thr_per_blk>>>(d_A, d_B, d_C, N);
    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);
    ...
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
}
```

### HIP (`hipify-perl` output: `vec_add.hip`)

```cpp
#include <hip/hip_runtime.h>
__global__ void vec_add(const float* A, const float* B, float* C, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}
// Abbreviated host code
int main() {
    ...
    hipMalloc(&d_A, bytes);
    hipMalloc(&d_B, bytes);
    hipMalloc(&d_C, bytes);
    ...
    hipMemcpy(d_A, h_A, bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_B, h_B, bytes, hipMemcpyHostToDevice);
    ...
    vec_add<<<blk_in_grid, thr_per_blk>>>(d_A, d_B, d_C, N);
    hipMemcpy(h_C, d_C, bytes, hipMemcpyDeviceToHost);
    ...
    hipFree(d_A); hipFree(d_B); hipFree(d_C);
}
```

---

## Porting Workflow Checklist

1. **Translate:** Run `hipify-perl -examine <file.cu>` to inspect translation statistics, then translate with `hipify-perl <file.cu> -o <file.hip>` (or use `hipify-clang` for complex C++ with a CUDA installation).
2. **Review:** Inspect the generated HIP source; isolate any platform-specific code if targeting both AMD and NVIDIA GPUs.
3. **Build:** Compile the single-source HIP code using `hipcc -o <app> <file.hip>`.
4. **Test:** Run `./<app>`, verify output correctness, and check for runtime/kernel errors with `hipGetLastError()` and `hipDeviceSynchronize()`.
5. **Tune:** Measure kernel performance (e.g., with `hipEvent_t` timing) and tune the HIP code.

---

## What HIPIFY Does NOT Change

- **Kernel source and body logic:** `__global__` function declarations and element-wise computation remain unchanged.
- **Kernel launch syntax:** `kernel<<<blocks_in_grid, threads_per_block, ...>>>(...)` remains unchanged.
- **Thread/block indexing built-ins:** `blockDim`, `blockIdx`, and `threadIdx` (`dim3` `.x`, `.y`, `.z`) remain unchanged.
- **Standard C/C++ host code:** Host allocations (`new[]` / `delete[]`), loops, and standard I/O (`printf`) remain unchanged.
- **Hardware execution model differences:** Underlying GPU hardware details (such as AMD's 64-thread wavefronts executed on 16-lane SIMDs over 4 cycles) are not altered by HIPIFY; platform-specific optimizations or code must be reviewed, isolated, and tuned manually.
