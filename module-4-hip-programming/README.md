# Module 4 — HIP Programming and Porting from CUDA to HIP

## Learning objectives

- **HIP Programming Concepts:** Understand HIP structure, thread hierarchy, and host–device programming.
- **HIP Programming:** Implement a vector addition program in HIP, check for HIP API and kernel errors, and time GPU operations using HIP events.
- **Porting from CUDA to HIP:** Translate CUDA source code to HIP using HIPIFY tools, demonstrated through a vector addition porting example.

## HIP programming concepts

**HIP (Heterogeneous-compute Interface for Portability)** enables maintaining a single source code base (`my_kernel.hip`) that can be compiled for either AMD or NVIDIA GPUs, isolating platform-specific code when needed:

| Target Platform | Compiler Pipeline | Output |
| :--- | :--- | :--- |
| **AMD GPU** | `hipcc` compiles via `amdclang++` | AMD ISA |
| **NVIDIA GPU** | `hipcc` compiles via `nvcc` | NVIDIA PTX |

- **CUDA-like syntax:** Uses familiar primitives such as `__global__`, `<<<grid,block>>>`, `threadIdx`, and `blockIdx`.
- **CUDA porting path:** Use HIPIFY tools to translate standard CUDA API calls to HIP.

### Thread hierarchy and hardware mapping

| Level | Description |
| :--- | :--- |
| **Grid** | Array of blocks |
| **Block** | Up to 1024 threads |
| **Wavefront** | 64 threads executed in lockstep on the hardware |
| **SIMD** | 16 lanes per cycle; a 64-thread wavefront executes over 4 cycles |

## Host–device programming

A HIP system consists of two separate processors, each with its own physical memory:

- **Host (CPU):** Uses Host Memory (DRAM), where host buffers (`h_X`) reside.
- **Device (GPU — Instinct):** Uses Compute Units and Device Memory (HBM), where device buffers (`d_X`) reside.

Key principles:
- **Separate address spaces:** Keep separate host (`h_X`) and device (`d_X`) copies and transfer data between them.
- **Explicit data transfer:** Data does not move automatically; `hipMemcpy` explicitly transfers data between host and device memory when needed.
- **Perfectly parallel workloads:** In vector addition (`C[i] = A[i] + B[i]`), every element is independent. With `N = 2^20`, roughly one million elements can run across roughly one million GPU threads.

## Vector addition walkthrough

Each thread computes one element: thread `i` reads `A[i]` and `B[i]` and writes `C[i]`, where `i = blockDim.x * blockIdx.x + threadIdx.x`. The CPU `for` loop over `N` elements becomes a kernel launch with one GPU thread per element.

| Step | Execution Domain | Purpose | HIP API / Code Pattern |
| :--- | :--- | :--- | :--- |
| **1. Configure sizes** | Host | Set element count and byte size | `size_t bytes = N * sizeof(float);` |
| **2. Host allocation** | Host | Allocate `h_A`, `h_B`, `h_C` in host memory | `float *host_buf = new float[N];` |
| **3. Host initialization** | Host | Initialize `h_A` and `h_B` with input values | `for (int i = 0; i < N; i++) { ... }` |
| **4. Device allocation** | Host (via HIP runtime API) | Allocate `d_A`, `d_B`, `d_C` in device memory | `hipMalloc(&device_buf, bytes);` |
| **5. Host-to-Device copy** | Host (via HIP runtime API) | Copy `h_A` → `d_A` and `h_B` → `d_B` | `hipMemcpy(dst_buf, src_buf, bytes, hipMemcpyHostToDevice);` |
| **6. Kernel launch** | Host launches; Device executes | Launch 1 GPU thread per output element | `vec_add<<<(N+tpb-1)/tpb, tpb>>>(...);` |
| **7. Device-to-Host copy** | Host (via HIP runtime API) | Copy `d_C` (GPU results) → `h_C` | `hipMemcpy(dst_buf, src_buf, bytes, hipMemcpyDeviceToHost);` |
| **8. Verify results** | Host | Check `h_C` values for correctness | `for (int i = 0; i < N; i++) { ... }` |
| **9. Free memory** | Host | Deallocate `d_{A,B,C}` and `h_{A,B,C}` | `hipFree(device_buf); delete[] host_buf;` |

> **Note:** Explicit synchronization is not needed between the kernel launch and the Device-to-Host `hipMemcpy` because `hipMemcpy` is a blocking call: it waits for earlier GPU work to complete and for the copy to finish before continuing on the host.

### Key code components

- **`#include <hip/hip_runtime.h>` (Host and Device):** Makes HIP available to the program, including memory management, data transfers, kernel launches, and GPU kernel constructs.
- **`__global__ void vec_add(...)` (Device):** `__global__` marks a GPU kernel function launched from the host. Kernels must have a `void` return type; `A`, `B`, and `C` are GPU memory buffers allocated with `hipMalloc`.

## The full vector-add example code

```cpp
#include <hip/hip_runtime.h>
#include <stdio.h>

__global__ void vec_add(const float* A, const float* B,
                        float* C, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}

int main() {
    const int N  = 1 << 20;            // 1,048,576 elements
    size_t bytes = N * sizeof(float);  // 4 MiB per vector
    float *h_A = new float[N];
    float *h_B = new float[N];
    float *h_C = new float[N];
    for (int i = 0; i < N; i++) {
        h_A[i] = i * 1.0f;
        h_B[i] = i * 2.0f;
    }
    float *d_A, *d_B, *d_C;
    hipMalloc(&d_A, bytes);
    hipMalloc(&d_B, bytes);
    hipMalloc(&d_C, bytes);
    hipMemcpy(d_A, h_A, bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_B, h_B, bytes, hipMemcpyHostToDevice);
    int thr_per_blk = 256;
    int blk_in_grid = (N + thr_per_blk - 1) / thr_per_blk;
    vec_add<<<blk_in_grid, thr_per_blk>>>(d_A, d_B, d_C, N);
    hipMemcpy(h_C, d_C, bytes, hipMemcpyDeviceToHost);
    int errs = 0;
    for (int i = 0; i < N; i++)
        if (h_C[i] != i * 3.0f) errs++;
    printf("Vector Add: N=%d, Errors=%d - %s\n", 
            N, errs, errs ? "FAIL":"PASS");
    for (int i = 0; i < 5; i++) { 
        printf("  C[%d] = %.1f\n", i, h_C[i]);
    }
    hipFree(d_A); hipFree(d_B); hipFree(d_C);
    delete[] h_A; delete[] h_B; delete[] h_C;
    return errs ? 1 : 0;
}
```

*(Error checking is omitted in this listing for clarity.)*

## Global thread index built-ins

Inside a kernel, a thread's global ID within the grid is computed from built-in `dim3` variables (each having `.x`, `.y`, and `.z` components):

| Built-in | Meaning |
| :--- | :--- |
| `blockDim` | Number of threads per block |
| `blockIdx` | Index of a block within the grid |
| `threadIdx` | Local index of a thread within a block |

For a 1D grid:

```cpp
int i = blockDim.x * blockIdx.x + threadIdx.x;
```

- **Example:** With `N = 16`, `thr_per_blk = 4`, and `blk_in_grid = (16 + 4 - 1) / 4 = 4`, local thread ID `3` in block `2` has global ID `int i = 4 * 2 + 3 = 11`.

## Bounds check

```cpp
if (i < N) C[i] = A[i] + B[i];
```

When `N` is not evenly divisible by `thr_per_blk`, ceiling division launches extra threads in the final block:
- **Example:** With `N = 15` and `thr_per_blk = 4`, `blk_in_grid = (15 + 4 - 1) / 4 = 4` (16 total threads). Thread `i = 15` has no array element to process, so `if (i < N)` prevents an out-of-bounds memory access.

## Kernel launch syntax

To ensure at least one thread per element when `N` is not a multiple of the block size, round up the block count using integer division:

```cpp
int thr_per_blk = 256;
int blk_in_grid = (N + thr_per_blk - 1) / thr_per_blk;
```

### Generalized kernel launch form

```cpp
kernel_name<<< blocks_in_grid,
               threads_per_block, 
               [optional] bytes_of_dynamic_shared_memory,      
               [optional] stream_id >>>
               (ARG1, ARG2, ...); 
```

- **Required parameters:** `blocks_in_grid` (number of blocks in the grid) and `threads_per_block` (number of threads per block).
- **Optional parameters:** `bytes_of_dynamic_shared_memory` and `stream_id` (both default to `0`).
- **Asynchronous execution:** GPU kernel launches are asynchronous with respect to the host—the host submits the kernel for execution on the GPU and continues executing subsequent host code without waiting for the kernel to finish.

## HIP error checking

HIP runtime API calls return a `hipError_t` status that can be checked immediately upon return. Kernel launches do not return an error directly:
- **`hipGetLastError()`:** Returns and clears the last recorded HIP Runtime error; used immediately after a kernel launch to detect launch errors.
- **`hipDeviceSynchronize()`:** Blocks the host until all previously submitted GPU work completes; used to detect errors that occurred during asynchronous kernel execution.

```cpp
#define HIP_CHECK(cmd) do {                                 \
    hipError_t e = (cmd);                                   \
    if (e != hipSuccess) {                                  \
        fprintf(stderr, "[HIP_CHECK] %s:%d  %s\n",          \
               __FILE__, __LINE__, hipGetErrorString(e));  \
        exit(EXIT_FAILURE); } } while (0)

int main(){
...
HIP_CHECK( hipMalloc(&d_A, bytes) );
...
vec_add<<<blk_in_grid, thr_per_blk>>>(d_A, d_B, d_C, N);
HIP_CHECK( hipGetLastError() ); 
HIP_CHECK( hipDeviceSynchronize() );
...
}
```

## HIP events and timing

HIP events measure elapsed time between points in a GPU stream using a 7-step pattern:

1. Create two events (`hipEventCreate`).
2. Record `start` in the kernel's stream (`hipEventRecord`).
3. Launch the kernel (or HIP API call) in that stream.
4. Record `stop` in the same stream (`hipEventRecord`).
5. Wait for the `stop` event (`hipEventSynchronize`).
6. Read elapsed milliseconds (`hipEventElapsedTime`).
7. Destroy both events (`hipEventDestroy`).

```cpp
hipEvent_t start, stop;
hipEventCreate(&start);
hipEventCreate(&stop);

// Record start in the kernel's stream
hipEventRecord(start, 0);
vec_add<<<grid, block>>>(d_A, d_B, d_C, N);
// Record stop in the same stream
hipEventRecord(stop, 0);

hipEventSynchronize(stop);
float ms;
hipEventElapsedTime(&ms, start, stop);
printf("vec_add: %.3f ms\n", ms);

hipEventDestroy(start); hipEventDestroy(stop);
```

*(Error checking omitted for clarity.)*

## Streams

A **HIP stream** is an ordered queue of GPU work, such as kernel launches and memory copies:
- Operations in one stream are processed in submission order.
- Operations in different streams may overlap.
- Stream `0` represents the default stream; events recorded on stream `0` mark points in that queue.

## HIPIFY (`hipify-perl` vs `hipify-clang`)

HIPIFY automates most of the translation from CUDA source to HIP. Choose the tool based on code complexity and environment setup:

| Feature | `hipify-perl` | `hipify-clang` |
| :--- | :--- | :--- |
| **How it works** | Regex-based translation replacing recognized CUDA APIs and syntax with HIP equivalents | Clang-based translation that parses CUDA as C++ before translating to HIP |
| **CUDA installation** | Not required | Required |
| **Handles** | Most CUDA APIs, types, keywords, include directives, and kernel-launch syntax | Supported CUDA APIs and syntax in code using templates, namespaces, and other complex constructs |
| **Use when** | Code uses common CUDA features that translate cleanly to HIP and minimal setup is preferred | Code uses complex C++ and a CUDA installation is available |

After translation, review, build, test, and tune the HIP code.

## The CUDA→HIP vector-add porting example

HIPIFY converts the CUDA header and runtime API calls to HIP equivalents, while kernel source and launch syntax (`<<<...>>>`) remain unchanged:

### Original CUDA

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

### Ported HIP (`hipify-perl` output)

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

## Commands

```bash
# Report translation statistics without writing output
hipify-perl -examine vec_add.cu

# Translate the CUDA source to HIP
hipify-perl vec_add.cu -o vec_add.hip

# Build and run the HIP program
hipcc -o vec_add vec_add.hip && ./vec_add
```

## Module 4 summary

- **HIP Programming Concepts:** HIP separates host and device work. The host manages memory and launches kernels; the GPU executes threads organized into grids, blocks, and wavefronts.
- **HIP Programming:** Vector addition demonstrates the HIP runtime workflow—allocate memory, copy data, launch kernels, check errors, time with events, verify results, and clean up.
- **Porting from CUDA to HIP:** HIPIFY accelerates CUDA-to-HIP porting. Use `hipify-perl` or `hipify-clang` to translate common CUDA APIs, then review, build, test, and tune the HIP code.
