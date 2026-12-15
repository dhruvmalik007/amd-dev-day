# HIP Cheatsheet

## Headers & Qualifiers

| Concept | CUDA | HIP | Notes |
| --- | --- | --- | --- |
| Runtime header | `#include <cuda_runtime.h>` | `#include <hip/hip_runtime.h>` | Provides memory management, data transfers, kernel launches, and GPU kernel constructs |
| Kernel qualifier | `__global__` | `__global__` | GPU function launched from host, executed on device; must return `void` |

---

## Host & Device Memory

Host (CPU, DRAM) and device (GPU, HBM) have **separate address spaces**. Maintain separate host (`h_X`) and device (`d_X`) pointers and transfer data explicitly.

| Purpose | CUDA API / Constant | HIP API / Constant | Behavior |
| --- | --- | --- | --- |
| Allocate device memory | `cudaMalloc(&d_ptr, bytes)` | `hipMalloc(&d_ptr, bytes)` | Called from host; allocates `bytes` on GPU |
| Free device memory | `cudaFree(d_ptr)` | `hipFree(d_ptr)` | Called from host; frees GPU buffer |
| Copy memory | `cudaMemcpy(dst, src, bytes, kind)` | `hipMemcpy(dst, src, bytes, kind)` | **Blocking call**: waits for earlier GPU work and copy completion |
| Host → Device copy kind | `cudaMemcpyHostToDevice` | `hipMemcpyHostToDevice` | Transfers initialized host data to device |
| Device → Host copy kind | `cudaMemcpyDeviceToHost` | `hipMemcpyDeviceToHost` | Transfers GPU results back to host |

---

## Kernel Launch Syntax

GPU kernel launches are **asynchronous** with respect to the host: the host submits the kernel and continues executing without waiting for completion.

```cpp
kernel_name<<<blocks_in_grid,
              threads_per_block,
              bytes_of_dynamic_shared_memory, // optional (default: 0)
              stream_id                       // optional (default: 0)
           >>>(ARG1, ARG2, ...);
```

- **Required parameters**:
  - `blocks_in_grid`: number of blocks in the grid (e.g., `(N + thr_per_blk - 1) / thr_per_blk` to round up).
  - `threads_per_block`: number of threads per block (up to `1024` threads per block; hardware executes in `64`-thread wavefronts over `4` cycles on `16`-lane SIMD units).
- **Optional parameters** (default `0`):
  - `bytes_of_dynamic_shared_memory`
  - `stream_id`

---

## Thread-Index Built-ins

All built-ins are `dim3` values with `.x`, `.y`, and `.z` components (unchanged from CUDA):

| Built-in | Meaning |
| --- | --- |
| `blockDim` | Number of threads per block |
| `blockIdx` | Index of the block within the grid |
| `threadIdx` | Local index of the thread within the block |

1D global thread index and bounds check:

```cpp
int i = blockDim.x * blockIdx.x + threadIdx.x;
if (i < N) C[i] = A[i] + B[i];
```

---

## Error Handling

- HIP runtime API calls return a `hipError_t` status (`hipSuccess` on success).
- Kernel launches do **not** return an error directly. Check launch errors immediately with `hipGetLastError()`, and check asynchronous execution errors after `hipDeviceSynchronize()`.

| API / Type | Purpose |
| --- | --- |
| `hipError_t` | Return type for HIP runtime API calls |
| `hipSuccess` | Status value indicating no error |
| `hipGetLastError()` | Returns and clears the last recorded HIP runtime error (detects immediate kernel launch errors) |
| `hipDeviceSynchronize()` | Blocks the host until all previously submitted GPU work completes (detects asynchronous kernel execution errors) |
| `hipGetErrorString(e)` | Returns human-readable error string for `hipError_t e` |

### `HIP_CHECK` Macro

```cpp
#define HIP_CHECK(cmd) do {                                 \
    hipError_t e = (cmd);                                   \
    if (e != hipSuccess) {                                  \
        fprintf(stderr, "[HIP_CHECK] %s:%d  %s\n",          \
               __FILE__, __LINE__, hipGetErrorString(e));  \
        exit(EXIT_FAILURE); } } while (0)
```

Usage around API calls and kernel launches:

```cpp
HIP_CHECK( hipMalloc(&d_A, bytes) );
vec_add<<<blk_in_grid, thr_per_blk>>>(d_A, d_B, d_C, N);
HIP_CHECK( hipGetLastError() );
HIP_CHECK( hipDeviceSynchronize() );
```

---

## Streams & Events

- **HIP stream**: An ordered queue of GPU work (kernel launches, memory copies). Operations in one stream execute in submission order; different streams may overlap. Stream `0` is the **default stream**.
- **HIP events** (`hipEvent_t`): Measure elapsed time in milliseconds between points in a GPU stream.

### 7-Step Event-Timing Pattern

1. Create two events (`hipEventCreate`)
2. Record `start` in the kernel's stream (`hipEventRecord`)
3. Launch kernel (or HIP API call) in that stream
4. Record `stop` in the same stream (`hipEventRecord`)
5. Wait for the `stop` event (`hipEventSynchronize`)
6. Read elapsed `ms` (`hipEventElapsedTime`)
7. Destroy both events (`hipEventDestroy`)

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

---

## Compile, Run & Porting

`hipcc` compiles a single HIP source file (`.hip`) for either platform:
- **AMD GPU**: compiles via `amdclang++` → AMD ISA
- **NVIDIA GPU**: compiles via `nvcc` → NVIDIA PTX

```bash
hipcc -o vec_add vec_add.hip && ./vec_add
```

Porting CUDA to HIP with HIPIFY:
- `hipify-perl`: regex-based, no CUDA installation required; best for common CUDA APIs.
  ```bash
  hipify-perl -examine vec_add.cu          # Report translation statistics without writing output
  hipify-perl vec_add.cu -o vec_add.hip    # Translate CUDA source to HIP
  ```
- `hipify-clang`: Clang-based, requires CUDA installation; best for complex C++ (templates, namespaces).

---

## Minimal Vector-Add Reference Program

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

*(Error checking omitted for clarity; explicit synchronization is not needed after the kernel launch here because `hipMemcpy` is a blocking call.)*

---

## Common Pitfalls

- **Missing bounds check (`if (i < N)`)**: Rounding the grid size up creates trailing threads with `i >= N` when `N` is not a multiple of `threads_per_block`; accessing `A[i]`, `B[i]`, or `C[i]` without `if (i < N)` accesses out of bounds.
- **Truncating grid size**: Computing `N / thr_per_blk` instead of `(N + thr_per_blk - 1) / thr_per_blk` drops remainder elements when `N` is not evenly divisible.
- **Mixing host and device pointers**: Host and device memories are physically separate; data does not move automatically and must be transferred explicitly with `hipMemcpy`.
- **Unchecked asynchronous kernel errors**: Kernel launches do not return `hipError_t` directly and return to the host before GPU execution finishes. Call `hipGetLastError()` for launch errors and `hipDeviceSynchronize()` to catch execution errors.
- **Forgetting `hipEventSynchronize(stop)` before `hipEventElapsedTime`**: Reading elapsed time before the `stop` event completes in the stream yields invalid timing.
- **Using `hipify-perl` on complex C++**: Templates and namespaces require `hipify-clang` (with a CUDA installation) rather than regex-based `hipify-perl`.
