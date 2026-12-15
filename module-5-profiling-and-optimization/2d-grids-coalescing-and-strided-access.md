# 2D HIP Grids, Memory Coalescing & the Cost of Strided Access

> Module 5 companion — how a 2D HIP grid maps onto a matrix, why coalesced access is everything, and why strided access is the classic performance killer. Illustrated with **scientific computing** (stencils, spectral solvers) and **physical AI** (robot perception, simulation) examples.

---

## 1. Mapping a 2D HIP grid onto a matrix

A matrix lives in **linear (1D) memory in row-major order** — row `r`, column `c` of a `height × width` matrix is at:

```
index = r * width + c
```

To process it in 2D you launch a 2D grid of 2D blocks, and each thread derives its `(row, col)` from the built-ins:

```cpp
int col = blockIdx.x * blockDim.x + threadIdx.x;   // x -> column
int row = blockIdx.y * blockDim.y + threadIdx.y;   // y -> row

if (row < height && col < width) {                 // bounds check
    int idx = row * width + col;                   // linear (1D) index
    // process element A[idx]
}
```

Launch configuration:

```cpp
dim3 thr_per_blk(16, 16);                                  // 256 threads
dim3 blk_in_grid((width  + thr_per_blk.x - 1) / thr_per_blk.x,
                 (height + thr_per_blk.y - 1) / thr_per_blk.y);
kernel<<<blk_in_grid, thr_per_blk>>>(...);
```

### Worked example (the slide's 7×7 case)

- Matrix: `7 × 7` (49 elements), `width = height = 7`.
- Block: `4 × 4` threads; Grid: `ceil(7/4) × ceil(7/4)` = **2 × 2 blocks**.
- Thread space: `8 × 8 = 64 threads` → **15 threads are out of bounds** (gray edges) and skip the access.
- Example: `blockIdx = (1,1)`, `threadIdx = (2,1)`:
  ```
  col   = 1*4 + 2 = 6
  row   = 1*4 + 1 = 5
  index = 5*7 + 6 = 41
  ```
  → logical element `A[5][6]` at linear location `A[41]`.

**Key point:** the `x` dimension is the *fast* (contiguous) one. Threads with consecutive `threadIdx.x` get consecutive `col`, hence consecutive `idx`. **Always map the innermost/contiguous dimension to `threadIdx.x`** — that's what makes accesses coalesced.

---

## 2. Real-world example A — 2D stencil (scientific computing)

**Heat diffusion, CFD, weather/climate, plasma, reaction-diffusion** all update every cell of a 2D grid from its neighbours. The classic **5-point stencil** for the heat equation:

```cpp
__global__ void heat_step(const float* __restrict__ in,
                          float* __restrict__ out,
                          int width, int height, float alpha) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // interior only (leave the halo/boundary to separate handling)
    if (col >= 1 && col < width - 1 && row >= 1 && row < height - 1) {
        int idx = row * width + col;
        float c = in[idx];
        float l = in[idx - 1];
        float r = in[idx + 1];
        float u = in[idx - width];
        float d = in[idx + width];
        out[idx] = c + alpha * (l + r + u + d - 4.0f * c);
    }
}
```

```cpp
dim3 block(32, 8);
dim3 grid((width + 31) / 32, (height + 7) / 8);
heat_step<<<grid, block>>>(d_in, d_out, width, height, alpha);
```

**Why this is coalesced:** `threadIdx.x` → `col` → `idx` are all consecutive, so the 64-thread wavefront reads a contiguous 256-byte run of `in[idx]`. The neighbour loads (`idx±1`, `idx±width`) are also contiguous (just offset), so they cost the same number of transactions.

**Where 2D grids appear in the real world:**

| Domain | 2D grid / stencil |
|--------|-------------------|
| Weather & climate | shallow-water / advection on a lat–lon grid |
| CFD / aerodynamics | pressure & velocity fields |
| Plasma / fusion | flux surfaces on a 2D mesh |
| Materials / phase-field | reaction–diffusion, spinodal decomposition |
| Seismic imaging | wavefield extrapolation |

---

## 3. Real-world example B — physical AI (perception & simulation on 2D grids)

Physical AI (robots that perceive and act) is full of 2D grids:

- **Robot vision:** an RGB-D camera produces an `H × W × C` tensor. Pre-processing before a vision-language-action (VLA) policy — Gaussian/bilateral blur, Sobel edges, depth smoothing — is a **stencil** on the image grid.
- **Occupancy / cost maps:** navigation stacks maintain a 2D grid of log-odds; each cell is updated from its neighbourhood (a stencil).
- **BEV voxelisation:** autonomous-driving point clouds are projected into a 2D bird's-eye-view grid.
- **Physics simulation for sim-to-real:** cloth, fluid and soft-body solvers evolve a 2D lattice — the same 5-point stencil, just a different PDE. This is exactly what a 2D HIP grid is for when generating training data (e.g. RoboTwin-style closed-loop evaluation).
- **Diffusion policies:** action maps are 2D fields, filtered/sampled on the grid.

The mapping is identical to §1: `threadIdx.x` = image column, `threadIdx.y` = image row. The whole point of the 2D grid is that neighbouring threads touch neighbouring pixels, which is both **coalesced** and **cache/LDS friendly**.

---

## 4. Real-world example C — matrix transpose for spectral solvers

Spectral methods (turbulence, weather, electromagnetics) take FFTs along **rows**, then need FFTs along **columns**. Since data is row-major, "FFT along columns" is done by **transposing** the field, FFT-ing the (now) rows, and transposing back. Transpose is the canonical operation that exposes the strided-access problem.

Transpose swaps indices: an `M × N` matrix becomes `N × M`, and `A[row][col]` moves to `B[col][row]`.

### Baseline kernel — coalesced reads, strided writes

```cpp
__global__ void transpose_baseline(const float* in, float* out,
                                   int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < width && row < height) {
        out[col * height + row] = in[row * width + col];
        // reads : consecutive col -> consecutive addresses   (coalesced)
        // writes: consecutive col -> addresses height apart  (STRIDED)
    }
}
```

- **Reads:** `in[row*width + col]` — consecutive `col` → consecutive addresses → coalesced.
- **Writes:** `out[col*height + row]` — consecutive `col` → addresses **`height` apart** → strided. This is the villain.

---

## 5. Memory coalescing

**Coalescing** = neighbouring threads in a wavefront accessing **neighbouring** memory addresses, so the hardware combines their requests into **fewer, wider, aligned transactions**.

```text
COALESCED  (few transactions)              STRIDED  (many transactions)
T0 -> addr[k]                              T0 -> addr[k]
T1 -> addr[k+1]                            T1 -> addr[k+stride]
T2 -> addr[k+2]                            T2 -> addr[k+2*stride]
...                                        ...
=> 1-2 wide, aligned transactions          => one transaction per lane
```

Quantify it for a **64-thread CDNA wavefront** (4-byte floats):

| Access pattern | Bytes touched per wavefront | 128-byte transactions | Effective bandwidth |
|----------------|----------------------------|-----------------------|---------------------|
| Contiguous (stride 1) | 64 × 4 = **256 B** | **2** | ~full |
| Stride 4 | 64 × 16 B = 1 KB spread over 4 KB | **64** | ~1/32 |
| Stride `height` (=1024) | 64 × 4 B spread over 256 KB | **64** | catastrophic |

The **work is the same**; only the *access pattern* changed — yet effective bandwidth can drop by 30×. Coalescing is why `threadIdx.x` must map to the contiguous dimension.

---

## 6. The evils of strided access

Strided access (a.k.a. "strided communication" to memory) is not just "a bit slower" — it is pathological:

1. **Transaction explosion.** Each lane touches a different memory region, so the memory controller issues ~64 transactions instead of 1–2. You pay **transaction overhead**, not just bytes.
2. **Effective-bandwidth collapse.** The DRAM burst is wasted on mostly-unused cache lines. A kernel that should run at 5.3 TB/s runs at a fraction of that.
3. **Latency amplification.** More transactions in flight → queues fill → each request waits longer. Since GPUs hide latency with many wavefronts, strided kernels also **starve the latency-hiding pipeline** (Module 2).
4. **Cache thrash.** Strided reads pull whole cache lines but use one element, evicting useful data.
5. **LDS bank conflicts.** The same problem appears on-chip: reading `tile[threadIdx.x][threadIdx.y]` from a `[TILE][TILE]` LDS array makes the 16 lanes hit the same/conflicting banks, serialising the access.
6. **Energy & TLB cost.** Wasted bursts and scattered pages cost power and page-table walks.

**The trap:** the transpose baseline has coalesced *reads* but strided *writes*. A naive "fix" (swapping the loop) just moves the problem to the reads. You cannot fix a transpose by reordering threads alone — you need a staging buffer.

---

## 7. The fix — LDS tiling (stage, then write coalesced)

Load a tile into on-chip **LDS** with coalesced reads, synchronise, then read it back **with swapped indices** and write the transpose row-wise (coalesced writes):

```cpp
#define TILE 16

__global__ void transpose_lds(const float* in, float* out,
                              int width, int height) {
    __shared__ float tile[TILE][TILE + 1];   // +1 padding avoids LDS bank conflicts

    int in_col = blockIdx.x * TILE + threadIdx.x;
    int in_row = blockIdx.y * TILE + threadIdx.y;

    // 1. coalesced global READ into an LDS row
    if (in_col < width && in_row < height)
        tile[threadIdx.y][threadIdx.x] = in[in_row * width + in_col];

    __syncthreads();                          // tile fully loaded

    // 2. swapped block coords -> transposed output
    int out_col = blockIdx.y * TILE + threadIdx.x;
    int out_row = blockIdx.x * TILE + threadIdx.y;

    // 3. read LDS with swapped indices -> coalesced global WRITE
    if (out_col < height && out_row < width)
        out[out_row * height + out_col] = tile[threadIdx.x][threadIdx.y];
}
```

```cpp
dim3 thr_per_blk(TILE, TILE);                 // 16 x 16 = 256 threads
dim3 blk_in_grid((width + TILE - 1) / TILE, (height + TILE - 1) / TILE);
```

- **Coalesced load:** neighbouring threads read neighbouring global addresses into an LDS row.
- **`__syncthreads()`:** every thread waits until the whole tile is staged.
- **Swapped LDS read + row-wise store:** the baseline's strided write becomes a **coalesced global store**.
- **`+1` padding:** shifts each LDS row by one bank so the transposed read hits different banks — no bank conflicts.
- Same work, same number of global loads/stores — only the *pattern* changed.

---

## 8. Summary

| Concept | Rule |
|---------|------|
| 2D grid mapping | `col = blockIdx.x*blockDim.x + threadIdx.x`, `row = blockIdx.y*blockDim.y + threadIdx.y`; `idx = row*width + col` |
| Fast dimension | Map the **contiguous** dimension to `threadIdx.x` |
| Coalescing | Neighbouring lanes → neighbouring addresses → few wide transactions |
| Strided access | 64 transactions instead of 2 → effective bandwidth collapses (~30×) |
| Transpose | Cannot be fixed by thread reordering — stage through **LDS** |
| LDS tiling | Coalesced read → `__syncthreads()` → swapped-index read → coalesced write |
| Bank conflicts | Pad LDS rows (`[TILE][TILE+1]`) |
| Rule of thumb | **Reuse > re-fetch; coalesce > stride** (`VGPRs > LDS > L1 > L2 > Infinity Cache > HBM`) |

**In one sentence:** a 2D grid exists so that `threadIdx.x` walks the contiguous dimension and the wavefront's accesses coalesce — and strided access (the transpose write, an uncoalesced gather, a column-major stride) breaks exactly that, turning 2 wide transactions into 64 and wasting the memory system.

---

## 9. Observing it (Module 5 profiling)

```bash
# Find the hot kernel and its time
rocprofv3 --kernel-trace --stats --output-format csv -- ./app

# Memory evidence: bytes read/written, memory-unit activity, memory stalls
rocprofv3 --pmc <counters> --output-format csv -- ./app
rocprofv3-avail list --pmc
```

Compare the baseline vs LDS-tiled transpose: expect the tiled version to show fewer memory transactions, fewer stalls, and higher effective bandwidth for the **same** number of elements.

---

*See also: [`../module-4-hip-programming/cheatsheet-hip.md`](../module-4-hip-programming/cheatsheet-hip.md) (thread hierarchy, `__syncthreads`, `__shared__`) and [`../module-4-hip-programming/env/src/transpose.hip`](../module-4-hip-programming/env/src/transpose.hip) (runnable baseline + LDS-tiled transpose).*
