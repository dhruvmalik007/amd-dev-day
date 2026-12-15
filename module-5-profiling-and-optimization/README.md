# Module 5 — Profiling and Performance Optimizations

> Condensed module notes from the ROCm Certified Associate (Level 1) slides.
> Deep dive: [`2d-grids-coalescing-and-strided-access.md`](2d-grids-coalescing-and-strided-access.md).
> Full cross-module reference: [`../rocm-certified-associate.md`](../rocm-certified-associate.md).

## Objectives

- **Diagnose bottlenecks** — roofline + `rocprofv3`: distinguish memory- from compute-limited kernels, measure runtime, collect counters.
- **Optimize memory access** — coalesce and tile: LDS tiling so a transpose does coalesced global reads and writes.
- **Tune block size** — sweep SAXPY block sizes and observe how parallelism/resource use affect performance.
- **Evaluate reduced precision** — benchmark FP32 / FP16 / BF16 GEMMs and explain FP32 accumulation.

---

## The roofline model

- **Arithmetic intensity** `I = FLOP / bytes` (bytes moved between HBM and the GPU).
- **Left of the ridge → memory-bound** (HBM bandwidth sets the ceiling).
- **Right of the ridge → compute-bound** (compute throughput sets the ceiling).
- Memory roof = `B × I`; compute roof = peak throughput for the datatype/instruction.

**FP32 SAXPY** (`y = a·x + y`): 2 FLOPs, 12 bytes (read x, read y, write y) → `I ≈ 0.17 FLOP/byte` → **memory-bound**.

**Time view:** `t = max(Q/B, W/P_peak)`; achieved `P = min(B·I, P_peak)`.

| | Memory-bound (left of ridge) | Compute-bound (right of ridge) |
|---|---|---|
| Dominant time | `Q/B` (bytes) | `W/P_peak` (FLOPs) |
| Performance | `B·I` (sloped roof) | `P_peak` (flat roof) |
| Fix | fewer bytes, coalesce, reuse | MFMA, less work, lower precision |

**Ridge point** `I* = P_peak / B`; for MI300X ≈ `163.4 / 5.3 ≈ 30.8 FLOP/byte`.

## Three common bottlenecks

| | Memory-bound | Compute-bound | Overhead-dominated |
|---|---|---|---|
| Ceiling | HBM bandwidth | compute throughput | launch/synchronization |
| Fix | fewer bytes, coalesce, reuse | optimized libs/instructions, less work, lower precision | batch/fuse, fewer launches, more work per launch |

## Profiling with rocprofv3

```bash
# First pass: which kernels consume the time?
rocprofv3 --kernel-trace --stats --output-format csv -- ./app
# Look at: AverageNs, Calls, TotalDurationNs / Percentage

# Second pass: focused counters
rocprofv3 --pmc <selected counters> --output-format csv -- ./app
rocprofv3-avail list --pmc          # counters supported by the GPU
```

- **Compute evidence:** wavefront activity, vector/matrix instruction activity, active-lane utilization.
- **Memory evidence:** bytes read/written, memory-unit activity, memory stalls/wait cycles.
- No single counter proves the bottleneck — interpret timing and several metrics together.

**Decision flow:** 1) profile → 2) is GPU work fragmented (many short kernels/gaps)? yes = overhead-dominated → 3) what sets the ceiling? HBM bandwidth = memory-bound; compute throughput = compute-bound.

---

## Optimize memory access — matrix transpose

- Transpose: `A[row][col] → B[col][row]`; row-major linear index `index = row*width + col`.
- **Baseline:** reads coalesced (`in[row*width+col]`), writes **strided** (`out[col*height+row]` → `height` apart) → many memory transactions.
- **LDS tiling fix:** coalesced read into `__shared__ float tile[TILE][TILE+1]` → `__syncthreads()` → read with swapped indices → coalesced write. The `+1` padding avoids LDS bank conflicts.

→ **Deep dive (2D grid mapping, coalescing, real-world examples):** [`2d-grids-coalescing-and-strided-access.md`](2d-grids-coalescing-and-strided-access.md).

## Tune block size — SAXPY

- SAXPY is bandwidth-bound; the goal is to **approach the memory-bandwidth ceiling**, not speed up arithmetic.
- Sweep threads/block over **64, 128, 256, 512**; record avg kernel time; compute `B_effective = 12N / t_avg` and `BW_utilization = B_effective / B_ceiling`.
- Look for the **bandwidth plateau** — beyond it, larger blocks give little benefit.

## Evaluate reduced precision — mixed-precision GEMM

| Format | Bits | Exp | Frac | Digits |
|--------|------|-----|------|--------|
| FP32 | 32 | 8 | 23 | ~7 |
| FP16 | 16 | 5 | 10 | ~3–4 |
| BF16 | 16 | 8 | 7 | ~2–3 |

- 16-bit operands halve operand traffic and unlock higher-throughput matrix instructions.
- **FP32 accumulation** reduces summation error but cannot recover input rounding loss.
- Experiment: same `M=N=K=2048` GEMM in FP32/FP16/BF16; compare runtime, TFLOP/s (`2·M·N·K/(ms·1e9)`), and relative difference vs FP32. Choose the fastest precision within tolerance.

---

## Module 5 summary

Diagnose first, optimize the dominant limit, measure the result. Use kernel timing + roofline/profiling to find the limit; use LDS tiling for coalesced global access; benchmark block sizes rather than assuming; FP16/BF16 can accelerate GEMM while FP32 accumulation reduces error — measure both throughput and numerical difference.

**Back to:** [Course index](../README.md)
