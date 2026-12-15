# Wavefronts & Latency Hiding — In Depth

## What Is a Wavefront?

A **wavefront** is the fundamental hardware scheduling unit of execution on an AMD GPU:

- **CDNA (AMD Instinct):** **64 threads** executed in lockstep on a single SIMD unit (`wave64`).
- **RDNA (AMD Radeon):** **32 threads** executed in lockstep (`wave32`).

### Mapping Wavefronts to Compute Unit Hardware (MI300X / CDNA 3)

On AMD Instinct (CDNA), a **Compute Unit (CU)** contains:

- **4 SIMD units** (the vector engine)
- **16 lanes (ALUs) per SIMD unit** → `4 SIMDs × 16 lanes = 64 ALUs per CU`
- **MFMA matrix engine** (4 matrix cores per CU, one per SIMD, sharing vector registers)
- **Scalar unit**, **Register file** (up to 256 VGPRs per thread), **64 KB LDS** (shared memory), and **32 KB L1 cache**

Because each SIMD unit is **16 lanes wide** and a CDNA wavefront is **64 threads wide**:

- Executing **one instruction** for a 64-thread wavefront on one SIMD takes **4 cycles** (`16 lanes per cycle × 4 cycles = 64 threads`).
- On an **MI300X** (`8 XCDs × 38 active CUs per XCD = 304 active CUs total`), `304 CUs × 64 ALUs` gives roughly **20,000 threads executing simultaneously**.
- Each **CDNA 3 CU** can keep **up to 32 wavefronts in flight** across its 4 SIMDs.

---

## SIMT and `grid → block → wavefront → SIMD`

### SPMD vs. SIMT

- **SPMD (Single Program, Multiple Data):** The programming model you write in. You write one GPU kernel function, and launching it creates thousands of threads that each run on different data elements (e.g., `i = blockIdx.x * blockDim.x + threadIdx.x; c[i] = a[i] + b[i];`).
- **SIMT (Single Instruction, Multiple Threads):** The hardware execution model. Threads are grouped into 64-thread wavefronts (on CDNA) that share **one program counter (PC)** and advance in lockstep, one instruction at a time—each thread operating on its own data in its own registers.
- **Branch divergence:** When threads within a wavefront take different paths on an `if`/`else`, the hardware **automatically masks inactive lanes** while executing each path.

### Thread Hierarchy Mapping

| Level | Scope / Size | Hardware Mapping (CDNA) |
| :--- | :--- | :--- |
| **Grid** | Array of blocks launched by host | Distributed across all active CUs (e.g., 304 CUs on MI300X) |
| **Block** | Up to **1024 threads** | Assigned to a CU; split into 64-thread wavefronts |
| **Wavefront** | **64 threads** in lockstep | Scheduled onto **one SIMD** unit (up to 32 wavefronts in flight per CDNA 3 CU) |
| **SIMD** | **16 lanes** (1 lane = 1 ALU) | Runs 16 threads per cycle → **4 cycles** per instruction for 64 threads |

---

## Memory Hierarchy & Latency Hiding

On-chip memory delivers roughly **10× or more** higher bandwidth and far lower latency than global HBM. When a thread's data is not on-chip, it must fetch from HBM, incurring hundreds of cycles of latency.

### MI300X Memory Hierarchy

| Level | Capacity (MI300X) | Bandwidth | Latency |
| :--- | :--- | :--- | :--- |
| **Registers (VGPRs)** | Up to 256 VGPRs/thread | ~100s of TB/s *(est.)* | ~0 cycles *(est.)* |
| **LDS (shared memory)** | 64 KB per CU | ~10s of TB/s *(est.)* | ~tens of cycles *(est.)* |
| **L1 Cache** | 32 KB per CU | ~10s of TB/s *(est.)* | ~tens of cycles *(est.)* |
| **L2 Cache** | 4 MB per XCD (32 MB total) | ~34 TB/s | ~hundreds of cycles |
| **Infinity Cache** | 256 MB (on I/O dies) | ~17 TB/s | ~hundreds of cycles (> L2) |
| **HBM (global memory)** | 192 GB (8 stacks) | ~5.3 TB/s | ~hundreds of cycles (slowest) |

*(Capacities and L2 / Infinity Cache / HBM bandwidths are AMD specs for MI300X; register, LDS, and L1 bandwidths and latencies are rough estimates.)*

### How Wavefronts Hide Latency

- **One wavefront issues at a time per SIMD.**
- **Switch on stall:** When the currently running wavefront stalls waiting on HBM, the hardware scheduler switches to another **ready** wavefront on the **next cycle**.
- **Zero context-switch cost:** Switching is free because every resident wavefront already holds its own state in the CU's register file (VGPRs) and LDS—nothing is saved or restored to memory.
- **Why GPUs need thousands of threads:** Not for parallelism alone, but to keep enough wavefronts resident (up to **32 per CDNA 3 CU**) so the SIMD is never idle while HBM requests are in flight.

### Worked Example: Three Wavefronts (`A`, `B`, `C`) on One SIMD

Suppose three wavefronts (**WF A**, **WF B**, **WF C**) are resident on **SIMD 0**.

Simplified issue-slot timeline (one *instruction issue* per row step; a real wavefront instruction occupies the SIMD for 4 cycles — 16 lanes/cycle × 4 = 64 threads):

| Cycle | SIMD 0 issues | WF A | WF B | WF C |
| :---: | :---: | :--- | :--- | :--- |
| 0 | **A** | `running` | `ready` | `ready` |
| 1 | **B** (A stalled) | `stalled on HBM` | `running` | `ready` |
| 2 | **C** (B stalled) | `stalled on HBM` | `stalled on HBM` | `running` |
| 3 | **C** | `ready` (A's data arrived) | `stalled on HBM` | `running` |
| 4 | **A** (C done) | `running` | `ready` (B's data arrived) | `done` |
| 5 | **B** | `done` | `running` | `done` |
| 6 | — | `done` | `done` | `done` |

1. **Cycle 0:** **WF A** is `running` on SIMD 0. **WF B** and **WF C** are `ready` (waiting for an issue slot).
2. **Cycle 1:** **WF A** issues an HBM load and becomes `stalled on HBM`. In the **next cycle**, with zero context-switch cost, the scheduler issues **WF B** instead. **WF C** remains `ready`.
3. **Cycle 2:** **WF B** hits an HBM load and becomes `stalled on HBM`. The scheduler immediately issues **WF C**.
4. **Cycle 3:** **WF C** continues running; **WF A**'s HBM data arrives, so **WF A** becomes `ready` again.
5. **Cycle 4:** **WF C** finishes (`done`), freeing the slot for **WF A**, which resumes. **WF B**'s HBM data arrives (`ready`).
6. **Cycle 5–6:** **WF A** completes, then **WF B** runs and completes.

Result: SIMD 0 stays busy issuing instructions from **A**, **B**, and **C** instead of sitting idle for the hundreds of cycles each HBM access takes. Notice that the *total* HBM latency is unchanged — hiding latency does not make memory faster, it only keeps the execution units fed. With only one resident wavefront (`A` alone), cycles 1–3 would be completely idle.

---

## Edge Cases

### 1. Tail / partial wavefronts

- **What happens:** When the problem size `N` is not a multiple of 64 (or of `blockDim.x`), the final wavefront in the grid has active threads for `i < N` and inactive (masked) lanes for `i >= N`.
- **Why:** Wavefronts always execute in fixed units of 64 threads on CDNA. Bounds checks mask off out-of-range lanes, but the SIMD still spends 4 cycles per instruction on that wavefront.
- **Example:** With `N = 100` and `blockDim.x = 64`, block 0 runs 64 active threads, while block 1's single wavefront has `36` active threads (`64..99`) and `28` masked lanes (`100..127`).
  ```cpp
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
      c[i] = a[i] + b[i];
  }
  ```
- **Fix:** When possible, pad arrays/dimensions to a multiple of 64, or ensure `N` is large enough that a single partial wavefront is negligible.

### 2. Insufficient occupancy

- **What happens:** Too few wavefronts are resident per CU (far below the 32-wavefront depth on CDNA 3), so when wavefronts stall on HBM, no ready wavefronts are available and the SIMD stalls.
- **Why:** Occupancy is limited by a small grid, high per-thread register usage (up to 256 VGPRs/thread), or large per-block LDS allocations (out of 64 KB per CU).
- **Example:** Launching 1 block of 64 threads per CU leaves 31 of the 32 wavefront slots empty; a single HBM stall leaves the SIMD idle for ~hundreds of cycles.
- **Fix:** Launch enough threads/blocks to populate multiple wavefronts per CU, and reduce per-thread VGPR or per-block LDS consumption so more wavefronts fit concurrently.

### 3. Uniform memory stall

- **What happens:** Every resident wavefront on a SIMD/CU stalls on HBM at the same time. Even with high occupancy, the SIMD goes idle.
- **Why:** Latency hiding requires *ready* wavefronts to switch to. In a memory-bound kernel where all wavefronts immediately issue HBM loads (~5.3 TB/s, ~hundreds of cycles), all 32 wavefronts can end up waiting on HBM simultaneously.
- **Example:** A streaming kernel that repeatedly re-fetches values from global HBM instead of keeping them on-chip:
  ```cpp
  // Re-fetching from HBM on every iteration instead of tiling into registers/LDS
  for (int k = 0; k < K; ++k) {
      sum += A[row * K + k] * B[k * N + col];
  }
  ```
- **Fix:** Follow `REUSE > RE-FETCH` and `VGPRs > LDS > L1 > L2 > Infinity Cache > HBM`: tile data in VGPRs, stage shared tiles in LDS (64 KB/CU), or use `rocBLAS` / `MIOpen` (which use MFMA and on-chip tiling automatically).

### 4. Branch divergence within a wavefront

- **What happens:** Threads in a 64-thread wavefront take different branches of an `if`/`else`, causing the hardware to mask inactive lanes and execute both branches serially.
- **Why:** All 64 threads in a wavefront share a single program counter (PC) and must advance in lockstep.
- **Example:** If 1 thread enters the `if` block and 63 threads enter `else`, the `if` path runs with 63/64 lanes masked off, and then the `else` path runs with 1/64 lane masked off—wasting up to **63/64** of the wavefront during the divergent branch:
  ```cpp
  if (threadIdx.x == 0) {
      heavy_work(); // 63 of 64 lanes sit masked and idle
  } else {
      other_work(); // lane 0 sits masked and idle
  }
  ```
- **Fix:** Group data/work so all 64 threads in a wavefront follow the same control-flow path, or replace short branches with branchless arithmetic.

### 5. Divergence + uncoalesced memory

- **What happens:** Divergent or strided threads within a wavefront access scattered HBM addresses, generating many separate memory transactions and severely underutilising HBM bandwidth.
- **Why:** When 64 threads access non-contiguous addresses, hardware cannot combine them into a single contiguous memory fetch, multiplying the number of ~hundreds-of-cycles HBM requests.
- **Example:**
  ```cpp
  // Adjacent threads jump by stride, scattering accesses across HBM
  float val = a[i * stride];
  ```
- **Fix:** Lay out arrays so adjacent threads (`threadIdx.x`) read/write contiguous addresses, and stage non-contiguous reuses through LDS (64 KB/CU).

### 6. `__syncthreads()` barrier stalls

- **What happens:** Faster wavefronts in a block arrive at `__syncthreads()` and sit idle waiting for slower wavefronts in the same block.
- **Why:** `__syncthreads()` requires every wavefront in the block (up to 1024 threads = up to 16 wavefronts of 64 threads) to reach the barrier before any can continue. If one wavefront stalls on HBM or has heavier branch work, the other wavefronts in that block are blocked from being `ready`.
- **Example:**
  ```cpp
  lds_buf[threadIdx.x] = load_data(); // One wavefront stalls longer on HBM
  __syncthreads();                    // All other wavefronts in the block wait here
  ```
- **Fix:** Balance work evenly across threads in a block, avoid oversized blocks where many wavefronts block each other, and keep multiple independent blocks resident per CU so the scheduler can switch to another block's wavefronts.

### 7. Wavefront size: CDNA `wave64` vs RDNA `wave32`

- **What happens:** The same HIP source compiles for both CDNA and RDNA (`hipcc` selects opcodes from the target `gfx` code), but executes with **64-thread** wavefronts on CDNA (`gfx90a`, `gfx942`, `gfx950`) and **32-thread** wavefronts on RDNA (`gfx1100`, `gfx1201`).
- **Why:** Code that hardcodes a wavefront size of `64` (e.g., in reductions or block-sizing math) wastes half a wavefront or breaks assumptions when compiled for RDNA `wave32`.
- **Example:**
  ```cpp
  // Assumes 64-thread lockstep wavefront; breaks or misaligns on RDNA wave32
  constexpr int WAVE_SIZE = 64;
  ```
- **Fix:** Avoid hardcoding `64` or `32` in HIP kernels; write wavefront-size-agnostic logic and tune block sizes per target `gfx` architecture.

### 8. Occupancy limits

- **What happens:** Launching blocks whose size or resource footprint prevents the CU from reaching its **32-wavefront** limit leaves hardware capacity unused.
- **Why:** A block is limited to **1024 threads** (16 wavefronts on CDNA), and a CDNA 3 CU is capped at **32 wavefronts** in flight, **256 VGPRs/thread**, and **64 KB LDS/CU**. If a block size does not divide 32 wavefronts evenly—or if VGPR/LDS usage caps the number of resident blocks—slots remain empty.
- **Example:** A block size of `192` threads uses `3` wavefronts (`192 / 64 = 3`). At most `10` blocks (`30` wavefronts) fit in `32` wavefront slots, leaving `2` wavefront slots unused even if VGPRs and LDS allow more.
- **Fix:** Choose block sizes that are multiples of `64` and divide `32` wavefronts cleanly (e.g., `128`, `256`, or `512` threads), and check that VGPR and LDS usage per block allow multiple blocks per CU.

### 9. Zero-work / fully predicated wavefronts

- **What happens:** A wavefront in which *every* thread fails the bounds check (`i >= N`) still occupies a wavefront slot and consumes scheduling cycles on the CU.
- **Why:** Hardware launches complete blocks; if a block contains extra wavefronts beyond `N`, those wavefronts are still created, scheduled, and executed with all 64 lanes masked off.
- **Example:** `N = 2304` needs exactly `9` blocks of `blockDim.x = 256` (`2304 / 256 = 9`). If you instead launch `gridDim.x = 10`, the extra 10th block (block index `9`) runs `4` wavefronts in which every lane fails `i < N` — zero useful work, but it still occupies CU scheduling slots.
- **Fix:** Compute exact grid dimensions so no extra blocks are launched beyond `N`:
  ```cpp
  int blockSize = 256;
  int gridSize  = (N + blockSize - 1) / blockSize;
  ```

### 10. Grid tail effect across CUs

- **What happens:** When the number of blocks in the grid is not a multiple of the GPU's active CU count, the final "wave" of blocks leaves most CUs idle.
- **Why:** An **MI300X** has **304 active CUs**. If each CU runs 1 block at a time and you launch `305` blocks, the first `304` blocks run in parallel, and the `305`th block runs alone on `1` CU while `303` CUs sit idle.
- **Example:** `305` blocks on `304` CUs takes roughly `2×` the time of `304` blocks, despite doing only `0.3%` more work.
- **Fix:** Launch grids with many multiples of the CU count (thousands of blocks) so any final partial wave of blocks is a negligible fraction of total runtime.

---

## How to Observe This

Use `rocprofv3` (Module 5) to measure whether the wavefronts are actually hiding latency. Start with a kernel-timing pass to find the hot kernels, then collect a focused counter set.

```bash
# First pass: which kernels consume the time?
rocprofv3 --kernel-trace --stats --output-format csv -- ./app
# Look at: AverageNs, Calls, TotalDurationNs / Percentage

# Second pass: focused counters
rocprofv3 --pmc <selected counters> --output-format csv -- ./app

# List the counters this GPU supports
rocprofv3-avail list --pmc
```

Map the counters to the concepts in this document:

| Symptom you suspect | Evidence to collect (Module 5 categories) |
| :--- | :--- |
| Too few wavefronts (edge case 2 / 8) | **Wavefront activity** — how much parallel work was dispatched |
| Latency not hidden / all stalled (edge case 3) | **Memory stalls / wait cycles** vs compute activity |
| Divergence or masked lanes (edge cases 1 / 4) | **Active-lane utilisation** — how fully the wavefront lanes participated |
| Uncoalesced traffic (edge case 5) | **Bytes read / written** and **memory-unit activity** |
| Kernel arithmetic intensity | **Vector / matrix instruction activity** vs **memory traffic** |

> No single counter proves the bottleneck — interpret timing and several related metrics together (Module 5).

---

## Rules of Thumb

- **Keep data close to the CU:** `VGPRs > LDS > L1 > L2 > Infinity Cache > HBM`.
- **Reuse, don't re-fetch (`REUSE > RE-FETCH`):** Tile data in VGPRs or stage shared tiles in LDS (64 KB/CU) instead of hitting HBM (~hundreds of cycles).
- **Hide latency with occupancy:** Launch thousands of threads so each CDNA 3 CU can keep many wavefronts in flight (up to 32) and switch on HBM stalls at zero cost.
- **Keep wavefronts uniform:** Avoid branch divergence and uncoalesced HBM accesses within a 64-thread wavefront.
- **Write portable HIP:** The same HIP source compiles via `hipcc` for both CDNA (`wave64`, MFMA, HBM) and RDNA (`wave32`, WMMA, GDDR)—do not hardcode wavefront width `64`.
