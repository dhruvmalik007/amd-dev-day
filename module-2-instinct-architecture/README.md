# Module 2 — AMD Instinct Architecture

> Condensed module notes from the ROCm Certified Associate (Level 1) slides.
> Deep dive: [`wavefronts-and-latency.md`](wavefronts-and-latency.md).
> Full cross-module reference: [`../rocm-certified-associate.md`](../rocm-certified-associate.md).

## Objectives

- **AMD Instinct** — the Instinct lineage, the MI300 package down to one Compute Unit, and the on-chip memory hierarchy from registers to HBM.
- **GPU programming & execution model** — how code maps to the chip: grid → block → wavefront → SIMD; the SIMT model; how wavefronts hide memory latency.
- **CDNA vs RDNA** — one architecture for data-centre compute, one for professional/consumer compute and graphics; same HIP source compiles for both.

---

## AMD Instinct lineage

Each CDNA generation roughly doubles peak AI throughput, expands memory/bandwidth, and evolves precision support — now on an **annual cadence**.

| Gen | Year | Highlight | Peak specs (with sparsity) |
|-----|------|-----------|----------------------------|
| MI25/MI50 | 2017–18 | GCN — vector compute begins | — |
| MI100 | 2020 | CDNA 1 — first matrix cores | — |
| MI200 | 2021 | CDNA 2 — multi-die, strong FP64 | — |
| MI300/325 | 2023–24 | CDNA 3 — 3D chiplets, FP8 | MI300X: **192 GB HBM3, 5.3 TB/s, ~5.2 PFLOPS FP8** |
| MI350/355 | 2025 | CDNA 4 — FP6/FP4 | **288 GB HBM3E, 8.0 TB/s, ~10 PFLOPS FP8 / ~20 FP4** |
| MI400 | H2 2026 | CDNA Next — HBM4, UALink, 2 nm | **432 GB HBM4, 19.6 TB/s, ~20 PFLOPS FP8 / ~40 FP4** |

## MI300X — package → XCD → Compute Unit

- **Full package** = 8 XCDs + 8 HBM3 stacks + PCIe 5 + Infinity Fabric + Infinity Cache.
- **192 GB HBM3**, **256 MB Infinity Cache** on the I/O dies.
- **XCD** = 38 CUs + **4 MB L2**; **304 active CUs total**.
- **One CU** = **4 SIMDs × 16 ALUs (64 ALUs)** + **MFMA** + **LDS (64 KB)** + **L1 (32 KB)** + register file + scalar unit.

## SIMD unit and MFMA

- **SIMD** = 16 lanes wide, one lane = one ALU; 4 SIMDs per CU = 64 ALUs.
- **MFMA** (Matrix Fused Multiply-Add): one instruction computes a full tile `D = A×B + C`; 4 matrix cores per CU (one per SIMD). Example `V_MFMA_F32_16x16x16_F16` (FP16 in, FP32 accumulate) replaces ~4,000 scalar FMAs.
- **70–90% of AI compute is GEMM**; `rocBLAS`/`MIOpen` use MFMA automatically.

## Memory hierarchy (MI300X)

| Level | Capacity | Bandwidth | Latency |
|-------|----------|-----------|---------|
| Registers (VGPRs) | up to 256/thread | ~100s TB/s | ~0 cycles |
| LDS (shared) | 64 KB / CU | ~10s TB/s | ~tens of cycles |
| L1 | 32 KB / CU | ~10s TB/s | ~tens of cycles |
| L2 | 4 MB / XCD (32 MB) | ~34 TB/s | ~hundreds |
| Infinity Cache | 256 MB | ~17 TB/s | ~hundreds (> L2) |
| HBM (global) | 192 GB | ~5.3 TB/s | ~hundreds (slowest) |

**Rule of thumb:** `VGPRs > LDS > L1 > L2 > Infinity Cache > HBM` — keep hot data close to the CU; **reuse > re-fetch**.

---

## Execution model

- **SPMD:** same kernel, many threads, each on its own data: `i = blockIdx.x*blockDim.x + threadIdx.x`.
- **Thread hierarchy → hardware:** `GRID` → `BLOCK` (≤1024 threads) → `WAVEFRONT` (64 threads lockstep) → `SIMD` (16 lanes; 64 threads = 4 cycles).
- **SIMT:** one instruction issued to a 64-thread wavefront; shared program counter; branches mask inactive lanes.
- MI300X ≈ 304 CUs × 64 ALUs ≈ **20,000 threads** simultaneously.
- **Latency hiding:** when a wavefront stalls on HBM, the scheduler switches to a ready wavefront next cycle at **zero context-switch cost**; up to **32 wavefronts in flight per CDNA 3 CU**. Not for parallelism alone — GPUs need many ready wavefronts so the CU is never idle.

→ **Deep dive with edge cases:** [`wavefronts-and-latency.md`](wavefronts-and-latency.md).

## CDNA vs RDNA

| | CDNA — Instinct (data centre) | RDNA — Radeon (workstation/graphics) |
|---|---|---|
| Wavefront | 64 threads | 32 threads |
| Matrix | MFMA | WMMA |
| Memory | HBM | GDDR |
| Graphics HW | none | rasterizers / RT / display |
| gfx codes | `gfx90a`, `gfx942`, `gfx950` | `gfx1100`, `gfx1201` |

Same HIP source, different machine code (`hipcc` reads the target `gfx`). Per GPU, MI355X has ≈9× memory, ≈12× bandwidth, ≈13× FP16 throughput of a Radeon AI Pro R9700.

---

## Module 2 summary

MI100→MI400 adds compute/memory/precisions annually; a CU is 4 SIMDs (64 ALUs) + MFMA; memory runs registers → caches → HBM; code maps grid → block → wavefront → SIMD; many resident wavefronts hide latency; CDNA = Instinct, RDNA = Radeon, one ROCm stack.

**Next:** [Module 3 — ROCm Libraries and AI Frameworks](../module-3-rocm-libraries/README.md)
