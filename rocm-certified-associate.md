# ROCm Certified Associate — Course Notes

> **Source:** `~/Downloads/Slides---ROCm-Certified-Associate.pdf` (125 slides)
> **Title:** *ROCm Certification — Level 1: An Introduction to AMD GPUs and ROCm for AI and HPC*
> **Author:** Federico Gasquet (AMD) · AMD Corporate template · created 2026-10-28
> **Certification:** ROCm Certified Associate — Architecture, Programming, and Optimization

These are study notes distilled from the slide deck, organised by the five modules. Command snippets and the "key numbers" section at the end are the most exam-relevant parts.

> **Companion files:** [`terminologies.md`](terminologies.md) (course-wide glossary) · [`module-2-instinct-architecture/wavefronts-and-latency.md`](module-2-instinct-architecture/wavefronts-and-latency.md) (deep dive on wavefronts & latency hiding) · [`module-3-rocm-libraries/`](module-3-rocm-libraries/) (notes + libraries cheatsheet + GEMM deep dive + Lab 3 + lab env) · [`module-4-hip-programming/`](module-4-hip-programming/) (notes + HIP/CUDA-porting cheatsheets + lab env) · [`module-5-profiling-and-optimization/`](module-5-profiling-and-optimization/) (2D grids, coalescing & strided access) · [`pre-requirements.md`](pre-requirements.md).

---

## Course map

| Module | Title | Focus |
|--------|-------|-------|
| 1 | GPUs, ROCm, and HIP | What a GPU is; the ROCm stack; HIP; the four daily tools |
| 2 | AMD Instinct Architecture | Instinct lineage → MI300X → CU → SIMD → MFMA → memory hierarchy; execution model; CDNA vs RDNA |
| 3 | ROCm Libraries and AI Frameworks | Compute libraries, PyTorch on ROCm, RCCL, vLLM |
| 4 | HIP Programming and Porting from CUDA | Host/device programming, vector add, error checking, events, HIPIFY |
| 5 | Profiling and Performance Optimizations | Roofline + rocprofv3, LDS tiling, block-size tuning, FP16/BF16 GEMM |

---

# Module 1 — GPUs, ROCm, and HIP

## 1.1 What is a GPU?

- **GPU = Graphics Processing Unit**, born from graphics (each pixel computed independently = naturally parallel).
- GPUs are *not* fast just because of parallelism — they **hide memory latency by keeping thousands of threads in flight simultaneously**.
- ~2004 GPGPU (researchers adapt the parallel engine) → ~2012 deep learning exploits GPUs → today essentially all AI training and most HPC runs on GPUs.
- The course focuses on **data-centre GPUs (AMD Instinct)**.
- **Economic driver:** 10–100× more compute per dollar and per watt than CPUs for data-parallel workloads.

## 1.2 CPU vs GPU — the fundamental tradeoff

Same silicon area, two design philosophies:

| | CPU — latency optimised | GPU — throughput optimised |
|---|---|---|
| Cores | Few powerful cores, 8–128 | Thousands of simple ALUs |
| Caches | Large (MBs per core) | Small, but massive memory bandwidth |
| Execution | Branch prediction, out-of-order | No branch prediction, in-order |
| Goal | Chase one thread as fast as possible | Parallel throughput |
| Good at | Serial, branchy, irregular code | Data-parallel **SIMT** workloads |
| Example | EPYC 9754 ≈ **18–25 TFLOPS BF16** | MI300X ≈ **1300 TFLOPS FP16/BF16** |

## 1.3 Why GPUs for AI and HPC?

Both workloads expose massive parallel numerical work:
- **AI training/inference:** matrix, convolution, attention, reduction, element-wise ops; many independent calculations; training repeats at scale.
- **HPC:** weather simulation, molecular dynamics, CFD, genomics; huge grids/particle systems with independent updates.

## 1.4 The AMD ROCm software stack

**ROCm = AMD's open software stack for GPU computing** — runtime, compilers, libraries, tools.

Three properties: **open source** (inspect/build/debug/contribute), **CUDA source portability** (HIP + hipify), **deployed at scale** (Azure MI300X, OCI MI355X, El Capitan MI300A, Frontier MI250X).

Layered stack (top → bottom):

```
AI & HPC Applications / AI Ecosystem
  Hugging Face · PyTorch · JAX · TensorFlow · ONNX · Triton · DeepSpeed · vLLM/SGLang
AMD ROCm
  Libraries (Math, ML, CV)  ·  Libraries (Comms, Primitives)  ·  Tools  ·  Compilers  ·  Runtimes
System
  AMD GPU Driver
Hardware
  AMD Instinct  |  AMD Radeon
Supported OS: Ubuntu · Debian · RHEL · Oracle Linux · Rocky Linux · SLES · Windows (limited)
```

**Core components grouped by role:**

| Role | Components |
|------|-----------|
| **ML / CV** | CK · MIGraphX · MIOpen · MIVisionX · RPP · rocAL · rocDecode · rocJPEG · rocPyDecode |
| **COMM** | RCCL · rocSHMEM |
| **MATH** | hipBLAS · hipBLASLt · hipFFT · hipRAND · hipSOLVER · hipSPARSE · rocBLAS · rocFFT · rocSOLVER · rocWMMA · Tensile · hipfort · half |
| **PRIMITIVES** | hipCUB · hipTensor · rocPRIM · rocThrust |
| **TOOLS** | AMD SMI · ROCm SMI · rocminfo · rocprofv3 · Compute Profiler · Systems Profiler · HIPIFY · ROCgdb |
| **COMPILERS** | HIPCC · ROCm compilers · FLANG |
| **RUNTIME** | HIP Runtime |

## 1.5 Releases & compatibility (GPU → architecture → LLVM target)

For a given GPU family the **hardware target is fixed**; ROCm support is **release-specific**.

| Product | Architecture | LLVM target |
|---------|--------------|-------------|
| MI355X · MI350X · MI350P | CDNA 4 | `gfx950` |
| MI325X · MI300X · MI300A | CDNA 3 | `gfx942` |
| MI250X · MI250 · MI210 | CDNA 2 | `gfx90a` |
| MI100 | CDNA 1 | `gfx908` |
| RX 9070/9060 · AI PRO R9700 | RDNA 4 | `gfx1200`/`gfx1201` |
| RX 7900/7800/7700 · PRO W7900/W7800 | RDNA 3 | `gfx1100`/`gfx1101` |

- For MI300X: target `gfx942` at compile time, or `--offload-arch=gfx942` for lower-level build flows.

## 1.6 HIP — Heterogeneous-compute Interface for Portability

- Maintain **one source code base** (`my_kernel.hip`) that compiles for **AMD or NVIDIA** — no `#ifdefs`, no per-vendor branches.
- `hipcc` → AMD: `amdclang++` → AMD ISA; NVIDIA: `nvcc` → PTX.
- **CUDA-like syntax:** `__global__`, `<<<grid,block>>>`, `threadIdx`, `blockIdx`.
- **HIP vs CUDA side by side:** the kernel body is *identical*; only the API prefix differs (`hipMalloc`/`cudaMalloc`, `hipMemcpy`/`cudaMemcpy`, `hipFree`/`cudaFree`). `hipify-perl` (ships with ROCm) renames CUDA APIs automatically.

## 1.7 The four ROCm tools (monitor → query → compile → profile)

| Tool | What it does | When you use it |
|------|--------------|-----------------|
| `amd-smi` | GPU dashboard: temp, clocks, memory, power, utilization | Quick health check — is it busy? overheating? |
| `rocminfo` | Lists GPUs and CPUs: name, CU count, ISA, wavefront, clocks | First thing after install — does ROCm see the GPU? |
| `hipcc` | HIP compiler — auto-detects GPU, emits native code | Every compile: `hipcc -O3 -o out in.hip` |
| `rocprofv3` | Kernel times, HW counters, occupancy metrics | Profiling: `rocprofv3 --stats --kernel-trace -- ./app` |

**Module 1 summary:** GPUs are throughput-optimised hardware (order-of-magnitude speedups on data-parallel work); ROCm is AMD's open stack of drivers/tools/APIs; HIP is AMD's portable C++ runtime API + kernel language; the four tools cover monitor/query/compile/profile.

---

# Module 2 — AMD Instinct Architecture

## 2.1 AMD Instinct lineage

Each CDNA generation roughly doubles peak AI throughput, expands memory/bandwidth, and evolves precision support. Now on an **annual cadence**.

| Gen | Year | Highlight | Peak specs (with sparsity) |
|-----|------|-----------|----------------------------|
| MI25/MI50 | 2017–18 | GCN — vector compute begins | — |
| MI100 | 2020 | CDNA 1 — first matrix cores | — |
| MI200 | 2021 | CDNA 2 — multi-die, strong FP64 | — |
| MI300/325 | 2023–24 | CDNA 3 — 3D chiplets, FP8 | MI300X: **192 GB HBM3, 5.3 TB/s, ~5.2 PFLOPS FP8** · MI325X: 256 GB HBM3E, 6.0 TB/s, ~5.2 PFLOPS FP8 |
| MI350/355 | 2025 | CDNA 4 — FP6/FP4 | **288 GB HBM3E, 8.0 TB/s, ~10 PFLOPS FP8, ~20 PFLOPS FP4** |
| MI400 | H2 2026 | CDNA Next — HBM4, UALink, 2 nm | **432 GB HBM4, 19.6 TB/s, ~20 PFLOPS FP8, ~40 PFLOPS FP4** |
| MI500 | 2027 | — | — |

## 2.2 MI300X — package → XCD → Compute Unit

- **Full package** = 8 XCDs + 8 HBM3 stacks + PCIe 5 + Infinity Fabric + Infinity Cache.
- **192 GB HBM3** across 8 stacks.
- **256 MB Infinity Cache** on the I/O dies.
- **XCD (Accelerator Complex Die)** = 38 CUs + 4 MB L2. **304 active CUs total** (8 × 38).
- **One CU** = **4 SIMDs × 16 ALUs (64 ALUs)** + **MFMA** (matrix engine) + **LDS (64 KB)** + **L1 (32 KB)** + register file + scalar unit.

## 2.3 SIMD unit — the CU's vector engine

- Each SIMD is **16 lanes wide**, one lane = one ALU.
- One CU = 4 SIMDs × 16 lanes = **64 ALUs**.
- All 16 lanes run the **same instruction on 16 different data elements**.

## 2.4 MFMA — one instruction, one full matrix tile

- **Matrix Fused Multiply-Add**: one instruction computes a full tile `D = A×B + C`.
- Runs on **Matrix Cores — 4 per CU, one per SIMD**, sharing the vector registers.
- **70–90% of AI compute is GEMM**; `rocBLAS`/`MIOpen` use MFMA automatically.
- Example: `V_MFMA_F32_16x16x16_F16` — FP16 inputs, FP32 accumulate. One instruction replaces ~**4,000 scalar FMAs** for a 16×16 tile.
- MFMA comes in several tile shapes (16×16, 32×32, …).

## 2.5 Memory hierarchy (MI300X)

Bandwidth climbs and latency drops the closer data sits to the CU:

| Level | Capacity | Bandwidth | Latency |
|-------|----------|-----------|---------|
| **Registers (VGPRs)** | up to 256 VGPRs/thread | ~100s TB/s | ~0 cycles |
| **LDS (shared memory)** | 64 KB per CU | ~10s TB/s | ~tens of cycles |
| **L1 cache** | 32 KB per CU | ~10s TB/s | ~tens of cycles |
| **L2 cache** | 4 MB per XCD (32 MB total) | ~34 TB/s | ~hundreds of cycles |
| **Infinity Cache** | 256 MB | ~17 TB/s | ~hundreds (> L2) |
| **HBM (global)** | 192 GB | ~5.3 TB/s | ~hundreds (slowest) |

- **Rule of thumb:** `VGPRs > LDS > L1 > L2 > Infinity Cache > HBM` — keep hot data as close to the CU as possible.
- **Reuse > re-fetch:** hold values in registers (tiling), stage shared data in LDS, or let caches catch the rest.

## 2.6 GPU programming and execution model

- **Kernel:** a function written to execute on the GPU; launching it creates thousands of threads processing different data.
- **SPMD (Single Program, Multiple Data):** the same kernel runs across many threads, each on its own data. `thread i → c[i] = a[i] + b[i]`, with `i = blockIdx.x * blockDim.x + threadIdx.x`.

**Thread hierarchy → hardware mapping:**

```
GRID  (array of blocks)
 └─ BLOCK  (up to 1024 threads)
     └─ WAVEFRONT  (64 threads, executed in lockstep on hardware)
         └─ SIMD  (16 lanes; 64 threads → 4 cycles)
```

## 2.7 SIMT — the GPU execution model

- **SIMT = Single Instruction, Multiple Threads** — one instruction carried out in lockstep by 64-thread wavefronts.
- MI300X = 304 CUs × 64 ALUs ≈ **20,000 threads executing simultaneously**.
- The 64 threads **share one program counter** → the wavefront advances one instruction at a time.
- **Branches:** when threads diverge on `if/else`, the hardware **masks inactive lanes** automatically.

## 2.8 Wavefronts & latency hiding

- A wavefront = 64 threads in lockstep on **one SIMD** (16 lanes → 4 cycles per instruction).
- **On memory stall:** when wavefront A stalls on HBM, the scheduler switches to wavefront B the next cycle — **zero context-switch cost**.
- Each **CDNA 3 CU keeps up to 32 wavefronts in flight** — the depth of the latency-hiding pipeline.
- Why thousands of threads: **not for parallelism alone** — GPUs need many wavefronts ready so the CU is never idle while memory is in flight.

## 2.9 CDNA vs RDNA

Two architectures, **same HIP source** (hipcc reads the target `gfx` code to pick opcodes):

| | **CDNA** — AMD Instinct (data centre) | **RDNA** — AMD Radeon (workstation/graphics) |
|---|---|---|
| Wavefront | 64 threads | 32 threads |
| Matrix | MFMA (dedicated matrix cores) | WMMA (AI accelerators) |
| Memory | HBM | GDDR |
| Graphics HW | None | Rasterizers, ray tracing, display outputs |
| gfx codes | `gfx90a`, `gfx942`, `gfx950` | `gfx1100`, `gfx1201` |
| GPUs | MI250X, MI300X, MI355X | RX 7900 XTX, Radeon AI Pro R9700 |

**Workstation → data centre (per GPU):** Instinct MI355X has ≈**9× the memory**, ≈**12× the bandwidth**, ≈**13× the FP16 throughput** of Radeon AI Pro R9700, and Infinity Fabric lets a whole node act as one accelerator.

| | Radeon AI Pro R9700 (RDNA 4) | Instinct MI355X (CDNA 4) |
|---|---|---|
| Memory | 32 GB GDDR6 | 288 GB HBM3E |
| Bandwidth | 640 GB/s | 8 TB/s |
| FP16 (matrix) | 191 TFLOPS | 2.5 PFLOPS |
| Scales to | Multiple cards over PCIe | 8-GPU nodes · Infinity Fabric |

**Module 2 summary:** MI100→MI400 adds compute/memory/precisions annually; a CU is 4 SIMDs (64 ALUs) + MFMA; memory runs registers → caches → HBM; code maps grid → block → wavefront → SIMD; many resident wavefronts hide latency; CDNA = Instinct, RDNA = Radeon, one ROCm stack.

---

# Module 3 — ROCm Libraries and AI Frameworks

## 3.1 Where libraries sit in the stack

```
Your Application (PyTorch / JAX / TensorFlow / your code)
HIP Runtime (C++ runtime API)
ROCm Libraries (rocBLAS, MIOpen, rocFFT, …)
HSA Runtime + amdgpu Driver
AMD Instinct GPU Hardware (CUs · MFMA engines · HBM · Infinity Fabric)
```

## 3.2 Compute libraries — map your workload

| Library | What it does | Where it's used |
|---------|--------------|-----------------|
| `rocBLAS` / `hipBLASLt` | Dense linear algebra (GEMM) | Much of modern AI computation |
| `MIOpen` | Deep-learning primitives (convolution) | CNN convolution layers |
| `rocFFT` | 1D/2D/3D FFTs | Signal processing, spectral methods, physics |
| `rocSOLVER` | Matrix factorisations and solvers | Scientific computing, PCA, regression |
| `rocRAND` | Pseudo- and quasi-random numbers | Simulation, sampling, Monte Carlo |
| `rocSPARSE` | Sparse matrix/vector ops | Scientific solvers, graph workloads, sparse data |
| `rocPRIM` / `hipCUB` | Parallel primitives (scan, sort) | Custom kernel building blocks |

## 3.3 rocBLAS / hipBLASLt — dense linear algebra

- BLAS levels: **L1** vector–vector (AXPY, DOT, SCAL, NRM2) · **L2** matrix–vector (GEMV, TRSV) · **L3** matrix–matrix (GEMM, TRSM).
- **GEMM:** `D = α·A·B + β·C` (= A·B when α=1, β=0). In every linear layer, attention head, and many convolutions.
- **Why fast:** calls the **MFMA** matrix engine; tile sizes selected per CDNA generation to maximise LDS reuse and saturate MFMA; software pipeline depth tuned to hide memory latency.
- **hipBLASLt** is GEMM-focused: programmable layouts/types/heuristics, **fused bias + activation**, **FP8 on CDNA 3+**: `Y = Activation(α·A·B + β·C + bias)`.

## 3.4 MIOpen — deep-learning primitives

- AMD's analog to **cuDNN**; used by **PyTorch** under the hood for conv & batch-norm.
- **Multi-algorithm dispatch** (Winograd · GEMM · direct · implicit-GEMM, picked per shape), **two-tier autotune** (`FindDb` + `PerfDb`), **multi-precision** (fp32/fp16/bf16/int8), **operator fusion** (conv + bias + activation in a single kernel).
- Ops: convolution, batch norm, pooling, activations (ReLU, GELU), RNN/LSTM/GRU, softmax.
- **Fusion matters:** without fusion `conv → HBM → bn → HBM → relu`; with fusion `conv+bn+relu` (less off-chip memory traffic, no extra kernel-launch overhead).
- **Autotune — learn once, reuse later:** `FindDb` (which solution) · `PerfDb` (how tuned: tile/block size) · kernel cache (already compiled). Flow: `PyTorch conv2d(x,w)` → build problem → FindDb hit? → PerfDb → kernel cache hit? → launch; else try candidates, tune, compile, save.

## 3.5 rocFFT, rocSOLVER, rocRAND, rocSPARSE, rocPRIM

- **rocFFT:** time → frequency. 1D/2D/3D arbitrary lengths, real & complex (R2C/C2R/C2C), batched (N signals at once), FP16/FP32/FP64. Used in signal processing, physics simulations, medical imaging (MRI).
- **rocSOLVER decompositions:**
  - **LU** `A = L·U` → general linear systems `A·x = b`
  - **Cholesky** `A = L·Lᵀ` → SPD systems, normal equations, GPs (half the work of LU)
  - **QR** `A = Q·R` → least squares, regression, over-determined systems
  - **SVD** `A = U·Σ·Vᵀ` → PCA, low-rank approximation, recommenders, denoising
  - **Eigenvalue** `A·v = λ·v` → spectral analysis, PageRank, stability, dynamics
- **rocRAND — two families:**
  - **PRNG (pseudo-random):** deterministic algorithm + seed → reproducible sequence. XORWOW, MT19937, MTGP32, Philox, MRG32K3A/MRG31K3P, LFSR113, ThreeFry. For simulation, sampling, stochastic ML kernels.
  - **QRNG (quasi-random, *not* quantum):** low-discrepancy, uniform fill, no seed, indexed by dimension and offset. Sobol32, Sobol64, Scrambled Sobol32/64. For Quasi-Monte Carlo, integration, ray tracing, finance.
- **rocSPARSE:** formats **CSR** (most common, fast SpMV), CSC, COO, ELL, BSR, HYB. Ops: SpMV, SpMM, SpGEMM, SDDMM, sparse solves, format conversion. **Memory example:** a 10,000×10,000 matrix at 0.1% density — dense fp32 = 400 MB vs CSR ≈ 840 KB → **~475× smaller**. Used in GNNs, recommenders, scientific solvers, LLM sparse attention.
- **rocPRIM / hipCUB:** **REDUCE** (tree, O(log N)), **SCAN** (prefix sum), **SORT** (radix/merge, billions of keys/sec), **SELECT** (filter/compact). Also transform, histogram, merge, run-length encoding, partition.

## 3.6 Triton — custom kernels with less code

Python-based kernel DSL for custom and fused GPU kernels:
- `@triton.jit` block-level logic; portable across AMD and NVIDIA (tuning may differ).
- `@triton.autotune` benchmarks supplied configs and picks the best for a shape.
- Used by `torch.compile` (TorchInductor) — on AMD GPUs Triton is a key GPU codegen path.

**Escalation ladder:** 1) `rocBLAS`/`MIOpen`/`hipBLASLt` via `torch.matmul(a,b)` — easiest, limited flexibility → 2) Triton (Python DSL) — fused/custom/portable, still needs kernel thinking → 3) HIP C++ — maximum low-level control, most effort.

## 3.7 PyTorch on ROCm

- Same core PyTorch APIs — **ROCm uses the `torch.cuda` API and the `'cuda'` device string**.
- Full stack: Hardware (MI300X, MFMA, HBM, Infinity Fabric) → HIP/HSA/amdgpu driver → ROCm libraries (rocBLAS, hipBLASLt, MIOpen, RCCL) → PyTorch (torch, autograd, compile) → Ecosystem (HF, vLLM, SGLang, TGI, Lightning).

**Standard training loop** (unchanged on AMD):

```python
import torch, torch.nn as nn
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model     = resnet18().to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_fn   = nn.CrossEntropyLoss()
for epoch in range(num_epochs):
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss    = loss_fn(outputs, labels)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
```

**How PyTorch maps down:** `inputs.to(device)` → `hipMemcpy`; `model(inputs)` → MIOpen + rocBLAS/hipBLASLt GEMMs + HIP kernels; `loss.backward()` → autograd → MIOpen + GEMMs + HIP kernels; `optimizer.step()` → HIP parameter-update kernels (SGD, AdamW).

**`torch.compile()`:** one-line change `model = torch.compile(model)` (default backend = TorchInductor; on AMD emits Triton kernels and calls ROCm libraries). Benefits: **operator fusion**, **fewer launches**, **memory planning**, optional **auto-tune** (`mode="max-autotune"` benchmarks candidate Triton configs per shape).

**Common AI workflows:** train & fine-tune (single/multi-GPU, HF Transformers + PEFT, LoRA/QLoRA, FSDP/DeepSpeed ZeRO/Lightning) · serve (vLLM, SGLang, TGI, OpenAI-compatible APIs, KV-cache, continuous batching, FP8 GEMM on CDNA 3+) · research (Lightning, Hydra, W&B, Diffusers, HF).

## 3.8 RCCL — multi-GPU and multi-node communication

AMD's NCCL counterpart for ROCm GPU collectives in `torch.distributed`, DeepSpeed, Megatron-LM.

| Collective | Meaning | Typical use |
|------------|---------|-------------|
| **All-Reduce** | Every GPU contributes an array; all receive the reduced array | Data-parallel training (gradient sync) |
| **All-Gather** | Each contributes 1 chunk; all receive the concatenation | FSDP / ZeRO-3 (gather sharded params) |
| **Reduce-Scatter** | Reduce across GPUs; each receives 1 reduced chunk | FSDP / ZeRO-3 (reduce and shard gradients) |
| **Broadcast** | One GPU provides an array; all receive it | Initial parameter / state sync |
| **All-to-All** | Each contributes 1 chunk per destination; receives 1 from each | MoE token routing (tokens → expert GPU) |

Hardware mapping (topology-aware): **within a node** via xGMI/Infinity Fabric; **across nodes** via RoCE, InfiniBand, or TCP/IP.

## 3.9 vLLM on ROCm

```bash
# Pull the official ROCm vLLM image
docker pull vllm/vllm-openai-rocm:latest
# Start an OpenAI-compatible server
docker run --rm \
  --group-add=video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --device=/dev/kfd --device=/dev/dri \
  --ipc=host -p 8000:8000 \
  -v /path/to/model:/model \
  vllm/vllm-openai-rocm:latest --model /model
```

- **Direct PyTorch inference:** flexible, general-purpose, custom workflows.
- **vLLM serving:** PagedAttention (KV cache in page-like blocks), continuous batching, quantization (lower precision → less memory), OpenAI-compatible API — for high-throughput concurrent LLM serving.

**Module 3 summary:** use ROCm compute libraries before writing a kernel; use Triton for custom kernels the libraries don't cover; familiar PyTorch calls map down to ROCm libraries + HIP; `torch.compile()` adds Triton fusion; RCCL handles multi-GPU/multi-node collectives; use PyTorch directly for flexible inference or vLLM for LLM serving at scale.

---

# Module 4 — HIP Programming and Porting from CUDA to HIP

## 4.1 Host–device programming

- **Two separate processors, each with its own physical memory** (host DRAM vs device HBM).
- **Separate address spaces:** keep host (`h_X`) and device (`d_X`) copies.
- **Explicit transfer:** data does not move automatically — `hipMemcpy` moves it.
- **Perfectly parallel:** each `C[i] = A[i] + B[i]` is independent. With `N = 2^20`, ~one million elements run across ~one million GPU threads.

## 4.2 Vector addition — the schema

- `C[i] = A[i] + B[i]`; **one thread, one element**; index `i = blockDim.x·blockIdx.x + threadIdx.x`.
- No CPU loop — a kernel launch with one GPU thread per element.

**Host–device workflow:**

1. Host (CPU) memory allocation — `h_A`, `h_B`, `h_C`
2. Host buffer initialisation
3. Device (GPU) memory allocation — `hipMalloc(&d_A, bytes)`
4. Host-to-device transfer — `hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice)`
5. Kernel launch — `vec_add<<<(N+tpb-1)/tpb, tpb>>>(…)`
6. Device-to-host transfer — `hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost)`
7. Verify results
8. Free device and host memory — `hipFree`, `delete[]`

## 4.3 Full vector-add example (from the slides)

```cpp
#include <hip/hip_runtime.h>
#include <stdio.h>

__global__ void vec_add(const float* A, const float* B, float* C, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}

int main() {
    const int N  = 1 << 20;            // 1,048,576 elements
    size_t bytes = N * sizeof(float);  // 4 MiB per vector
    float *h_A = new float[N], *h_B = new float[N], *h_C = new float[N];
    for (int i = 0; i < N; i++) { h_A[i] = i * 1.0f; h_B[i] = i * 2.0f; }

    float *d_A, *d_B, *d_C;
    hipMalloc(&d_A, bytes); hipMalloc(&d_B, bytes); hipMalloc(&d_C, bytes);
    hipMemcpy(d_A, h_A, bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_B, h_B, bytes, hipMemcpyHostToDevice);

    int thr_per_blk = 256;
    int blk_in_grid = (N + thr_per_blk - 1) / thr_per_blk;
    vec_add<<<blk_in_grid, thr_per_blk>>>(d_A, d_B, d_C, N);
    hipMemcpy(h_C, d_C, bytes, hipMemcpyDeviceToHost);

    int errs = 0;
    for (int i = 0; i < N; i++) if (h_C[i] != i * 3.0f) errs++;
    printf("Vector Add: N=%d, Errors=%d - %s\n", N, errs, errs ? "FAIL" : "PASS");

    hipFree(d_A); hipFree(d_B); hipFree(d_C);
    delete[] h_A; delete[] h_B; delete[] h_C;
    return errs ? 1 : 0;
}
```

**Global thread index built-ins** (each is a `dim3` with `.x`, `.y`, `.z`):
- `blockDim` — number of threads per block
- `blockIdx` — index of the block within the grid
- `threadIdx` — local index of the thread within a block

**Worked mapping:** `N=16`, `thr_per_blk=4` → 4 blocks. Local thread 3 in block 2 → global ID `4*2 + 3 = 11`.

**Bounds check:** with `N=15` you still get 4 blocks (ceiling rounding) → thread 15 must be guarded by `if (i < N)`.

## 4.4 Kernel launch syntax

```cpp
kernel_name<<< blocks_in_grid,
               threads_per_block,
               [optional] bytes_of_dynamic_shared_memory,
               [optional] stream_id >>> (ARG1, ARG2, ...);
```

- **2 required** parameters (blocks, threads/block) + **2 optional** (dynamic shared-memory bytes, stream ID; default 0).
- GPU kernel launches are **asynchronous** w.r.t. the host — the host submits and continues without waiting.

## 4.5 HIP error checking

- HIP runtime API calls return a `hipError_t` status.
- **Kernel launches do not return an error directly:**
  - launch errors can be checked immediately with `hipGetLastError()` (returns and clears the last recorded error);
  - execution errors can occur at any time while the kernel runs, so `hipDeviceSynchronize()` (blocks until all previously submitted GPU work completes) is needed to detect them.

```cpp
#define HIP_CHECK(cmd) do {                                 \
    hipError_t e = (cmd);                                   \
    if (e != hipSuccess) {                                  \
        fprintf(stderr, "[HIP_CHECK] %s:%d  %s\n",          \
               __FILE__, __LINE__, hipGetErrorString(e));   \
        exit(EXIT_FAILURE); } } while (0)

HIP_CHECK( hipMalloc(&d_A, bytes) );
vec_add<<<blk_in_grid, thr_per_blk>>>(d_A, d_B, d_C, N);
HIP_CHECK( hipGetLastError() );
HIP_CHECK( hipDeviceSynchronize() );
```

## 4.6 HIP events — timing a kernel (7-step pattern)

1. Create two events (`hipEventCreate`)
2. Record `start` in the kernel's stream
3. Launch the kernel in that stream
4. Record `stop` in the same stream
5. Wait for the stop event (`hipEventSynchronize`)
6. Read elapsed ms (`hipEventElapsedTime`)
7. Destroy both events (`hipEventDestroy`)

```cpp
hipEvent_t start, stop;
hipEventCreate(&start); hipEventCreate(&stop);
hipEventRecord(start, 0);
vec_add<<<grid, block>>>(d_A, d_B, d_C, N);
hipEventRecord(stop, 0);
hipEventSynchronize(stop);
float ms;
hipEventElapsedTime(&ms, start, stop);
printf("vec_add: %.3f ms\n", ms);
hipEventDestroy(start); hipEventDestroy(stop);
```

- **A HIP stream** is an ordered queue of GPU work (kernel launches, memory copies); operations in one stream are processed in submission order, different streams may overlap. `0` = default stream.

## 4.7 Porting from CUDA to HIP — HIPIFY

| | `hipify-perl` | `hipify-clang` |
|---|---|---|
| How | Regex-based translation | Clang-based (parses CUDA as C++) |
| Requires CUDA install? | **No** | **Yes** |
| Handles | Most CUDA APIs, types, keywords, include directives, kernel-launch syntax | Complex C++: templates, namespaces |
| Use when | Common CUDA features, minimal setup preferred | Complex C++, CUDA install available |

**Vector-add port:** `cuda_runtime.h` → `hip/hip_runtime.h`; `cudaMalloc` → `hipMalloc`; `cudaMemcpy` → `hipMemcpy`; `cudaFree` → `hipFree`. **Kernel source and launch syntax remain unchanged.**

```bash
hipify-perl vec_add.cu -o vec_add.hip     # translate CUDA → HIP
hipify-perl -examine vec_add.cu           # report stats without writing output
hipcc -o vec_add vec_add.hip && ./vec_add # build and run
```

After translation: **review, build, test, and tune** the HIP code.

**Module 4 summary:** HIP separates host and device work (host manages memory + launches kernels; GPU runs threads in grids → blocks → wavefronts); vector add shows the runtime workflow (allocate, copy, launch, check, time, verify, clean up); HIPIFY accelerates CUDA-to-HIP porting, then review/build/test/tune.

---

# Module 5 — Profiling and Performance Optimizations

## 5.1 The roofline model

- **Arithmetic intensity** = floating-point work ÷ bytes transferred between HBM and the GPU (FLOP/byte).
- **Left of the ridge point → memory-bound** (HBM bandwidth sets the ceiling).
- **Right of the ridge point → compute-bound** (compute throughput sets the ceiling).
- Memory roof = `B × I` (bandwidth × intensity); compute roof = max throughput for the datatype/instruction path.

**Example — FP32 SAXPY (`y = a·x + y`):**
- FLOPs: 1 multiply + 1 add = **2 FLOPs**
- HBM traffic: read x + read y + write y = **12 bytes**
- Arithmetic intensity: `2 / 12 ≈ 0.17 FLOP/byte` → **left of the ridge → memory-bound**

## 5.2 Three common GPU bottlenecks

| | Memory-bound | Compute-bound | Overhead-dominated |
|---|---|---|---|
| **Ceiling** | HBM bandwidth | Compute throughput | Launch/synchronisation |
| **Roofline** | Left of ridge | Right of ridge | May sit far below; roofline alone doesn't identify it |
| **Optimise** | Move fewer bytes, coalesce, reuse data | Optimised libraries/instructions, less work, lower precision | Batch/fuse small ops, fewer launches/sync, more work per launch |

## 5.3 Profiling — ask a question, then choose metrics

Start with **kernel timing** (which kernels consume meaningful total time?): `AverageNs` (avg time per launch), `Calls` (launch count), `TotalDurationNs` / `Percentage` (contribution to total).

Then collect a focused set:
- **Compute evidence:** wavefront activity, vector/matrix instruction activity, active-lane utilization.
- **Memory evidence:** bytes read/written, memory-unit activity, memory stalls/wait cycles.

```bash
# First pass: identify important kernels
rocprofv3 --kernel-trace --stats --output-format csv -- ./app
# Second pass: collect a focused counter set
rocprofv3 --pmc <selected counters> --output-format csv -- ./app
# See counters supported by the GPU:
rocprofv3-avail list --pmc
```

> No single counter proves the bottleneck — interpret timing and several related metrics together.

## 5.4 How to improve performance (decision flow)

1. **Profile:** `rocprofv3 --kernel-trace --stats -- ./app`
2. **Is GPU work fragmented?** (many short kernels or gaps?) → **yes = overhead-dominated** (batch/fuse work, reduce launches/sync, more work per launch); no → continue.
3. **What sets the ceiling?**
   - **HBM bandwidth** → **memory-bound** (move fewer bytes, coalesce, reuse).
   - **Compute throughput** → **compute-bound** (optimised libs/instructions, less work, lower precision).

## 5.5 Three optimisation strategies (the labs)

| # | Strategy | Example |
|---|----------|---------|
| 01 | Workgroup size and parallelism | SAXPY: sweep block size, observe available wavefronts |
| 02 | Memory access efficiency | Matrix transpose: strided vs coalesced + LDS tiling |
| 03 | Compute throughput and precision | PyTorch GEMM: FP32 vs FP16/BF16 |

## 5.6 Optimise memory access — matrix transpose

- Transpose swaps indices: an M×N matrix becomes N×M; `A[row][col]` moves to `B[col][row]`.
- **Row-major linear index:** `index = row * width + col`.
- **The challenge:** adjacent threads read contiguous elements from an input row but write **strided** elements to an output column — an access mismatch.

**Baseline kernel** (one element per thread, no LDS):

```cpp
__global__ void transpose_baseline(const float* in, float* out, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < width && row < height)
        out[col * height + row] = in[row * width + col];
    // 1. Consecutive col → consecutive input elements (contiguous reads)
    // 2. Consecutive col → output elements height apart (strided writes)
}
```

- **2D grid mapping:** `dim3 thr_per_blk(4, 4)`; `blk_in_grid(ceil(width/4), ceil(height/4))`; global coords `col = blockIdx.x*blockDim.x + threadIdx.x`, `row = blockIdx.y*blockDim.y + threadIdx.y`; bounds check + linear index. (7×7 matrix, 4×4 blocks → 2×2 grid = 8×8 thread space, 15 OOB threads.)

**Memory coalescing:** neighbouring lanes access neighbouring addresses → requests combine into **fewer, wider, aligned transactions** (high efficiency). Strided access spans many regions → lower effective bandwidth.

**LDS staging (optimised):** load each tile into LDS by rows (coalesced read) → `__syncthreads()` → read the same tile with swapped indices → write the transposed tile row-wise (coalesced write).

```cpp
#define TILE 16
__global__ void transpose_optimized(const float* in, float* out, int width, int height) {
    __shared__ float tile[TILE][TILE + 1]; // +1 padding reduces LDS bank conflicts
    int in_col = blockIdx.x * TILE + threadIdx.x;
    int in_row = blockIdx.y * TILE + threadIdx.y;
    if (in_col < width && in_row < height)
        tile[threadIdx.y][threadIdx.x] = in[in_row * width + in_col]; // coalesced read
    __syncthreads();
    int out_col = blockIdx.y * TILE + threadIdx.x;
    int out_row = blockIdx.x * TILE + threadIdx.y;
    if (out_col < height && out_row < width)
        out[out_row * height + out_col] = tile[threadIdx.x][threadIdx.y]; // coalesced write
}
// Launch: dim3 thr_per_blk(TILE, TILE);  // 16 × 16 = 256 threads
```

- `__shared__` allocates one tile per workgroup in on-chip LDS (plain assignments move values — no separate copy API).
- **+1 padding** reduces LDS bank conflicts on the transposed read.

## 5.7 Tune block size — SAXPY

- **SAXPY (`y = a·x + y`)** at I ≈ 0.17 FLOP/byte is **memory-bandwidth-bound**. The task is not to speed up arithmetic but to approach the memory-bandwidth ceiling.

```cpp
__global__ void saxpy(float a, const float* x, float* y, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x; // 1 elem/thread
    if (i < N) y[i] = a*x[i] + y[i];               // 2 reads, 1 write
}
// int thr_per_blk = 256; blk_in_grid = (N + thr_per_blk - 1) / thr_per_blk;
// saxpy<<<blk_in_grid, thr_per_blk>>>(a, d_x, d_y, N);
```

- Naturally coalesced; low arithmetic intensity (data movement dominates).
- **Measure and compute:**

```
1. Measure average time (ns) for SAXPY size N (warm-up loop, then timed loop).
2. Effective Bandwidth (GB/s) = 12N / t_avg(ns)
3. P_measured = B_effective × I_SAXPY = B_effective × 0.17
```

- **Memory-bound ceiling on MI300X:** `P_memory_roof = 5.3 TB/s × 0.17 ≈ 0.88 TFLOP/s` (peak FP32 vector = 163.4 TFLOP/s).
- **Sweep procedure:** keep N/inputs/warm-up/timed launches fixed; test **64, 128, 256, 512** threads/block; record avg kernel time; compute `B_effective = 12N / t_avg` and `BW_utilization = B_effective / B_ceiling`. **Look for the bandwidth plateau** — beyond it, larger blocks give little benefit.

## 5.8 Evaluate reduced precision — mixed-precision GEMM

| Format | Bits | Exponent | Fractional | Decimal digits |
|--------|------|----------|------------|----------------|
| FP32 | 32 | 8 | 23 | ~7 |
| FP16 | 16 | 5 | 10 | ~3–4 |
| BF16 | 16 | 8 | 7 | ~2–3 |

(Each also has one sign bit. **FP16 provides more precision; BF16 preserves FP32's exponent range.**)

- **Why faster:** 16-bit operands use half the storage (less operand traffic) and eligible GEMMs use higher-throughput matrix instructions.
- **The tradeoff:** FP16/BF16 round the inputs; **FP32 accumulation reduces error as products are summed** but cannot recover precision already lost in the inputs.
- **Mixed-precision path:** `A,B: FP16/BF16` → multiply-accumulate with **FP32 accumulator** → store as FP16/BF16 or FP32. Input, accumulation and output precision are separate choices.

**PyTorch benchmark (same M=N=K=2048, three dtypes):**

```python
device = torch.device("cuda")   # ROCm uses PyTorch's CUDA API
M = N = K = 2048
A32 = torch.rand(M, K, device=device)
B32 = torch.rand(K, N, device=device)
C_ref = torch.mm(A32, B32)
for dtype in [torch.float32, torch.float16, torch.bfloat16]:
    A, B = A32.to(dtype), B32.to(dtype)
    warm_up(torch.mm, A, B)
    ms = time_gpu(torch.mm, A, B, repeats=50)     # avg ms/GEMM
    C  = torch.mm(A, B)
    tflops = 2 * M * N * K / (ms * 1e9)
    difference = relative_difference(C.float(), C_ref)
    report(dtype, ms, tflops, difference)
```

- **Choose the fastest precision that stays within the workload's numerical tolerance.**

**Module 5 summary:** diagnose first, optimise the dominant limit, measure the result. Use kernel timing + roofline/profiling to find the limit; use LDS tiling for coalesced global access; benchmark block sizes rather than assuming; FP16/BF16 can accelerate GEMM while FP32 accumulation reduces error — measure both throughput and numerical difference.

---

# Key numbers to remember (exam quick-reference)

**Architecture / hardware**
- MI300X: **192 GB HBM3 · 5.3 TB/s · ~5.2 PFLOPS FP8** · 8 XCDs · **304 active CUs** · 8 HBM stacks · 256 MB Infinity Cache · 4 MB L2 per XCD (32 MB total)
- MI355X: **288 GB HBM3E · 8.0 TB/s · ~10 PFLOPS FP8 / ~20 PFLOPS FP4**
- MI400 (H2 2026): 432 GB HBM4 · 19.6 TB/s · ~20 PFLOPS FP8 / ~40 PFLOPS FP4
- One CU = **4 SIMDs × 16 lanes = 64 ALUs** + MFMA + LDS (64 KB) + L1 (32 KB)
- XCD = 38 CUs + 4 MB L2; package = 8 XCDs
- SIMD = 16 lanes; **wavefront = 64 threads**; block ≤ 1024 threads
- MI300X ≈ 304 CUs × 64 ALUs ≈ **20,000 threads** simultaneously
- Up to **256 VGPRs/thread**; up to **32 wavefronts in flight per CDNA 3 CU**
- MFMA `V_MFMA_F32_16x16x16_F16` ≈ **4,000 scalar FMAs**; **70–90% of AI compute is GEMM**
- CPU vs GPU example: EPYC 9754 ~18–25 TFLOPS BF16 vs MI300X ~1300 TFLOPS FP16/BF16
- R9700 vs MI355X: 32 GB GDDR6 / 640 GB/s / 191 TFLOPS vs 288 GB HBM3E / 8 TB/s / 2.5 PFLOPS; ≈9× memory, ≈12× bandwidth, ≈13× FP16

**LLVM targets:** MI355X/350X/350P `gfx950` · MI325X/300X/300A `gfx942` · MI250X/250/210 `gfx90a` · MI100 `gfx908` · RDNA4 `gfx1200/1201` · RDNA3 `gfx1100/1101`

**Performance**
- SAXPY FP32: **AI ≈ 0.17 FLOP/byte** → memory-bound; `B_eff = 12N / t_avg`; MI300X memory roof ≈ **0.88 TFLOP/s** (peak FP32 vector 163.4 TFLOP/s)
- GEMM: `D = α·A·B + β·C`; `tflops = 2·M·N·K / (ms·1e9)`
- rocSPARSE example: 10k×10k @ 0.1% density → dense 400 MB vs CSR ~840 KB (**~475×**)
- CDNA 3 CU keeps **32 wavefronts** in flight

**Precision:** FP32 (8 exp, 23 frac, ~7 digits) · FP16 (5 exp, 10 frac, ~3–4) · BF16 (8 exp, 7 frac, ~2–3)

**Docker device flags for ROCm GPU access:** `--device=/dev/kfd --device=/dev/dri --group-add video --security-opt seccomp=unconfined --ipc=host`

---

# Command cheat-sheet

```bash
# --- Inspect / monitor ---
rocminfo | grep -m1 gfx      # does ROCm see the GPU? (name, CU count, ISA, wavefront, clocks)
amd-smi                      # GPU dashboard: temp, clocks, memory, power, utilization
rocm-smi                     # (legacy) GPU status

# --- Compile ---
hipcc -O3 -o out in.hip                              # auto-detects GPU, emits native code
hipcc --offload-arch=gfx942 -o out in.hip            # explicit target (MI300X)

# --- Port CUDA → HIP ---
hipify-perl vec_add.cu -o vec_add.hip                # regex-based, no CUDA install
hipify-perl -examine vec_add.cu                      # report stats only
hipify-clang file.cu -o file.hip.cpp                 # clang-based, for complex C++

# --- Profile ---
rocprofv3 --kernel-trace --stats --output-format csv -- ./app   # first pass: find hot kernels
rocprofv3 --pmc <counters> --output-format csv -- ./app         # second pass: focused counters
rocprofv3-avail list --pmc                                       # available counters

# --- PyTorch / ROCm sanity ---
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# --- vLLM serving on ROCm ---
docker pull vllm/vllm-openai-rocm:latest
docker run --rm --group-add=video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --device=/dev/kfd --device=/dev/dri --ipc=host -p 8000:8000 \
  -v /path/to/model:/model vllm/vllm-openai-rocm:latest --model /model
```

---

*Notes transcribed from the AMD ROCm Certified Associate (Level 1) slide deck. All figures are from the slides; note that some slide values are peak/theoretical and labelled as such (e.g. memory-hierarchy bandwidths and latencies are rough estimates).*
