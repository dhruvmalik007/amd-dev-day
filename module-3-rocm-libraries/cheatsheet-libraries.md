# ROCm Libraries — Cheatsheet

## rocBLAS / hipBLASLt

**Purpose:** Accelerated dense linear algebra (BLAS standard) and GEMM-focused deep learning kernels.

| Aspect | Details |
| :--- | :--- |
| **Key operations** | **Level 1** (vector–vector): `AXPY`, `DOT`, `SCAL`, `NRM2`<br>**Level 2** (matrix–vector): `GEMV`, `TRSV`<br>**Level 3** (matrix–matrix): `GEMM` (`D = α * A * B + β * C`), `TRSM`<br>**hipBLASLt**: Fused `Y = Activation(α·A·B + β·C + bias)` with programmable layouts/heuristics |
| **Key types / features** | Calls MFMA matrix engines; LDS tile reuse per CDNA generation; tuned software pipeline depth; `hipBLASLt` adds **FP8 on CDNA 3+** |
| **When to use it** | Linear layers, attention heads, and many convolutions; use `hipBLASLt` for fused bias + activation or FP8 on CDNA 3+ |

---

## MIOpen

**Purpose:** Deep learning primitives library (AMD's analog to cuDNN).

| Aspect | Details |
| :--- | :--- |
| **Key operations** | **Convolution** (forward/backward, 2D/3D: Winograd, GEMM, direct, implicit-GEMM), **Batch norm** (train/infer), **Pooling** (max/avg, optional indices), **Activations** (`ReLU`, `GELU` via graph API), **RNN/LSTM/GRU** (fused cells), **Softmax** (standard, log-softmax)<br>**Fusion:** `conv + bias + activation`, `conv + bn + relu` |
| **Key types / autotune** | Precisions: `fp32`, `fp16`, `bf16`, `int8`<br>Two-tier autotune: `FindDb` (selects algorithm) → `PerfDb` (tunes tile/block size) → **Kernel cache** (reuses compiled GPU kernels) |
| **When to use it** | CNN convolutions, batch normalization, pooling, and recurrent layers (invoked automatically by PyTorch `conv2d()`) |

---

## rocFFT

**Purpose:** Fast Fourier Transforms (time domain ↔ frequency domain) in 1D, 2D, and 3D.

| Aspect | Details |
| :--- | :--- |
| **Key operations** | 1D / 2D / 3D arbitrary-length FFTs; Real & Complex (`R2C`, `C2R`, `C2C`); Batched FFTs (process `N` signals simultaneously) |
| **Key types / formats** | `FP16`, `FP32`, `FP64` |
| **When to use it** | Signal processing (audio, radar, telecom), physics simulations (fluid dynamics, electromagnetics), spectral solvers, medical imaging (MRI reconstruction) |

---

## rocSOLVER

**Purpose:** Dense matrix factorizations, linear system solvers, and decompositions.

| Decomposition | Formula & Structure | Solves / Use Cases |
| :--- | :--- | :--- |
| **LU** | `A = L · U` (lower & upper triangular) | General linear systems `A·x = b` |
| **Cholesky** | `A = L · Lᵀ` (SPD matrices; half the work of LU) | Symmetric positive-definite systems, normal equations, GPs |
| **QR** | `A = Q · R` (orthonormal `Q`, upper triangular `R`) | Least squares, regression, over-determined systems |
| **SVD** | `A = U · Σ · Vᵀ` (orthonormal `U`, `Vᵀ`; diagonal `Σ`) | PCA, low-rank approximation/compression, recommenders, denoising |
| **Eigenvalue** | `A · v = λ · v` | Spectral analysis, PageRank, stability, dynamics |

* **When to use it:** Scientific computing, PCA, regression, least squares, and matrix compression.

---

## rocRAND

**Purpose:** Deterministic pseudo-random (PRNG) and quasi-random (QRNG) number generation on GPU.

| Family | Generators | Goal & Characteristics |
| :--- | :--- | :--- |
| **PRNG** | `XORWOW`, `MT19937`, `MTGP32`, `Philox`, `MRG32K3A`, `MRG31K3P`, `LFSR113`, `ThreeFry` | Seed + deterministic sequence passing statistical randomness tests |
| **QRNG** | `Sobol32`, `Sobol64`, `Scrambled Sobol32`, `Scrambled Sobol64` | Low-discrepancy sequences (no seed; indexed by dimension and offset; base-2 Sobol partitioning) for uniform coverage without clumping |

* **When to use it:** **PRNG** for simulation, sampling, randomized algorithms, and stochastic ML kernels; **QRNG** for Quasi-Monte Carlo, numerical integration, ray tracing, finance, and option pricing.

---

## rocSPARSE

**Purpose:** Sparse matrix and vector operations for mostly-zero matrices (>99% zeros).

| Aspect | Details |
| :--- | :--- |
| **Key operations** | `SpMV`, `SpMM`, `SpGEMM`, `SDDMM`, sparse solves, format conversion |
| **Storage formats** | `CSR` (Compressed Sparse Row — most common, fast SpMV), `CSC` (Compressed Sparse Column), `COO` (Coordinate list — easy assembly/sort/convert), `ELL` (Fixed-width — uniform rows), `BSR` (Block Sparse Row — dense sub-blocks, e.g., FEM), `HYB` (Hybrid ELL + COO) |
| **Memory impact** | Example: `10,000 × 10,000` @ 0.1% density → Dense `fp32`: `400 MB` vs `CSR`: `~840 KB` (`~475×` smaller) |
| **When to use it** | Graph Neural Networks (adjacency matrices), recommender systems, scientific solvers (PDEs, FEM, iterative methods), sparse/block-sparse LLM attention |

---

## rocPRIM / hipCUB

**Purpose:** Parallel primitives for whole-array GPU operations and custom kernel building blocks.

| Aspect | Details |
| :--- | :--- |
| **Key operations** | `REDUCE` (parallel tree, `O(log N)` depth), `SCAN` (prefix sum / running totals), `SORT` (radix / merge — billions of keys/sec on Instinct), `SELECT` (predicate filter → compacted output), `transform`, `histogram`, `merge`, `run-length encoding`, `partition` |
| **Key types / formats** | Device-, block-, and warp-level parallel primitives replacing serial GPU loops |
| **When to use it** | Implementing whole-array parallel algorithms or custom kernel building blocks not covered by math libraries |

---

## Triton

**Purpose:** Python-based kernel DSL and compiler for custom and fused GPU kernels.

| Aspect | Details |
| :--- | :--- |
| **Key entry points** | `@triton.jit` (block-level Python DSL), `@triton.autotune` (benchmarks configs per shape), `TorchInductor` backend for `torch.compile(model)` |
| **Key features** | Compiles Python DSL to AMD GPU binaries; portable across AMD and NVIDIA backends (tuning may differ); `torch.compile(..., mode="max-autotune")` benchmarks candidate Triton configs |
| **When to use it** | Custom or fused kernels not covered by `rocBLAS`/`MIOpen`/`hipBLASLt`, with less code than raw HIP C++; automatically leveraged by `torch.compile()` |

---

## RCCL

**Purpose:** Multi-GPU and multi-node collective communications library (AMD's counterpart to NCCL).

| Collective | Operation | Common Workload |
| :--- | :--- | :--- |
| **All-Reduce** | Each GPU contributes array; all receive reduced array (e.g., sum `Σ`) | Data-parallel training (gradient sync) |
| **All-Gather** | Each GPU contributes 1 chunk; all receive concatenated full array | FSDP / ZeRO-3 (gather sharded parameters) |
| **Reduce-Scatter** | Reduce across GPUs; each receives 1 reduced chunk | FSDP / ZeRO-3 (reduce and shard gradients) |
| **Broadcast** | One source GPU sends array; all GPUs receive same array | Initial parameter / state sync |
| **All-to-All** | Each GPU sends 1 chunk per destination and receives 1 from each | MoE token routing (tokens → expert GPU) |

* **Interconnects & integration:** Topology-aware selection over `xGMI / Infinity Fabric` or `PCIe` (intra-node) and `RoCE`, `InfiniBand`, or `TCP/IP` (inter-node). Used by `torch.distributed`, `DeepSpeed`, and `Megatron-LM`.
* **When to use it:** Multi-GPU and multi-node distributed training.

---

## vLLM

**Purpose:** Specialized high-throughput LLM inference and serving engine built on PyTorch/ROCm.

| Aspect | Details |
| :--- | :--- |
| **Key features** | `PagedAttention` (manages KV cache in page-like blocks), `Continuous batching` (dynamic batching of active requests), `Quantization` (lower precision to reduce memory; FP8 GEMM paths on CDNA 3+), `OpenAI-compatible API` |
| **Entry point** | Official ROCm image: `vllm/vllm-openai-rocm:latest` |
| **When to use it** | High-throughput, concurrent serving of supported LLMs (use direct PyTorch inference instead for custom/non-LLM pipelines) |

---

## PyTorch → ROCm mapping

| PyTorch Construct / Stage | Underlying ROCm Component |
| :--- | :--- |
| `torch.device('cuda')` / `torch.cuda.*` | Native ROCm `torch.cuda` API & `'cuda'` device string |
| `inputs.to(device)` / `labels.to(device)` | `hipMemcpy` / `hipMemcpyAsync` (host DRAM → GPU HBM) |
| `model(inputs)` (Linear / Attention) | `rocBLAS` / `hipBLASLt` GEMMs + HIP kernels |
| `model(inputs)` (Conv2d / BatchNorm) | `MIOpen` (`FindDb` → `PerfDb` → Kernel cache) + `rocBLAS`/`hipBLASLt` + HIP kernels |
| `loss.backward()` | Autograd → `MIOpen` + `rocBLAS`/`hipBLASLt` GEMMs + HIP kernels |
| `optimizer.step()` (`SGD`, `AdamW`) | HIP parameter-update kernels |
| `torch.compile(model)` | `TorchInductor` → emits `Triton` kernels (fusion, fewer launches, temp buffer reuse) + ROCm libs |
| `torch.distributed` / `FSDP` / `DeepSpeed` | `RCCL` collectives (`All-Reduce`, `All-Gather`, `Reduce-Scatter`, `Broadcast`, `All-to-All`) |
| GPU execution model | Grid of thread blocks (workgroups) → wavefronts → CUs / MFMA engines |

---

## Decision guide

| Workload / Need | Choose |
| :--- | :--- |
| Standard dense GEMM / linear layer | `rocBLAS` / `hipBLASLt` |
| Fused `GEMM + bias + activation` or FP8 GEMM (CDNA 3+) | `hipBLASLt` |
| CNN convolutions, batch norm, pooling, RNNs | `MIOpen` |
| 1D / 2D / 3D Fourier transforms | `rocFFT` |
| Matrix factorizations (`LU`, `Cholesky`, `QR`, `SVD`, `Eigenvalue`) | `rocSOLVER` |
| Random numbers (simulation/ML vs Quasi-Monte Carlo) | `rocRAND` (PRNG vs QRNG) |
| Sparse matrices (>99% zeros: GNNs, FEM, recommenders) | `rocSPARSE` |
| Array-wide `reduce`, `scan`, `sort`, `select` | `rocPRIM` / `hipCUB` |
| Custom or fused GPU kernels in Python | `Triton` (`@triton.jit`) or `torch.compile()` |
| Maximum low-level GPU control | Raw `HIP C++` kernels (`amdclang`/LLVM) |
| Multi-GPU / multi-node collective communication | `RCCL` |
| Custom or non-LLM inference pipelines | Direct `PyTorch` |
| High-throughput concurrent LLM serving | `vLLM` (`vllm/vllm-openai-rocm:latest`) |

---

## Inspect & verify

```bash
# Check GPU agents, CUs, and HSA/ROCm hardware visibility
rocminfo

# Check GPU status, driver, memory, and utilization
rocm-smi

# Verify installed ROCm shared libraries
ldconfig -p | grep -E "rocblas|MIOpen|rocfft|rocsolver|rocrand|rocsparse|rccl"

# Benchmark rocBLAS GEMM (FP32)
rocblas-bench -f gemm -r s -m 1024 -n 1024 -k 1024

# Benchmark MIOpen 2D convolution
MIOpenDriver conv -n 1 -c 3 -H 224 -W 224 -k 64 -y 3 -x 3 -p 1 -s 1

# Verify PyTorch ROCm/HIP support and active GPU
python -c "import torch; print(torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Verify Triton availability
python -c "import triton; print(triton.__version__)"

# Pull and run the official ROCm vLLM OpenAI-compatible server
docker pull vllm/vllm-openai-rocm:latest
docker run --rm \
  --group-add=video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --device=/dev/kfd --device=/dev/dri --ipc=host \
  -p 8000:8000 -v /path/to/model:/model \
  vllm/vllm-openai-rocm:latest --model /model
```
