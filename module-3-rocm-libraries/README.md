# Module 3 — ROCm Libraries and AI Frameworks

> **Companion files:** [`cheatsheet-libraries.md`](cheatsheet-libraries.md) (library cheatsheet) · [`gemm-linear-algebra.md`](gemm-linear-algebra.md) (BLAS operations via GEMM) · [`labs/`](labs/) (Lab 3 — GEMM with rocBLAS) · [`env/`](env/) (reproducible rocBLAS/MIOpen lab container).

## Learning objectives

- **ROCm Compute Libraries:** Understand pre-tuned building blocks for GEMM, convolutions, FFTs, solvers, RNG, sparse operations, and parallel primitives — plus Triton for custom kernels.
- **PyTorch on ROCm:** Use the standard PyTorch workflow natively on AMD GPUs, including the training loop and `torch.compile()`.
- **Scaling & Serving:** Scale beyond a single GPU with multi-GPU and multi-node training using RCCL, and run inference with PyTorch and vLLM.

---

## Where libraries sit in the stack

ROCm compute libraries sit above the HIP Runtime and beneath AI frameworks and user applications:

```text
Your Application        — PyTorch / JAX / TensorFlow / Your Code
ROCm Libraries          — rocBLAS, MIOpen, rocFFT, …
HIP Runtime             — C++ runtime API
HSA Runtime + amdgpu    — GPU resource manager (HSA Runtime + amdgpu Driver)
AMD Instinct Hardware   — CUs · MFMA engines · HBM · Infinity Fabric
```

---

## Compute libraries overview

Use optimized ROCm compute libraries as building blocks for AI and HPC workloads on AMD GPUs before writing custom kernels:

| Library | What it does | Where it's used |
| :--- | :--- | :--- |
| `rocBLAS` / `hipBLASLt` | Provides dense linear algebra operations, such as GEMM | Accounts for much of the computation in modern AI |
| `MIOpen` | Provides deep learning primitives, such as convolution | Convolution layer in CNNs |
| `rocFFT` | Provides Fast Fourier Transforms in 1D, 2D, and 3D | Signal processing, spectral methods, physics |
| `rocSOLVER` | Provides matrix factorizations and solvers | Scientific computing, PCA, regression |
| `rocRAND` | Generates pseudo-random and quasi-random numbers | Simulation, sampling, Monte Carlo |
| `rocSPARSE` | Provides sparse matrix and vector operations | Scientific solvers, graph workloads, sparse data needs |
| `rocPRIM` / `hipCUB` | Provides parallel primitives, such as scan, sort | Custom kernel building blocks |

---

## rocBLAS / hipBLASLt

`rocBLAS` accelerates the BLAS standard and is one of the most-called libraries in deep learning.

### BLAS levels and GEMM

| BLAS Level | Scope | Operations |
| :--- | :--- | :--- |
| **Level 1** | Vector–vector | `AXPY`, `DOT`, `SCAL`, `NRM2` |
| **Level 2** | Matrix–vector | `GEMV`, `TRSV` |
| **Level 3** | Matrix–matrix | `GEMM`, `TRSM` |

- **GEMM:** `D = α * A * B + β * C` (`= A * B` when `α = 1`, `β = 0`). Used in every linear layer, every attention head, and many convolutions.
- **`hipBLASLt`:** GEMM-focused library with programmable layouts/types/heuristics, fused bias + activation, and FP8 support on CDNA 3+:
  `Y = Activation(α·A·B + β·C + bias)`

### Why it's fast

- Calls the **MFMA** matrix engine.
- Tile sizes are selected per CDNA generation to maximize data reuse in **LDS** and saturate the MFMA engines.
- Software pipeline depth is tuned to hide memory latency behind compute and keep the MFMA units busy.

---

## MIOpen

`MIOpen` is AMD's analog to `cuDNN` and is used by PyTorch under the hood for convolution and batch normalization.

### Supported operations

- **Convolution:** forward + backward, 2D / 3D, multi-algorithm
- **Batch norm:** training and inference modes
- **Pooling:** max / average, with optional indices
- **Activations:** ReLU, GELU (via graph API)
- **RNN / LSTM / GRU:** fused recurrent cells
- **Softmax:** fast, accurate, and log-softmax

### Key features and operator fusion

- **Multi-precision:** `fp32`, `fp16`, `bf16`, `int8`
- **Multi-algorithm dispatch:** e.g., Winograd, GEMM, direct, implicit-GEMM — picked per shape
- **Two-tier autotune:** `FindDb` chooses the algorithm; `PerfDb` tunes its parameters
- **Operator fusion:** fuses `conv + bias + activation` into a single kernel
  - *Without fusion:* `conv → HBM → bn → HBM → relu`
  - *With fusion:* `conv + bn + relu` (reduces off-chip memory access and avoids kernel launch overhead)

### MIOpen autotune (`FindDb`, `PerfDb`, and kernel cache)

First time: test, tune, compile, and save. Later: look up and launch.

| Component | Question answered | Role |
| :--- | :--- | :--- |
| `FindDb` | Which solution should be used? | Remembers the best MIOpen implementation for a convolution problem |
| `PerfDb` | How should it be tuned? | Remembers low-level kernel tuning choices, such as tile size or block size |
| Kernel cache | Is the GPU code already compiled? | Reuses compiled GPU kernels to avoid recompilation |

When PyTorch calls `conv2d(x, w)` on ROCm, MIOpen builds the convolution problem (shape, `dtype`, layout, conv params) and checks `FindDb`:

- **Known problem (`FindDb` hit):**
  1. Load the selected solution from `FindDb` and optimized kernel parameters from `PerfDb`.
  2. Check the kernel cache: if compiled GPU code is present, launch convolution on GPU; otherwise, compile the missing kernel, update the kernel cache, and launch.
- **New problem (`FindDb` miss):**
  1. Try candidate MIOpen solutions and record in `FindDb`.
  2. Tune kernels if needed and record optimized kernel parameters in `PerfDb`.
  3. Compile and benchmark; update the kernel cache.
  4. Save the best solution to `FindDb` and launch convolution on GPU.

---

## rocFFT

`rocFFT` transforms signals between the time domain and frequency domain.

- **Where it's used:**
  - Signal processing (audio, radar, telecom)
  - Physics simulations (fluid dynamics, electromagnetics)
  - Medical imaging (MRI reconstruction)
- **What `rocFFT` supports:**
  - 1D / 2D / 3D arbitrary lengths
  - Real & complex FFTs: `R2C` / `C2R` / `C2C`
  - Batched FFTs (process `N` signals at once)
  - Precisions: `FP16` / `FP32` / `FP64`

---

## rocSOLVER

`rocSOLVER` provides linear algebra decompositions and solvers. Each decomposition exposes triangular, diagonal, or orthonormal matrix structure to simplify further calculations:

| Decomposition | Formula | Structure revealed | What it solves |
| :--- | :--- | :--- | :--- |
| **LU** | `A = L · U` | Lower- (`L`) and upper-triangular (`U`) factors | General linear systems `A·x = b` |
| **Cholesky** | `A = L · Lᵀ` (`A` is SPD) | Only one triangle needs storing; half the work of LU | Symmetric positive-definite (SPD) systems, normal equations, Gaussian processes (GPs) |
| **QR** | `A = Q · R` | `Q` has orthonormal columns (`Qᵀ Q = I`); stable solving without inverses | Least squares, regression, over-determined systems |
| **SVD** | `A = U · Σ · Vᵀ` | Singular values in diagonal `Σ` rank importance (drop small values for compression) | PCA, low-rank approximation, recommenders, denoising |
| **Eigenvalue** | `A · v = λ · v` | Special directions `v` stretched by factor `λ` | Spectral analysis, PageRank, stability, dynamics |

---

## rocRAND

`rocRAND` provides two deterministic software RNG families with different goals:

| Feature | PRNG (Pseudo-Random) | QRNG (Quasi-Random) |
| :--- | :--- | :--- |
| **Goal** | Look random and statistically independent enough for simulation (clustered — has gaps) | Fill the space uniformly with low discrepancy (uniform — no clumping) |
| **How it works** | Deterministic algorithm + seed → reproducible sequence passing statistical randomness tests | Points constructed to reduce gaps/clumping; no seed — indexed by dimension and offset |
| **Generators** | `XORWOW` (xorshift; fast, simple bit ops), `MT19937` (Mersenne Twister), `MTGP32` (MT variant tuned for GPUs), `Philox` (counter-based, parallel-friendly), `MRG32K3A` / `MRG31K3P` (combined multiple recursive), `LFSR113` (linear-feedback shift register), `ThreeFry` (counter-based, Threefish cipher) | `Sobol32`, `Sobol64`, `Scrambled Sobol32`, `Scrambled Sobol64` (all four based on the Sobol sequence, base-2 partitioning of the unit interval) |
| **Best for** | Simulation, sampling, randomized algorithms, stochastic ML kernels | Quasi-Monte Carlo, numerical integration, ray tracing, finance, option pricing |

> **Note:** QRNG stands for **Quasi-Random Number Generators** (not Quantum, as in hardware/crypto).

---

## rocSPARSE

`rocSPARSE` handles sparse matrix and vector operations when matrices are mostly zeros (often >99% zeros).

- **Use cases:** Graph Neural Networks (sparse adjacency matrices), recommender systems (mostly empty user × item matrices), scientific solvers (PDEs, FEM, iterative methods), and LLM attention (sparse/block-sparse research patterns).
- **Memory savings example:** A `10,000 × 10,000` matrix at `0.1%` density (typical GNN adjacency):
  - Dense (`fp32`): `400 MB`
  - CSR sparse: `~840 KB` (**~475× smaller**, and only non-zeros are touched in compute)
- **Storage formats:**
  - `CSR`: Compressed Sparse Row — most common, fast SpMV
  - `CSC`: Compressed Sparse Column — column-oriented operations
  - `COO`: Coordinate list — easy to assemble, sort, and convert
  - `ELL`: Fixed-width — best when row sizes are uniform
  - `BSR`: Block Sparse Row — for dense sub-blocks (e.g., FEM)
  - `HYB`: Hybrid ELL + COO — regular rows in ELL, irregular overflow in COO
- **Core operations:** `SpMV`, `SpMM`, `SpGEMM`, `SDDMM`, sparse solves, format conversion.

---

## rocPRIM / hipCUB

`rocPRIM` / `hipCUB` provides parallel primitives as building blocks for whole-array operations and custom kernels, replacing serial loops with parallel GPU implementations:

- **Reduce:** parallel tree with `O(log N)` depth (e.g., 3 levels for 8 elements → `log₂ N = O(log N)`)
- **Scan (prefix sum):** running totals across an array
- **Sort:** radix / merge sort at billions of keys/sec on Instinct GPUs
- **Select (filter):** keep elements where a predicate is true → compacted output
- **Additional primitives:** transform, histogram, merge, run-length encoding, partition

---

## Triton

Triton is a Python-based kernel DSL (`@triton.jit`) and compiler for custom and fused GPU kernels when standard ROCm libraries do not cover an operation:

| Path | Approach | Trade-offs |
| :--- | :--- | :--- |
| **ROCm Libraries** | `rocBLAS`, `MIOpen`, `hipBLASLt`, `torch.matmul(a, b)` | Easiest path for standard ops; limited flexibility for custom fusion |
| **Triton** | Python DSL · `@triton.jit` | Fused, custom, portable kernels; flexible path; still requires GPU-kernel thinking |
| **Raw HIP** | HIP C++ → `amdclang`/LLVM → AMD GPU binary | Maximum low-level control; most code and tuning effort |

### Why use Triton

1. **Python kernel DSL:** Write block-level logic; Triton compiles it for the GPU.
2. **Portable across vendors:** Same source can target AMD and NVIDIA backends (tuning may differ).
3. **Auto-tuning built in:** `@triton.autotune` benchmarks supplied configs and selects the best one for a shape.
4. **Used by `torch.compile`:** `torch.compile` uses TorchInductor; on AMD GPUs Triton is a key GPU codegen path.

---

## PyTorch on ROCm

PyTorch runs natively on ROCm with the same core APIs and AI ecosystem tools (`HF`, `vLLM`, `SGLang`, `TGI`, `Lightning`):

- **Research:** Rapid prototyping with Lightning, Hydra, W&B, Diffusers, and HF.
- **Train & Fine-Tune:** Single- and multi-GPU training on Instinct; HF Transformers + PEFT, LoRA / QLoRA for LLM fine-tuning, FSDP / DeepSpeed ZeRO / Lightning.
- **Serve:** `vLLM`, `SGLang`, `TGI` with OpenAI-compatible APIs, KV-cache management, continuous batching, and FP8 GEMM paths on CDNA 3 and newer.

### Standard PyTorch training loop on ROCm

ROCm uses the `torch.cuda` API and the `'cuda'` device string:

```python
import torch
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ROCm uses the torch.cuda API and the 'cuda' device string
model     = resnet18().to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_fn   = nn.CrossEntropyLoss()

for epoch in range(num_epochs):
    for inputs, labels in dataloader:
        inputs  = inputs.to(device)
        labels  = labels.to(device)
        
        outputs = model(inputs)
        loss    = loss_fn(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### How PyTorch calls map down to ROCm

| PyTorch call | ROCm execution mapping |
| :--- | :--- |
| `inputs.to(device)` | `hipMemcpy` / `hipMemcpyAsync`: host DRAM → GPU HBM |
| `model(inputs)` | `MIOpen` + `rocBLAS`/`hipBLASLt` GEMMs + HIP kernels |
| `loss.backward()` | Autograd → `MIOpen` + `rocBLAS`/`hipBLASLt` GEMMs + HIP kernels |
| `optimizer.step()` | HIP parameter-update kernels (`SGD`, `AdamW`, etc.) |
| GPU execution | GPU kernel → grid of thread blocks (workgroups) → wavefronts → execute on CUs |

---

## torch.compile()

A one-line change enables graph capture and code generation:

```python
model = torch.compile(model)  # default backend = TorchInductor; on AMD it emits Triton kernels and calls ROCm libraries
```

In eager mode, separate ops often cause separate GPU launches and temporary HBM writes. `torch.compile()` captures graph regions, fuses eligible ops, and optimizes execution:

1. **Operator fusion:** Compatible ops (e.g., `conv` + `bias` + `relu`) are fused into one generated kernel, reducing intermediate HBM reads/writes.
2. **Fewer launches:** Reduces kernel launch CPU overhead and GPU idle time.
3. **Memory planning:** Reuses temporary storage and avoids some temporary tensor writes.
4. **Optional auto-tune:** With `mode="max-autotune"`, Inductor benchmarks candidate Triton configurations and selects the fastest for each shape.

---

## RCCL collectives

`RCCL` is AMD's NCCL counterpart for ROCm GPU collectives in `torch.distributed`, `DeepSpeed`, and `Megatron-LM`. It uses topology-aware path and algorithm selection:
- **Within a node:** `xGMI` / `Infinity Fabric` or `PCIe`
- **Across nodes:** `RoCE`, `InfiniBand`, or `TCP/IP`

| Collective | Behavior | Common use case |
| :--- | :--- | :--- |
| **All-Reduce** | Each GPU contributes a same-size array; all receive the reduced array (e.g., element-wise sum `Σ`) | Data-parallel training (gradient sync) |
| **All-Gather** | Each GPU contributes 1 chunk; all receive the concatenated array | FSDP / ZeRO-3 (gather sharded parameters) |
| **Reduce-Scatter** | Reduce across GPUs (e.g., element-wise sum `Σ` + scatter); each GPU receives 1 reduced chunk | FSDP / ZeRO-3 (reduce and shard gradients) |
| **Broadcast** | One GPU provides an array; all receive the same array | Initial parameter / state sync |
| **All-to-All** | Each GPU contributes 1 chunk per destination and receives 1 from each destination (grouped by destination) | MoE token routing (tokens → expert GPU) |

---

## vLLM

### Direct PyTorch inference vs. vLLM

- **Direct PyTorch inference:** General-purpose, flexible execution for custom workflows (direct control over model, pipeline, preprocessing, logic, and outputs), simple deployment (scripts, applications, or services), and both LLMs and other model types.
- **vLLM inference & serving:** Uses PyTorch within a specialized LLM inference and serving engine suited to supported LLMs and high-throughput, concurrent serving:
  - **PagedAttention:** manages KV cache in page-like blocks
  - **Continuous batching:** dynamically batches active requests
  - **Quantization:** lower precision reduces memory use
  - **OpenAI-compatible API:** integrates with compatible clients

### Running vLLM on ROCm

```bash
# Pull the official ROCm vLLM image
docker pull vllm/vllm-openai-rocm:latest
# Start an OpenAI-compatible server
docker run --rm \
  --group-add=video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --device=/dev/kfd \
  --device=/dev/dri \
  --ipc=host \
  -p 8000:8000 \
  -v /path/to/model:/model \
  vllm/vllm-openai-rocm:latest \
  --model /model
```

---

## Module 3 summary

- **ROCm Compute Libraries:** Use optimized ROCm Compute Libraries before writing a kernel; use Triton for custom kernels that the libraries don't cover.
- **PyTorch on ROCm:** Familiar PyTorch calls map down to ROCm libraries and HIP; `torch.compile()` adds Triton fusion.
- **Scaling & Serving:** `RCCL` runs multi-GPU/multi-node collectives; for inference, use PyTorch directly for flexibility, or `vLLM` for LLM serving at scale.
