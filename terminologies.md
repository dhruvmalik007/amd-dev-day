# ROCm Certified Associate — Terminologies Cheatsheet

Terms are grouped by theme and tagged with the course module(s) where they appear.

## 1. Hardware & architecture

| Term | Definition | Module |
| :--- | :--- | :--- |
| **GPU** | Graphics Processing Unit; originally built to shade pixels in parallel, modern data-center GPUs are throughput-optimized processors for AI and HPC. | Module 1 |
| **GPGPU** | General-purpose computing on GPUs, adapting parallel graphics hardware for general numerical workloads. | Module 1 |
| **CPU** | Latency-optimized processor with 8–128 powerful cores, large caches, branch prediction, and out-of-order execution, suited for serial or branchy code. | Module 1 |
| **AMD Instinct** | AMD's data-center GPU product line purpose-built for AI and HPC (e.g., MI100, MI250X, MI300X, MI325X, MI355X). | Module 1, Module 2 |
| **AMD Radeon** | AMD's GPU product line for workstation, professional, and consumer compute and graphics (e.g., RX 7900 XTX, Radeon AI Pro R9700). | Module 1, Module 2 |
| **GCN** | Pre-CDNA AMD GPU architecture (MI25/MI50, 2017–18) where vector compute began. | Module 2 |
| **CDNA** | AMD's data-center compute GPU architecture powering Instinct GPUs (64-thread wavefronts, MFMA cores, HBM, no graphics hardware). | Module 1, Module 2 |
| **RDNA** | AMD's GPU architecture powering Radeon GPUs (32-thread wavefronts, WMMA AI accelerators, GDDR, rasterizers/ray tracing/display hardware). | Module 1, Module 2 |
| **XCD** | Accelerator Complex Die; a compute chiplet on MI300X containing 38 active Compute Units and a shared 4 MB L2 cache (8 XCDs per MI300X package). | Module 2 |
| **CU** | Compute Unit; the core compute building block containing 4 SIMD units (64 ALUs total), an MFMA engine, scalar unit, register file, 64 KB LDS, and 32 KB L1 cache. | Module 2 |
| **SIMD unit** | A 16-lane vector engine inside a Compute Unit where all 16 lanes execute the same instruction on 16 data elements; each CU has 4 SIMD units. | Module 2 |
| **ALU** | Arithmetic Logic Unit; a single arithmetic lane within a SIMD unit (64 ALUs per CU). | Module 2 |
| **Scalar unit** | Control and scalar execution unit inside each Compute Unit alongside the SIMD units and MFMA engine. | Module 2 |
| **MFMA** | Matrix engine / fused multiply-accumulate instruction (`V_MFMA_F32_16x16x16_F16`); 4 per CU (one per SIMD) computing a full matrix tile `D = A × B + C` in one instruction. | Module 2, Module 3 |
| **WMMA** | Dedicated AI matrix accelerators on RDNA GPUs (also exposed via `rocWMMA`). | Module 1, Module 2 |
| **Infinity Fabric** | High-speed AMD interconnect linking chiplets in a package and connecting up to 8 GPUs in a node so they act as one accelerator. | Module 2, Module 3 |
| **xGMI** | High-speed intra-node GPU-to-GPU interconnect used alongside Infinity Fabric or PCIe by RCCL for within-node collectives. | Module 3 |
| **PCIe** | Peripheral interconnect used to connect GPUs to the host and scale multiple workstation cards or intra-node GPUs. | Module 2, Module 3 |
| **UALink** | High-speed interconnect listed in the Instinct roadmap for the MI400 family (H2 2026). | Module 2 |
| **gfx / LLVM target** | Fixed hardware target code (e.g., `gfx942` for MI300X, `gfx90a` for MI250X, `gfx950` for MI355X, `gfx1100`/`gfx1201` for RDNA) passed via `--offload-arch=gfx942` to emit native opcodes. | Module 1, Module 2 |

## 2. Execution model (threads, wavefronts, SIMT/SIMD/SPMD)

| Term | Definition | Module |
| :--- | :--- | :--- |
| **Kernel** | A GPU function (`__global__`) launched from the host that creates thousands of threads executing in parallel on the GPU. | Module 2, Module 4 |
| **SPMD** | Single Program, Multiple Data; the programming model where many threads execute the same kernel code, each on its own data element. | Module 2 |
| **SIMT** | Single Instruction, Multiple Threads; the GPU execution model where one instruction is issued to a 64-thread wavefront and executed in lockstep with a shared program counter. | Module 1, Module 2 |
| **SIMD** | Single Instruction, Multiple Data; hardware execution across 16 lanes per cycle, executing a 64-thread wavefront over 4 cycles. | Module 2 |
| **Grid** | An array of thread blocks launched by a single GPU kernel invocation. | Module 2, Module 4 |
| **Block (Workgroup)** | A group of up to 1024 threads that execute together on a Compute Unit and can share LDS and synchronize. | Module 2, Module 4, Module 5 |
| **Wavefront** | A group of 64 threads (CDNA) or 32 threads (RDNA) that share a program counter and execute in lockstep on one SIMD unit. | Module 2 |
| **Lane** | A single thread execution slot within a wavefront or 16-lane SIMD unit. | Module 2, Module 5 |
| **Lane masking** | Hardware mechanism that automatically masks inactive lanes when threads within a wavefront diverge on `if/else` branches. | Module 2 |
| **Latency hiding** | Keeping many wavefronts resident on a CU (up to 32 per CDNA 3 CU) so the SIMD switches to a ready wavefront in the next cycle with zero context-switch cost when another stalls on HBM. | Module 1, Module 2 |

## 3. Memory & data movement

| Term | Definition | Module |
| :--- | :--- | :--- |
| **VGPRs** | Thread-private on-chip registers (up to 256 VGPRs/thread on MI300X, ~100s of TB/s, ~0 cycles), the fastest tier of the memory hierarchy. | Module 2 |
| **LDS** | On-chip shared memory per Compute Unit (64 KB per CU on MI300X, ~10s of TB/s, ~tens of cycles), declared in HIP with `__shared__`. | Module 2, Module 5 |
| **L1 cache** | Per-Compute-Unit on-chip cache (32 KB per CU on MI300X, ~10s of TB/s, ~tens of cycles). | Module 2 |
| **L2 cache** | On-chip cache shared by all CUs on an XCD (4 MB per XCD / 32 MB total on MI300X, ~34 TB/s, ~hundreds of cycles). | Module 2 |
| **Infinity Cache** | Large shared cache on the I/O dies (256 MB on MI300X, ~17 TB/s, ~hundreds of cycles). | Module 2 |
| **HBM** | Off-chip, high-capacity stacked global GPU memory (192 GB HBM3 at ~5.3 TB/s on MI300X; HBM3E on MI325X/MI355X; HBM4 on MI400). | Module 2 |
| **GDDR** | Workstation/consumer GPU memory (e.g., 32 GB GDDR6 at 640 GB/s on Radeon AI Pro R9700). | Module 2 |
| **Host DRAM** | CPU-side system memory, physically separate from GPU device HBM. | Module 3, Module 4 |
| **Separate address spaces** | Host (CPU) and device (GPU) maintain separate memories (`h_X` and `d_X`), requiring explicit data transfers via `hipMemcpy`. | Module 4 |

## 4. ROCm platform & tooling

| Term | Definition | Module |
| :--- | :--- | :--- |
| **ROCm** | AMD's open-source GPU computing software stack comprising drivers, runtimes, compilers, libraries, and tools for AMD Instinct and Radeon GPUs. | Module 1 |
| **amdgpu** | The Linux kernel GPU driver and resource manager at the base of the ROCm stack. | Module 1, Module 3 |
| **HSA Runtime** | Runtime layer beneath HIP and ROCm libraries that manages GPU resources. | Module 3 |
| **HIP Runtime** | Portable C++ GPU programming runtime API sitting above HSA/driver and below applications and libraries. | Module 1, Module 3 |
| **hipcc** | HIP compiler driver that auto-detects the GPU and compiles `.hip` code via `amdclang++` (AMD ISA) or `nvcc` (NVIDIA PTX). | Module 1, Module 2, Module 4 |
| **amdclang++** | AMD's compiler backend invoked by `hipcc` to compile HIP C++ into AMD GPU machine code. | Module 1, Module 3, Module 4 |
| **FLANG** | Fortran compiler included in the ROCm compilers layer. | Module 1 |
| **amd-smi** | Monitoring CLI tool reporting GPU temperature, clocks, memory, power, and utilization. | Module 1 |
| **ROCm SMI** | System management interface tool included in the ROCm tools layer. | Module 1 |
| **rocminfo** | Query CLI tool listing CPUs and GPUs, including device name, CU count, ISA, wavefront size, and clocks. | Module 1 |
| **rocprofv3** | ROCm profiler (`--kernel-trace`, `--stats`, `--pmc`, `-avail list --pmc`) for measuring kernel runtimes, hardware counters, and occupancy metrics. | Module 1, Module 5 |
| **Compute Profiler / Systems Profiler** | ROCm profiling tools listed in the ROCm tools layer. | Module 1 |
| **ROCgdb** | ROCm GPU debugger listed in the ROCm tools layer. | Module 1 |
| **HIPIFY** | Translation toolset (`hipify-perl` and `hipify-clang`) that converts CUDA source code and APIs to HIP. | Module 1, Module 4 |
| **hipify-perl** | Regex-based CUDA-to-HIP translator requiring no CUDA installation; supports `-examine` to report translation statistics. | Module 1, Module 4 |
| **hipify-clang** | Clang-based CUDA-to-HIP translator that parses C++ templates and namespaces; requires a CUDA installation. | Module 4 |

## 5. HIP programming

| Term | Definition | Module |
| :--- | :--- | :--- |
| **HIP** | Heterogeneous-compute Interface for Portability; AMD's CUDA-like C++ API and kernel language enabling a single source to compile for AMD or NVIDIA GPUs. | Module 1, Module 4 |
| **`__global__`** | Qualifier declaring a `void` GPU kernel function launched from the host and executed on the device. | Module 1, Module 4 |
| **`<<<grid, block, shmem, stream>>>`** | Kernel launch syntax specifying blocks in grid, threads per block (required), and optional dynamic shared memory bytes and stream ID (default `0`). | Module 4 |
| **`blockDim` / `blockIdx` / `threadIdx`** | Built-in `dim3` variables (`.x`, `.y`, `.z`) used inside kernels to compute global thread IDs (e.g., `blockDim.x * blockIdx.x + threadIdx.x`). | Module 2, Module 4, Module 5 |
| **`dim3`** | 3D coordinate type used to configure multi-dimensional grid and block sizes (e.g., `dim3 thr_per_blk(TILE, TILE)`). | Module 4, Module 5 |
| **`hipMalloc` / `hipFree`** | Host-called HIP runtime APIs to allocate and free GPU device memory buffers. | Module 1, Module 4 |
| **`hipMemcpy` / `hipMemcpyAsync`** | HIP runtime APIs to copy data between host and device (`hipMemcpyHostToDevice`, `hipMemcpyDeviceToHost`); `hipMemcpy` is blocking and implicitly synchronizes prior GPU work. | Module 1, Module 3, Module 4 |
| **`hipError_t` / `hipSuccess`** | Status type returned by HIP runtime API calls and checked against `hipSuccess` (with `hipGetErrorString()` for diagnostics). | Module 4 |
| **`hipGetLastError()`** | Returns and clears the last recorded HIP runtime error; called right after a kernel launch to catch immediate launch errors. | Module 4 |
| **`hipDeviceSynchronize()`** | Blocks the host until all previously submitted GPU work completes, allowing detection of asynchronous kernel execution errors. | Module 4 |
| **HIP stream** | Ordered queue of GPU work (kernels and memory copies); operations in one stream execute in submission order while different streams may overlap (`0` is the default stream). | Module 4 |
| **HIP events (`hipEvent_t`)** | Stream markers (`hipEventCreate`, `hipEventRecord`, `hipEventSynchronize`, `hipEventElapsedTime`, `hipEventDestroy`) used to measure elapsed GPU time in milliseconds. | Module 4 |
| **`__shared__`** | Qualifier allocating one array per workgroup in on-chip LDS memory. | Module 5 |
| **`__syncthreads()`** | Workgroup barrier ensuring all threads in a block finish prior LDS writes before any thread reads them. | Module 5 |
| **Bounds check** | Guard condition (e.g., `if (i < N)`) preventing threads in ceiling-rounded blocks from accessing out-of-bounds memory. | Module 4, Module 5 |

## 6. Compute libraries & AI frameworks

| Term | Definition | Module |
| :--- | :--- | :--- |
| **rocBLAS** | ROCm's accelerated BLAS library providing Level 1 (AXPY, DOT, SCAL, NRM2), Level 2 (GEMV, TRSV), and Level 3 (GEMM, TRSM) dense linear algebra using MFMA. | Module 1, Module 3 |
| **hipBLAS / hipBLASLt** | Portable BLAS APIs; `hipBLASLt` targets GEMM with programmable layouts/heuristics, fused bias + activation, and FP8 on CDNA 3+. | Module 1, Module 3 |
| **MIOpen** | AMD's deep learning primitives library (analogous to cuDNN) for convolutions, batch norm, pooling, activations (ReLU, GELU), RNN/LSTM/GRU, and softmax. | Module 1, Module 3 |
| **FindDb** | MIOpen database that records and retrieves the best algorithm/implementation for a convolution problem. | Module 3 |
| **PerfDb** | MIOpen database that stores tuned low-level kernel parameters such as tile size or block size. | Module 3 |
| **Kernel cache** | MIOpen cache of compiled GPU kernels used to skip recompilation on known problem shapes. | Module 3 |
| **rocFFT / hipFFT** | Library for 1D, 2D, and 3D Fast Fourier Transforms (R2C, C2R, C2C, batched) in FP16, FP32, and FP64. | Module 1, Module 3 |
| **rocSOLVER / hipSOLVER** | Linear algebra decomposition and solver library supporting LU, Cholesky (`L·Lᵀ` for SPD), QR, SVD, and Eigenvalue decompositions. | Module 1, Module 3 |
| **rocRAND / hipRAND** | Random number generation library providing PRNGs (XORWOW, MT19937, MTGP32, Philox, MRG32K3A/MRG31K3P, LFSR113, ThreeFry) and QRNGs (Sobol32/64, Scrambled Sobol32/64). | Module 1, Module 3 |
| **PRNG** | Pseudo-Random Number Generator; deterministic algorithm + seed producing sequences that pass statistical randomness tests for simulation and sampling. | Module 3 |
| **QRNG** | Quasi-Random Number Generator; deterministic low-discrepancy Sobol sequences indexed by dimension and offset to fill space uniformly for Quasi-Monte Carlo. | Module 3 |
| **rocSPARSE / hipSPARSE** | Sparse linear algebra library (`SpMV`, `SpMM`, `SpGEMM`, `SDDMM`, sparse solves) for matrices that are mostly zeros. | Module 1, Module 3 |
| **CSR / CSC / COO / ELL / BSR / HYB** | Sparse matrix storage formats in `rocSPARSE`: Compressed Sparse Row (`CSR`), Compressed Sparse Column (`CSC`), Coordinate list (`COO`), Fixed-width (`ELL`), Block Sparse Row (`BSR`), and Hybrid ELL+COO (`HYB`). | Module 3 |
| **rocPRIM / hipCUB** | Parallel primitives libraries providing GPU reduce, scan (prefix sum), sort (radix/merge), select (filter), histogram, merge, run-length encoding, and partition. | Module 1, Module 3 |
| **Triton** | Python-based block-level kernel DSL (`@triton.jit`, `@triton.autotune`) for custom, fused, portable GPU kernels and codegen on AMD GPUs. | Module 1, Module 3 |
| **PyTorch on ROCm** | Native PyTorch execution on AMD GPUs using the `torch.cuda` API and `'cuda'` device string, dispatching ops to MIOpen, rocBLAS/hipBLASLt, and HIP kernels. | Module 1, Module 3, Module 5 |
| **`torch.compile()`** | PyTorch graph-capture API using TorchInductor to fuse eligible ops, reduce kernel launches, and reuse temporary buffers (`mode="max-autotune"` benchmarks Triton configs). | Module 3 |
| **TorchInductor** | Default compiler backend for `torch.compile()`, emitting Triton kernels and calling ROCm libraries on AMD GPUs. | Module 3 |

## 7. Precision & data formats

| Term | Definition | Module |
| :--- | :--- | :--- |
| **FP32** | 32-bit floating-point format (1 sign, 8 exponent, 23 fractional bits, ~7 decimal digits); used as the reference precision and GEMM accumulator. | Module 2, Module 3, Module 5 |
| **FP16** | 16-bit floating-point format (1 sign, 5 exponent, 10 fractional bits, ~3–4 decimal digits); halves operand storage relative to FP32 with higher precision than BF16. | Module 1, Module 2, Module 5 |
| **BF16** | 16-bit floating-point format (1 sign, 8 exponent, 7 fractional bits, ~2–3 decimal digits); preserves FP32's exponent range while halving operand storage. | Module 1, Module 3, Module 5 |
| **FP8** | 8-bit floating-point precision introduced in CDNA 3 (MI300X/MI325X) and supported by `hipBLASLt` and serving paths. | Module 2, Module 3 |
| **FP6 / FP4** | Reduced-precision formats introduced in CDNA 4 (MI350/MI355X) and the MI400 family. | Module 2 |
| **FP64** | 64-bit double-precision floating-point format, emphasized in CDNA 2 (MI200) and supported in `rocFFT`. | Module 2, Module 3 |
| **INT8** | 8-bit integer precision supported by MIOpen. | Module 3 |
| **FP32 accumulation** | Accumulating products in FP32 during FP16/BF16 GEMM/MFMA to reduce summation error, though it cannot recover input rounding loss. | Module 2, Module 5 |
| **Sparsity** | Property where >99% of matrix entries are zero (sparse formats) or where hardware peak PFLOPS ratings (e.g., MI300X ~5.2 PFLOPS FP8) are quoted with sparsity. | Module 2, Module 3 |

## 8. Distributed training & serving

| Term | Definition | Module |
| :--- | :--- | :--- |
| **RCCL** | AMD's NCCL counterpart for ROCm multi-GPU and multi-node collective communication in `torch.distributed`, DeepSpeed, and Megatron-LM. | Module 1, Module 3 |
| **NCCL** | NVIDIA's collective communications library, to which RCCL is the ROCm counterpart. | Module 3 |
| **rocSHMEM** | Multi-GPU and multi-node communication library in the ROCm comms layer. | Module 1 |
| **All-Reduce** | Collective where each GPU contributes a same-size array and all receive the reduced result (used for data-parallel gradient synchronization). | Module 3 |
| **All-Gather** | Collective where each GPU contributes one chunk and all receive the full concatenated array (used in FSDP/ZeRO-3 to gather sharded parameters). | Module 3 |
| **Reduce-Scatter** | Collective that reduces arrays across GPUs and gives each GPU one reduced chunk (used in FSDP/ZeRO-3 to reduce and shard gradients). | Module 3 |
| **Broadcast** | Collective where one source GPU sends an array and all GPUs receive it (used for initial parameter/state synchronization). | Module 3 |
| **All-to-All** | Collective where each GPU sends one chunk per destination and receives one from each destination (used for MoE token routing). | Module 3 |
| **RoCE / InfiniBand / TCP/IP** | Inter-node networking fabrics used by RCCL to scale collectives across nodes. | Module 3 |
| **FSDP / DeepSpeed ZeRO** | Distributed training strategies that shard parameters and gradients across GPUs using RCCL collectives (**FSDP** = Fully Sharded Data Parallel; **ZeRO** = Zero Redundancy Optimizer, e.g., ZeRO-3). | Module 3 |
| **PEFT / LoRA / QLoRA** | Parameter-efficient fine-tuning techniques used with Hugging Face Transformers on Instinct GPUs. | Module 3 |
| **vLLM** | Specialized LLM inference and serving engine on ROCm (`vllm/vllm-openai-rocm:latest`) featuring OpenAI-compatible APIs, PagedAttention, continuous batching, and quantization. | Module 1, Module 3 |
| **SGLang / TGI** | LLM inference and serving frameworks supported in the ROCm AI ecosystem alongside vLLM. | Module 1, Module 3 |
| **PagedAttention** | Memory management mechanism in vLLM that stores the KV cache in page-like blocks. | Module 3 |
| **KV cache** | Key-Value cache managed in page-like blocks by vLLM during LLM serving. | Module 3 |
| **Continuous batching** | Dynamic batching of active inference requests in vLLM to increase serving throughput. | Module 3 |
| **Quantization** | Using lower numerical precision during inference/serving (e.g., in vLLM) to reduce memory usage. | Module 3 |

## 9. Performance, profiling & optimisation

| Term | Definition | Module |
| :--- | :--- | :--- |
| **Roofline model** | Performance model plotting FLOP/s against arithmetic intensity (`I`) to determine whether HBM bandwidth or compute throughput sets a kernel's ceiling. | Module 5 |
| **Arithmetic intensity (`I`)** | Floating-point operations performed divided by bytes transferred between HBM and the GPU (FLOP/byte; e.g., FP32 SAXPY is 2 FLOP / 12 bytes ≈ 0.17 FLOP/byte). | Module 5 |
| **Ridge point** | The arithmetic intensity where the memory-bandwidth roof (`B × I`) meets the compute-throughput ceiling, dividing memory-bound and compute-bound regimes. | Module 5 |
| **Memory-bound** | Regime left of the ridge point where HBM bandwidth sets the performance ceiling; optimized by moving fewer bytes, coalescing accesses, and reusing data. | Module 5 |
| **Compute-bound** | Regime right of the ridge point where compute throughput sets the ceiling; optimized via libraries/MFMA, reducing work, or lowering precision. | Module 5 |
| **Overhead-dominated** | Regime where kernel launches, synchronization, or tiny kernels dominate elapsed time (sitting below the roofline); optimized by batching or fusing work. | Module 5 |
| **Memory coalescing** | Access pattern where neighboring wavefront lanes access neighboring global-memory addresses, combining into fewer, wide, aligned transactions. | Module 5 |
| **Strided access** | Access pattern where neighboring lanes access addresses separated by a stride (e.g., matrix columns), causing many memory transactions and lower effective bandwidth. | Module 5 |
| **LDS tiling** | Optimization staging a 2D tile in on-chip LDS row-wise (coalesced load), calling `__syncthreads()`, and reading with swapped indices so global writes are also coalesced. | Module 5 |
| **Bank conflict** | Contention in LDS during transposed reads, reduced in the optimized transpose kernel via `+1` padding (`tile[TILE][TILE + 1]`). | Module 5 |
| **Occupancy** | Profiling metric collected by `rocprofv3` indicating active wavefronts on a CU, influenced by block size and resource usage. | Module 1, Module 5 |
| **Operator fusion** | Combining consecutive operations (e.g., `conv + bn + relu` in MIOpen or pointwise ops in `torch.compile()`) into one kernel to avoid intermediate HBM traffic and launch overhead. | Module 3 |
| **TFLOPS / PFLOPS** | Compute throughput units: TeraFLOPS (`10^12` FLOP/s) and PetaFLOPS (`10^15` FLOP/s). | Module 1, Module 2, Module 5 |
| **SAXPY** | Single-precision `A·X Plus Y` (`y[i] = a*x[i] + y[i]`), a memory-bound kernel (~0.17 FLOP/byte) used to evaluate effective bandwidth across block sizes. | Module 5 |
| **GEMM** | General Matrix Multiply (`D = α·A·B + β·C`), accounting for 70–90% of AI compute and accelerated by MFMA in `rocBLAS` and `hipBLASLt`. | Module 2, Module 3, Module 5 |

## Acronym quick-index

- **ALU** → Arithmetic Logic Unit
- **API** → Application Programming Interface
- **BF16** → 16-bit floating-point format (1 sign, 8 exponent, 7 fractional bits)
- **BLAS** → Basic Linear Algebra Subprograms (Level 1/2/3 dense linear algebra standard)
- **BSR** → Block Sparse Row
- **CDNA** → AMD data-center compute GPU architecture (Instinct)
- **CFD** → Computational fluid dynamics
- **CLI** → Command-line interface
- **CNN** → Convolutional neural network
- **COO** → Coordinate list
- **CPU** → Central processing unit
- **CSC** → Compressed Sparse Column
- **CSR** → Compressed Sparse Row
- **CU** → Compute Unit
- **CV** → Computer vision
- **DRAM** → Host system memory
- **DSL** → Domain-specific language
- **ELL** → Fixed-width sparse matrix format
- **FEM** → Finite element method
- **FFT** → Fast Fourier Transform
- **FLOP** → Floating-point operation
- **FP4 / FP6 / FP8 / FP16 / FP32 / FP64** → 4-, 6-, 8-, 16-, 32-, and 64-bit floating-point formats
- **FSDP** → Fully Sharded Data Parallel
- **GCN** → Pre-CDNA AMD GPU architecture (MI25/MI50)
- **GDDR** → Graphics/workstation GPU memory (e.g., GDDR6)
- **GELU** → Activation function supported via MIOpen graph API
- **GEMM** → Matrix–matrix multiplication (`D = α·A·B + β·C`)
- **GEMV** → Matrix–vector multiplication (BLAS Level 2)
- **GNN** → Graph Neural Network
- **GPGPU** → General-purpose computing on GPUs
- **GPU** → Graphics Processing Unit
- **GRU** → Gated recurrent unit
- **HBM** → Stacked global GPU memory (HBM3, HBM3E, HBM4)
- **HF** → Hugging Face
- **HIP** → Heterogeneous-compute Interface for Portability
- **HSA** → Runtime layer beneath HIP/libraries managing GPU resources
- **HYB** → Hybrid ELL + COO sparse format
- **INT8** → 8-bit integer format
- **ISA** → Instruction set architecture
- **KV** → Key-Value (as in KV cache)
- **L1 / L2** → Level 1 (per-CU) and Level 2 (per-XCD) on-chip caches
- **LDS** → On-chip shared memory per Compute Unit
- **LLM** → Large language model
- **LoRA / QLoRA** → Low-Rank Adaptation / Quantized Low-Rank Adaptation (LLM fine-tuning methods)
- **LSTM** → Long short-term memory
- **LU** → Lower–upper triangular matrix decomposition (`A = L · U`)
- **MFMA** → Matrix multiply-accumulate engine/instruction (`V_MFMA_*`)
- **ML** → Machine learning
- **MMA** → Matrix multiply-accumulate
- **MoE** → Mixture-of-Experts
- **MRI** → Magnetic resonance imaging (reconstruction via `rocFFT`)
- **NCCL** → NVIDIA collective communications library (counterpart to RCCL)
- **OOB** → Outside matrix boundary
- **OS** → Operating system
- **PCA** → Principal component analysis
- **PCIe** → Peripheral interconnect for host-to-GPU and multi-card scaling
- **PDE** → Partial differential equation
- **PEFT** → Parameter-efficient fine-tuning
- **PFLOPS** → PetaFLOP/s (`10^15` FLOP/s)
- **PMC** → Performance monitoring counter (`--pmc` in `rocprofv3`)
- **PRNG** → Pseudo-Random Number Generator
- **PTX** → NVIDIA intermediate target emitted by `nvcc`
- **QR** → Orthonormal–upper triangular decomposition (`A = Q · R`)
- **QRNG** → Quasi-Random Number Generator
- **RCCL** → AMD's NCCL counterpart for ROCm GPU collectives
- **RDNA** → AMD GPU architecture for workstation/consumer compute and graphics
- **ReLU** → Activation function supported in MIOpen
- **RHEL** → Red Hat Enterprise Linux
- **RNG** → Random number generation
- **RNN** → Recurrent neural network
- **RoCE** → Inter-node networking fabric for RCCL
- **ROCm** → AMD's open-source software stack for GPU computing
- **SAXPY** → Single-precision `A·X Plus Y` (`y = a·x + y`)
- **SDDMM** → Sparse matrix operation in `rocSPARSE`
- **SIMD** → Single Instruction, Multiple Data
- **SIMT** → Single Instruction, Multiple Threads
- **SLES** → SUSE Linux Enterprise Server
- **SMI** → System Management Interface (`amd-smi`, `ROCm SMI`)
- **SPD** → Symmetric positive-definite
- **SpGEMM / SpMM / SpMV** → Sparse matrix-matrix, sparse-dense matrix, and sparse matrix-vector operations
- **SPMD** → Single Program, Multiple Data
- **SVD** → Singular value decomposition (`A = U · Σ · Vᵀ`)
- **TCP/IP** → Inter-node networking fabric for RCCL
- **TFLOPS** → TeraFLOP/s (`10^12` FLOP/s)
- **TGI** → LLM serving framework supported in the ROCm AI ecosystem
- **VGPR** → Vector general-purpose register (thread-private on-chip register)
- **vLLM** → LLM inference and serving engine on ROCm
- **WMMA** → AI matrix accelerators on RDNA GPUs
- **XCD** → Accelerator Complex Die
- **xGMI** → Intra-node GPU-to-GPU interconnect used by RCCL
- **ZeRO** → Zero Redundancy Optimizer (DeepSpeed distributed training sharding strategy, e.g., ZeRO-3)
