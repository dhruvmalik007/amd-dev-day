# Module 1 — GPUs, ROCm, and HIP

> Condensed module notes from the ROCm Certified Associate (Level 1) slides.
> Full cross-module reference: [`../rocm-certified-associate.md`](../rocm-certified-associate.md).

## Objectives

- **GPU introduction** — what a GPU is and why GPUs dominate AI/HPC; where AMD sits in the compute landscape.
- **AMD ROCm stack** — ecosystem architecture, releases, and compatibility; map a ROCm version to GPU, LLVM target, and supported OS.
- **HIP** — what HIP is (not emulation) and how it maps to CUDA; one source compiles for AMD or NVIDIA.
- **ROCm tools** — `amd-smi`, `rocminfo`, `hipcc`, `rocprofv3` — the daily workflow (monitor, query, compile, profile).

---

## What is a GPU?

- **GPU = Graphics Processing Unit**, born from graphics (each pixel computed independently → naturally parallel).
- GPUs are not fast just because of parallelism — they **hide memory latency by keeping thousands of threads in flight**.
- Timeline: ~2004 GPGPU → ~2012 deep learning exploits GPUs → today essentially all AI training and most HPC runs on GPUs.
- This course focuses on **data-centre GPUs (AMD Instinct)**.
- Economic driver: **10–100× more compute per dollar and per watt** than CPUs for data-parallel workloads.

## CPU vs GPU — the fundamental tradeoff

| | CPU — latency optimised | GPU — throughput optimised |
|---|---|---|
| Cores | 8–128 powerful cores | thousands of simple ALUs |
| Caches | large (MBs per core) | small, but huge memory bandwidth |
| Execution | branch prediction, out-of-order | **no branch prediction, in-order** |
| Good at | serial, branchy, irregular code | data-parallel **SIMT** workloads |
| Example | EPYC 9754 ≈ 18–25 TFLOPS BF16 | MI300X ≈ 1300 TFLOPS FP16/BF16 |

## Why GPUs for AI and HPC?

Both expose massive parallel numerical work: AI (matrix/convolution/attention/reduction/element-wise) and HPC (weather, molecular dynamics, CFD, genomics).

---

## The AMD ROCm software stack

**ROCm = AMD's open software stack for GPU computing** (runtime, compilers, libraries, tools). Open source, CUDA source portability via HIP/hipify, deployed at scale (Azure MI300X, OCI MI355X, El Capitan MI300A, Frontier MI250X).

```text
AI & HPC Applications / AI Ecosystem
  Hugging Face · PyTorch · JAX · TensorFlow · ONNX · Triton · DeepSpeed · vLLM/SGLang
AMD ROCm
  Libraries (Math, ML, CV) · Libraries (Comms, Primitives) · Tools · Compilers · Runtimes
System
  AMD GPU Driver
Hardware
  AMD Instinct | AMD Radeon
Supported OS: Ubuntu · Debian · RHEL · Oracle Linux · Rocky Linux · SLES · Windows (limited)
```

| Role | Components |
|------|-----------|
| ML / CV | CK · MIGraphX · MIOpen · MIVisionX · RPP · rocAL · rocDecode · rocJPEG · rocPyDecode |
| COMM | RCCL · rocSHMEM |
| MATH | hipBLAS · hipBLASLt · hipFFT · hipRAND · hipSOLVER · hipSPARSE · rocBLAS · rocFFT · rocSOLVER · rocWMMA · Tensile · hipfort · half |
| PRIMITIVES | hipCUB · hipTensor · rocPRIM · rocThrust |
| TOOLS | AMD SMI · ROCm SMI · rocminfo · rocprofv3 · Compute Profiler · Systems Profiler · HIPIFY · ROCgdb |
| COMPILERS | HIPCC · ROCm compilers · FLANG |
| RUNTIME | HIP Runtime |

## Releases & compatibility (GPU → architecture → LLVM target)

For a given GPU family the **hardware target is fixed**; ROCm support is **release-specific**.

| Product | Architecture | LLVM target |
|---------|--------------|-------------|
| MI355X · MI350X · MI350P | CDNA 4 | `gfx950` |
| MI325X · MI300X · MI300A | CDNA 3 | `gfx942` |
| MI250X · MI250 · MI210 | CDNA 2 | `gfx90a` |
| MI100 | CDNA 1 | `gfx908` |
| RX 9070/9060 · AI PRO R9700 | RDNA 4 | `gfx1200`/`gfx1201` |
| RX 7900/7800/7700 · PRO W7900/W7800 | RDNA 3 | `gfx1100`/`gfx1101` |

For MI300X: target `gfx942`, or `--offload-arch=gfx942` for lower-level build flows.

---

## HIP — Heterogeneous-compute Interface for Portability

- One source (`my_kernel.hip`) compiles for **AMD** (`hipcc` → `amdclang++` → AMD ISA) or **NVIDIA** (`nvcc` → PTX).
- CUDA-like syntax: `__global__`, `<<<grid,block>>>`, `threadIdx`, `blockIdx`.
- HIP vs CUDA: kernel body is **identical**; only the API prefix differs (`hipMalloc`/`cudaMalloc`, `hipMemcpy`/`cudaMemcpy`, `hipFree`/`cudaFree`). `hipify-perl` renames automatically.

## The four ROCm tools (monitor → query → compile → profile)

| Tool | What it does | When you use it |
|------|--------------|-----------------|
| `amd-smi` | GPU dashboard: temp, clocks, memory, power, utilization | quick health check |
| `rocminfo` | Lists GPUs/CPUs: name, CU count, ISA, wavefront, clocks | first thing after install |
| `hipcc` | HIP compiler, auto-detects GPU | `hipcc -O3 -o out in.hip` |
| `rocprofv3` | Kernel times, HW counters, occupancy | `rocprofv3 --stats --kernel-trace -- ./app` |

---

## Module 1 summary

GPUs are throughput-optimised hardware (order-of-magnitude speedups on data-parallel work); ROCm is AMD's open stack of drivers/tools/APIs; HIP is AMD's portable C++ runtime API + kernel language; the four tools cover monitor/query/compile/profile.

**Next:** [Module 2 — AMD Instinct Architecture](../module-2-instinct-architecture/README.md)
