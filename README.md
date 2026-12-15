# AMD AI DevDay Paris — ROCm Certified Associate Notes

Study notes, cheatsheets, and reproducible lab environments for the **AMD AI DevDay Paris** session and the **ROCm Certified Associate** course:

> *ROCm Certification — Level 1: An Introduction to AMD GPUs and ROCm for AI and HPC*

Everything here is distilled from the official course slides (5 modules) plus the event page, organised module by module.

---

## Course at a glance

| Module | Title | Focus |
|--------|-------|-------|
| **1** | GPUs, ROCm, and HIP | What a GPU is; the ROCm stack; HIP; the four daily tools |
| **2** | AMD Instinct Architecture | Instinct lineage → MI300X → CU → SIMD → MFMA → memory hierarchy; execution model; CDNA vs RDNA |
| **3** | ROCm Libraries and AI Frameworks | Compute libraries, PyTorch on ROCm, RCCL, vLLM |
| **4** | HIP Programming and Porting from CUDA | Host/device programming, vector add, error checking, events, HIPIFY |
| **5** | Profiling and Performance Optimizations | Roofline + rocprofv3, LDS tiling, block-size tuning, FP16/BF16 GEMM |

---

## Repository layout

```text
.
├── README.md                          # this index
├── rocm-certified-associate.md        # full course notes (all 5 modules) + key numbers + command cheat-sheet
├── terminologies.md                   # course-wide glossary (themed tables + acronym index)
├── pre-requirements.md                # event pre-requirements + environment setup paths
├── introduction.md                    # AMD DevDay intro talk notes
├── huggingface-talks.md               # Hugging Face talk notes
├── beyond-faster-kernels.md           # (placeholder)
│
├── module-1-gpus-rocm-hip/            # Module 1 notes
├── module-2-instinct-architecture/    # Module 2 notes + wavefront/latency deep dive
├── module-3-rocm-libraries/           # Module 3 notes, cheatsheets, GEMM deep dive, Lab 3, lab env
├── module-4-hip-programming/          # Module 4 notes, HIP/CUDA-porting cheatsheets, lab env
├── module-5-profiling-and-optimization/  # Module 5 notes + 2D-grid/coalescing deep dive
│
└── scripts/                           # local environment check + Jupyter setup
```

---

## Module guides

| Module | Notes | Cheatsheets & deep dives | Labs / environment |
|--------|-------|--------------------------|--------------------|
| 1 | [module-1-gpus-rocm-hip](module-1-gpus-rocm-hip/README.md) | — | — |
| 2 | [module-2-instinct-architecture](module-2-instinct-architecture/README.md) | [wavefronts & latency](module-2-instinct-architecture/wavefronts-and-latency.md) | — |
| 3 | [module-3-rocm-libraries](module-3-rocm-libraries/README.md) | [libraries cheatsheet](module-3-rocm-libraries/cheatsheet-libraries.md) · [GEMM & linear algebra](module-3-rocm-libraries/gemm-linear-algebra.md) | [Lab 3 (GEMM)](module-3-rocm-libraries/labs/README.md) · [env](module-3-rocm-libraries/env/README.md) |
| 4 | [module-4-hip-programming](module-4-hip-programming/README.md) | [HIP cheatsheet](module-4-hip-programming/cheatsheet-hip.md) · [CUDA→HIP porting](module-4-hip-programming/cheatsheet-cuda-to-hip.md) | [env](module-4-hip-programming/env/README.md) |
| 5 | [module-5-profiling-and-optimization](module-5-profiling-and-optimization/README.md) | [2D grids & coalescing](module-5-profiling-and-optimization/2d-grids-coalescing-and-strided-access.md) | — |

---

## Reference

- **Full course notes:** [`rocm-certified-associate.md`](rocm-certified-associate.md) — all five modules in one file, with a "key numbers to remember" section and a command cheat-sheet.
- **Glossary:** [`terminologies.md`](terminologies.md) — every acronym and term, grouped by theme, with an alphabetical acronym index.
- **Pre-requirements:** [`pre-requirements.md`](pre-requirements.md) — what to bring and how to set up an environment (cloud / Linux+AMD GPU / Docker / local tooling).

---

## Quick start

### Local tooling (any OS — notebooks only, no GPU)

```bash
bash scripts/setup-local-tooling.sh
source .venv/bin/activate
jupyter lab
```

### Check whether this machine can run ROCm

```bash
bash scripts/check-environment.sh
```

### Reproducible lab containers (Linux + AMD GPU)

```bash
# Module 3 — rocBLAS / MIOpen
cd module-3-rocm-libraries/env && docker compose up --build

# Module 4 — HIP
cd module-4-hip-programming/env && docker build -t rocm-mod4-lab . && docker run -it --rm \
  --device=/dev/kfd --device=/dev/dri --group-add video -v "$PWD":/workspace rocm-mod4-lab
```

> ROCm requires **Linux + an AMD GPU** (no macOS/Apple Silicon support). On a Mac, use the **AMD Instinct Developer Cloud** — see [`pre-requirements.md`](pre-requirements.md).

---

## Source

- Event: *AMD AI DevDay Paris* — <https://amd.cventevents.com/event/2f179181-0f2f-4d6e-a2e4-6393d977e976/welcome>
- Slides: `Slides---ROCm-Certified-Associate.pdf` (125 slides, AMD, Level 1)
- AMD AI Developer Program: <https://developer.amd.com/ai-developer-program/>

> Figures such as peak PFLOPS and some memory-hierarchy bandwidths/latencies are from the slides and may be theoretical or approximate; they are labelled as such in the notes.

---

## License

This repository is licensed under the **GNU General Public License v3.0** — see [`LICENSE`](LICENSE).
