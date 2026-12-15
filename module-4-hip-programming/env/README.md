# Module 4 Lab: HIP Programming & Porting from CUDA to HIP

Reproducible Docker-based lab environment for **ROCm Certification Level 1 — Module 4** on a Linux host with an AMD GPU.

## Prerequisites

- Linux host with an AMD GPU supported by ROCm
- ROCm kernel driver (`amdgpu` / `/dev/kfd` and `/dev/dri`) installed on the host
- Docker Engine

## Build and Run via Docker

Build the lab image:

```bash
docker build -t rocm-mod4-lab .
```

Run an interactive container with the workspace mounted and standard ROCm device flags:

```bash
docker run -it --rm \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  -v "$(pwd)":/workspace \
  rocm-mod4-lab
```

Inside the container, verify the ROCm/HIP environment:

```bash
bash scripts/verify-env.sh
```

## Build and Run via Makefile

Build all lab binaries (`vector_add`, `saxpy`, `transpose`) and run them:

```bash
make all
make run
```

Individual targets:

```bash
make vector_add
make saxpy
make transpose
make clean
```

## Expected Output

- `scripts/verify-env.sh`: prints `[PASS]` for `hipcc --version`, `rocminfo | grep gfx`, `rocm-smi`, and the tiny HIP hello kernel, ending with `OVERALL: PASS`.
- `./vector_add`: prints `Vector Add: N=1048576, Errors=0 - PASS` and the first 5 elements (`C[0] = 0.0` through `C[4] = 12.0`).
- `./saxpy`: sweeps threads-per-block (`64`, `128`, `256`, `512`), printing average kernel time (`ms`), effective bandwidth (`GB/s`), and `PASS` for each configuration.
- `./transpose`: runs both `Transpose Baseline (1024x1024)` and `Transpose LDS-Tiled (1024x1024)`, printing elapsed time (`ms`), `Errors=0`, and `PASS` for each.
