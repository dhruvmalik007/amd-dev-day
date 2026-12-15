# ROCm Module 3 Lab Environment

Reproducible Docker-based lab environment for **Module 3: ROCm Libraries and AI Frameworks** (rocBLAS/hipBLASLt, MIOpen, rocFFT, rocSOLVER, rocRAND, rocSPARSE, rocPRIM, Triton, PyTorch on ROCm, `torch.compile()`, and RCCL).

## Prerequisites

- Linux host (Ubuntu) with an AMD Instinct or Radeon GPU
- Host AMD GPU driver (`amdgpu`) installed with `/dev/kfd` and `/dev/dri` present
- Docker and Docker Compose (`docker compose`)

## Build and Run

Using Docker Compose:

```bash
docker compose up --build -d
```

Or using `docker build` and `docker run` directly with standard ROCm device flags:

```bash
docker build -t rocm-module3-lab .
docker run --rm -it \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add=video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --ipc=host \
  --shm-size=8gb \
  -p 8888:8888 \
  -v "$(pwd):/workspace" \
  rocm-module3-lab
```

## Open JupyterLab

1. Check the container logs to retrieve the JupyterLab access URL and token:
   ```bash
   docker compose logs -f rocm-lab
   ```
2. Open `http://localhost:8888` in your browser and paste the token from the logs.

## rocBLAS linear-algebra example

The `src/gemm_operations.cpp` program exercises the four reductions described in
[`../gemm-linear-algebra.md`](../gemm-linear-algebra.md): GEMM, GEMV (`n=1`), GER
(`k=1`), and strided-batched GEMM. Each result is checked against a CPU reference
and prints `PASS`/`FAIL`.

```bash
make        # build with hipcc -> ./gemm_operations
make run    # build and run
make clean
```

Expected output:

```text
GEMM  C = A*B                   : PASS
GEMV  y = A*x  (GEMM n=1)       : PASS
GER   A = a*x*y^T + A (GEMM k=1): PASS
SBGEMM C_i = A_i*B_i (batch 2)  : PASS
---
RESULT: PASS
```

> `rocBLAS` is column-major (like cuBLAS); the example arrays are stored column-major.

## What to Verify

Run the verification script inside the running container:

```bash
docker compose exec rocm-lab bash scripts/verify-env.sh
```

Verify that all checks report `[PASS]`:
- `rocminfo | grep gfx` detects your AMD GPU `gfx` architecture
- `rocblas-bench --help` executes cleanly
- `libMIOpen` is present
- `python3 -c "import torch; print(torch.version.hip, torch.cuda.is_available())"` prints a HIP version and `True`
- Core ROCm libraries (`librocblas`, `libhipblaslt`, `libMIOpen`, `librocfft`, `librocsolver`, `librocrand`, `librocsparse`, `librccl`) are present in `/opt/rocm/lib`
