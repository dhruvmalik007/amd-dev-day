# Module 3 — Lab 3: GEMM with rocBLAS

## Objective

Implement and benchmark a **General Matrix Multiply** on the GPU using `rocBLAS`:

$$
C = \alpha \cdot A \cdot B + \beta \cdot C
$$

with `A = M×K`, `B = K×N`, `C = M×N` (all `1024×1024`), `alpha = 1.0`, `beta = 0.1`.

The program:

1. fills `A`, `B`, `C` with reproducible random data (`srand(42)`),
2. runs **one warm-up** GEMM (excluded from timing),
3. benchmarks **20** GEMMs with **HIP events** and reports average ms and **GFLOPS**,
4. (extra) spot-checks a few output elements against a CPU reference.

## Build & run

Inside the Module 3 lab container (see [`../env/`](../env/)):

```bash
make        # hipcc ... -lrocblas  ->  ./lab3_gemm
make run    # build and run
make clean
```

Or manually:

```bash
hipcc -O2 -std=c++17 -I/opt/rocm/include lab3_gemm.cpp -o lab3_gemm -L/opt/rocm/lib -lrocblas
./lab3_gemm
```

## Expected output

```text
=== rocBLAS SGEMM ===
Size:    1024x1024x1024
Time:    <average ms>
GFLOPS:  <throughput>
Verify:  PASS
```

(The `Verify:` line is an addition — see below. On a MI300X-class GPU, FP32 SGEMM should land in the tens of TFLOP/s.)

## Why it is written this way

| Element | Reason |
|---------|--------|
| `rocblas_handle` | Library state / execution context (the cuBLAS-handle equivalent). |
| Column-major leading dimensions `lda=M`, `ldb=K`, `ldc=M` | rocBLAS is **column-major** (like cuBLAS); the leading dimension is the number of rows of the stored matrix. |
| `rocblas_operation_none` | No transpose: `op(A)=A`, `op(B)=B`. |
| Warm-up run | The first call may include runtime init, kernel load/JIT, cache population and **library autotuning** — exclude it from timing. |
| HIP events, not CPU timers | GPU work is asynchronous; CPU timers are misleading. |
| 20 iterations then `ms /= 20` | Averages out noise; the event pair brackets the whole loop. |
| `beta = 0.1` | Each of the 20 calls accumulates into `C` (`C = alpha·A·B + beta·C`); fine for benchmarking, but note the result is not a single `A·B`. |
| `2*M*N*K` FLOPs | Each output element is `K` multiply-adds; divide by time to get GFLOPS. |

## Fixes vs. the original snippet

1. **`h_C` initialisation loop bound** — the original used `for (i = 0; i < K*N; i++) h_C[i] = ...`, but `h_C` is `M×N`. This is only harmless because `M == N == K` here; it is a latent out-of-bounds / under-initialisation bug if the dimensions ever differ. Fixed to `i < M*N`.
2. **Missing includes / error checks** — added `<rocblas/rocblas.h>`, `<hip/hip_runtime.h>`, `<cstdlib>`, `<cmath>` and `HIP_CHECK` / `ROCBLAS_CHECK` wrappers so failures are reported instead of silently producing wrong results.
3. **Host allocation check** — `malloc` return values are checked.
4. **`hipEventDestroy`** — the two events are now destroyed (the original leaked them).
5. **Correctness spot-check (extra)** — runs one clean `beta=0` GEMM into a fresh buffer and compares 4 elements (`C[0][0]`, `C[1][2]`, `C[511][511]`, `C[1023][1023]`) against a CPU reference.

## Things to try

- Sweep `M`, `N`, `K` (e.g. 256, 512, 1024, 2048, 4096) and plot GFLOPS — small sizes are launch/overhead-bound, large sizes approach the compute roof.
- Compare `alpha`/`beta` choices: `beta=0` overwrites `C`; `beta=1` accumulates (`C += alpha·A·B`).
- Compare precisions: `rocblas_gemm_ex` with FP16/BF16 inputs + FP32 accumulation (MFMA), and see the throughput/accuracy trade-off (Module 5).
- Profile with `rocprofv3 --kernel-trace --stats -- ./lab3_gemm` to see the kernel time and where the time goes.

## See also

- [`../../gemm-linear-algebra.md`](../../gemm-linear-algebra.md) — how BLAS operations reduce to GEMM.
- [`../cheatsheet-libraries.md`](../cheatsheet-libraries.md) — rocBLAS / hipBLASLt / MIOpen cheatsheet.
- [`../../env/src/gemm_operations.cpp`](../env/src/gemm_operations.cpp) — GEMM/GEMV/GER/strided-batched reference program.
