# Linear Algebra Operations via GEMM (rocBLAS / hipBLASLt)

> Module 3 companion — how the BLAS linear-algebra routines are expressed and implemented in terms of **GEMM** on AMD ROCm.
> Grounded in the Module 3 slides (rocBLAS/hipBLASLt, BLAS levels, `D = α·A·B + β·C`, MFMA, implicit-GEMM) plus the standard BLAS definitions.

---

## 1. Why everything reduces to GEMM

- **70–90% of AI compute is GEMM** (matrix–matrix multiply). Every linear layer, every attention head, and many convolutions are GEMMs (Module 3 slides).
- GEMM is the operation the hardware is built for: `rocBLAS`/`hipBLASLt` dispatch to the **MFMA** matrix engine, with tile sizes chosen per CDNA generation to maximise **LDS** reuse and keep the MFMA units busy.
- So the practical rule is: **express your linear-algebra operation as (or via) a GEMM**, and let the library do the tuning. Only drop to Triton or raw HIP when the operation can't be expressed as a library call.

---

## 2. The GEMM contract

$$
D = \alpha \cdot \mathrm{op}(A)\cdot\mathrm{op}(B) + \beta \cdot C
$$

| Symbol | Shape | Meaning |
|--------|-------|---------|
| `op(A)` | `m × k` | `A`, `Aᵀ`, or `Aᴴ` (none / transpose / conjugate-transpose) |
| `op(B)` | `k × n` | `B`, `Bᵀ`, or `Bᴴ` |
| `C`, `D` | `m × n` | input accumulator `C` and result `D` (may alias) |
| `α`, `β` | scalar | scaling of the product and of the accumulator |

**The 2×2 transpose combinations** (`transa` × `transb`):

| Name | `op(A)` | `op(B)` | Notes |
|------|---------|---------|-------|
| **NN** | `A` | `B` | plain `C = αAB + βC` |
| **NT** | `A` | `Bᵀ` | most common in DL (`Y = X·Wᵀ`) |
| **TN** | `Aᵀ` | `B` | used by backward passes |
| **TT** | `Aᵀ` | `Bᵀ` | `C = αAᵀBᵀ + βC` |

**α / β semantics:**

| α | β | Result |
|---|---|--------|
| `1` | `0` | `C = A·B` (overwrite) |
| `1` | `1` | `C += A·B` (accumulate) |
| `α` | `0` | `C = α·A·B` |
| `α` | `β` | `C = α·A·B + β·C` |

> **Storage gotcha:** `rocBLAS` is **column-major** (like cuBLAS). To compute a row-major `C = A·B`, call GEMM on the transposed problem (`Cᵀ = Bᵀ·Aᵀ`), or swap the operands and `m`/`n`. `hipBLASLt` is row-major-oriented. Always check the leading dimensions.

**Leading dimensions (column-major):** `lda ≥ max(1, rows of A)`, `ldb ≥ max(1, rows of B)`, `ldc ≥ max(1, m)`. The leading dimension lets a matrix be a view into a larger buffer (e.g., a sub-block or a batch slice).

---

## 3. The BLAS levels and their routines

| Level | Operates on | Routines (from the slides + BLAS) | Typical GEMM relationship |
|-------|-------------|-----------------------------------|---------------------------|
| **1** | vector–vector | `AXPY`, `DOT`, `SCAL`, `NRM2` | no GEMM (BLAS-1) |
| **2** | matrix–vector | `GEMV`, `TRSV` | GEMM with `n = 1` |
| **3** | matrix–matrix | `GEMM`, `TRSM` (+ `SYRK`, `SYR2K`, `SYMM`, `TRMM`, `GER`) | *is* GEMM / built on it |

The slides list exactly: Level 1 `AXPY, DOT, SCAL, NRM2`; Level 2 `GEMV, TRSV`; Level 3 `GEMM, TRSM`.

---

## 4. Reducing each operation to GEMM

### 4.1 Level 1 — vector operations (not GEMM, for reference)

| Routine | Formula | Notes |
|---------|---------|-------|
| `AXPY` | `y = α·x + y` | memory-bound |
| `DOT` | `r = xᵀ·y` | reduction |
| `SCAL` | `x = α·x` | |
| `NRM2` | `r = ‖x‖₂` | Euclidean norm |

These have arithmetic intensity ≈ 0.17–0.5 FLOP/byte and are **memory-bound** — no MFMA involved.

### 4.2 Level 2 — matrix–vector as GEMM with `n = 1`

$$
y = \alpha\cdot \mathrm{op}(A)\cdot x + \beta\cdot y
$$

| GEMV piece | GEMM equivalent |
|------------|-----------------|
| `A` (`m × k`) | `op(A)`, `m × k` |
| `x` (`k`) | `B`, a `k × 1` matrix |
| `y` (`m`) | `C`, an `m × 1` matrix |
| → | GEMM with **`n = 1`** |

`GER` (rank-1 update) is the other extreme — **`k = 1`**:

$$
A = \alpha\cdot x\cdot y^{\mathsf T} + A \quad\Longrightarrow\quad \text{GEMM with } k=1
$$

`TRSV` (triangular solve) is a sequential dependency chain and does **not** reduce cleanly to GEMM — it is the Level-2 analog of `TRSM`.

### 4.3 Level 3 — matrix–matrix

| Routine | Formula | GEMM view |
|---------|---------|-----------|
| **GEMM** | `C = α·op(A)·op(B) + β·C` | the base operation |
| **SYRK** | `C = α·A·Aᵀ + β·C` (or `Aᵀ·A`) | GEMM with `op(B) = op(A)ᵀ`; only the triangle is computed |
| **SYR2K** | `C = α·A·Bᵀ + α·B·Aᵀ + β·C` | two GEMMs (or one GEMM with concatenated operands) |
| **SYMM** | `C = α·A·B + β·C`, `A` symmetric | GEMM with a symmetric operand (half the FLOPs) |
| **TRMM** | `B = α·op(A)·B`, `A` triangular | GEMM masked to a triangle |
| **TRSM** | `op(A)·X = α·B` → `X = α·op(A)⁻¹·B` | GEMM-like, but a triangular solve (back/forward substitution) |

> `SYRK`/`SYR2K`/`SYMM` exploit symmetry to halve the work; `TRMM`/`TRSM` exploit the zero triangle. `TRSM` is *not* a GEMM — it has a recurrence — but it is implemented with the same tiling and MFMA machinery and is often **fused** with a preceding GEMM (e.g., `X = A⁻¹B` in solvers).

### 4.4 Batched and strided-batched GEMM

Many small independent GEMMs are common in DL (per-head attention, per-expert MoE, per-image conv):

| Variant | Meaning |
|---------|---------|
| **Batched GEMM** | `C_i = α·A_i·B_i + β·C_i` for `i = 0..batch_count-1`; arrays of pointers to each matrix |
| **Strided-batched GEMM** | same, but the matrices are contiguous with a fixed `stride_a`, `stride_b`, `stride_c` between them — one call, one launch |

Strided-batched is preferred when the batch is regular (it avoids `batch_count` launches); pointer-batched is used when shapes/pointers are irregular.

### 4.5 Grouped GEMM

`rocblas_gemm_grouped` / hipBLASLt grouped matmul: many GEMMs with **different shapes** in a single call (e.g., variable sequence lengths, MoE experts). One launch amortises overhead across heterogeneous problems.

---

## 5. GEMM in deep learning

| DL operation | GEMM formulation |
|--------------|------------------|
| **Linear / fully-connected layer** | `Y = X·Wᵀ + b` → GEMM (NT) + bias (hipBLASLt fused) |
| **Convolution** | `im2col` + GEMM, or **implicit GEMM** — `MIOpen` picks per shape (Winograd / GEMM / direct / implicit-GEMM) |
| **Attention scores** | `S = Q·Kᵀ` → GEMM |
| **Attention output** | `O = softmax(S)·V` → GEMM (after softmax) |
| **Backward (weights)** | `dW = dYᵀ·X` → GEMM (TN) |
| **Backward (input)** | `dX = dY·W` → GEMM (NN) |

**Fused epilogue (hipBLASLt):** instead of separate GEMM → bias → activation kernels, hipBLASLt fuses them into one:

$$
Y = \mathrm{Activation}\big(\alpha\cdot A\cdot B + \beta\cdot C + \text{bias}\big)
$$

This removes intermediate HBM round-trips and kernel-launch overhead (the same "operator fusion" idea as `MIOpen`'s `conv + bias + activation`).

---

## 6. rocBLAS API examples

### 6.1 Handle and GEMM

```c
#include <rocblas/rocblas.h>

rocblas_handle handle;
rocblas_create_handle(&handle);

// C = alpha * op(A) * op(B) + beta * C
// op(A): m x k   op(B): k x n   C: m x n
rocblas_status st = rocblas_sgemm(
    handle,
    rocblas_operation_none,        // transa
    rocblas_operation_none,        // transb
    m, n, k,                       // dimensions
    &alpha,
    d_A, lda,                      // A, leading dimension
    d_B, ldb,                      // B, leading dimension
    &beta,
    d_C, ldc);                     // C, leading dimension

rocblas_destroy_handle(handle);
```

### 6.2 GEMV (Level 2)

```c
// y = alpha * op(A) * x + beta * y
rocblas_sgemv(handle,
              rocblas_operation_none,
              m, n, &alpha,
              d_A, lda,
              d_x, incx,               // incx = 1 for contiguous
              &beta,
              d_y, incy);
```

### 6.3 GER (rank-1 update, `k = 1`)

```c
// A = alpha * x * y^T + A     (A is m x n)
rocblas_sger(handle, m, n, &alpha,
             d_x, incx, d_y, incy,
             d_A, lda);
```

### 6.4 Strided-batched GEMM

```c
// C_i = alpha * op(A_i) * op(B_i) + beta * C_i, for i in [0, batch_count)
rocblas_sgemm_strided_batched(
    handle,
    rocblas_operation_none, rocblas_operation_none,
    m, n, k, &alpha,
    d_A, lda, stride_a,
    d_B, ldb, stride_b,
    &beta,
    d_C, ldc, stride_c,
    batch_count);
```

### 6.5 Mixed precision with `rocblas_gemm_ex`

`rocblas_gemm_ex` lets input, compute, and output types differ — e.g., **FP16 inputs with FP32 accumulation** (the MFMA `V_MFMA_F32_16x16x16_F16` pattern), or BF16/FP8 on newer CDNA:

```c
rocblas_gemm_ex(
    handle,
    rocblas_operation_none, rocblas_operation_none,
    m, n, k, &alpha,
    d_A, rocblas_datatype_f16_r, lda,
    d_B, rocblas_datatype_f16_r, ldb,
    &beta,
    d_C, rocblas_datatype_f16_r, ldc,
    d_D, rocblas_datatype_f16_r, ldd,
    rocblas_datatype_f32_r,          // compute_type: FP32 accumulation
    rocblas_gemm_algo_standard,
    0, 0);
```

> `rocblas_gemm_algo_standard` uses the library's default heuristics; `solution_index` / `algo` can force a specific kernel (see the "why it's fast" note: tile sizes are selected per CDNA generation).

---

## 7. hipBLASLt — GEMM with a fused epilogue

hipBLASLt is the GEMM-focused layer: programmable layouts/types/heuristics, fused bias + activation, and FP8 on CDNA 3+.

```c
#include <hipblaslt/hipblaslt.h>

hipblasLtHandle_t lt;
hipblasLtCreate(&lt);

// D = Activation( alpha * A * B + beta * C + bias )
hipblasLtMatmulDesc_t op;
hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIPBLAS_R_32F);
hipblasLtEpilogue_t epi = HIPBLASLT_EPILOGUE_BIAS;   // e.g. BIAS, RELU_BIAS, GELU_BIAS
hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &d_bias, sizeof(d_bias));

// Describe A, B, C, D layouts (row-major-friendly), then query a heuristic:
hipblasLtMatmulPreference_t pref;
hipblasLtMatmulPreferenceCreate(&pref);
hipblasLtMatmulHeuristicResult_t heur;
int returned = 0;
hipblasLtMatmulAlgoGetHeuristic(lt, op, Adesc, Bdesc, Cdesc, Ddesc,
                                pref, 1, &heur, &returned);

// Execute the fused GEMM
hipblasLtMatmul(lt, op, &alpha, d_A, Adesc, d_B, Bdesc,
                &beta, d_C, Cdesc, d_D, Ddesc, &heur.algo, NULL, 0, 0);
```

The fused epilogue is what lets a single kernel compute `Activation(A·B + bias)` instead of three separate memory-bound kernels.

---

## 8. Performance notes

**Arithmetic intensity decides everything** (Module 5 roofline):

| Operation | FLOPs / bytes (rough) | Bound |
|-----------|----------------------|-------|
| Level 1 (`AXPY`, `DOT`) | ≈ 0.17–0.5 | **memory-bound** |
| `GEMV` | ≈ 1–2 (reads the whole matrix once) | **memory-bound** |
| `GEMM` (large `m,n,k`) | grows with `k` (reuse of A and B) | **compute-bound** at large sizes |
| Conv via implicit GEMM | high (weight reuse) | compute-bound at large sizes |

Why libraries win on GEMM:

- **MFMA** computes a full tile `D = A×B + C` per instruction (one `V_MFMA_F32_16x16x16_F16` ≈ 4,000 scalar FMAs).
- **Tiling** stages A/B tiles in **LDS** so each value is reused many times (`VGPRs > LDS > L1 > L2 > Infinity Cache > HBM`).
- **Software pipelining** hides HBM latency behind MFMA work.
- Tile sizes and pipeline depth are **tuned per CDNA generation**.

**Rule:** use `rocBLAS`/`hipBLASLt` for standard GEMM shapes; use `Triton` for custom fusion the library doesn't cover; use raw HIP only for maximum control. Do **not** hand-write a naive triple loop — it will be memory-bound and far from the MFMA peak.

---

## 9. Worked numeric example

Compute `C = A·B` with `m = 2`, `k = 3`, `n = 2`, `α = 1`, `β = 0`:

$$
A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix},\quad
B = \begin{bmatrix} 7 & 8 \\ 9 & 10 \\ 11 & 12 \end{bmatrix}
$$

$$
C = \begin{bmatrix}
1\cdot7 + 2\cdot9 + 3\cdot11 & 1\cdot8 + 2\cdot10 + 3\cdot12 \\
4\cdot7 + 5\cdot9 + 6\cdot11 & 4\cdot8 + 5\cdot10 + 6\cdot12
\end{bmatrix}
= \begin{bmatrix} 58 & 64 \\ 139 & 154 \end{bmatrix}
$$

As a GEMM call: `m=2, n=2, k=3`, `op(A)=A` (2×3, `lda=2`), `op(B)=B` (3×2, `ldb=3`), `C` (2×2, `ldc=2`), `α=1, β=0`.

---

## 10. PyTorch mapping (PyTorch on ROCm)

PyTorch dispatches these to `rocBLAS`/`hipBLASLt` automatically — you never call the C API directly:

| PyTorch | BLAS operation |
|---------|----------------|
| `torch.mm(A, B)` | GEMM (NN) |
| `torch.matmul`, `nn.Linear` | GEMM (NT with `Wᵀ`) |
| `torch.mv(A, x)` | GEMV |
| `torch.addmm(C, A, B)` | GEMM with `β = 1` |
| `torch.bmm(A, B)` | batched GEMM |
| `F.conv2d(x, w)` | implicit GEMM via `MIOpen` |
| `torch.linalg.solve(A, B)` | `TRSM` / `rocSOLVER` |

```python
import torch
device = torch.device('cuda')          # ROCm uses the torch.cuda API
A = torch.randn(2, 3, device=device)
B = torch.randn(3, 2, device=device)
C = torch.mm(A, B)                      # -> rocBLAS/hipBLASLt GEMM
```

---

## 11. Quick reference

| Operation | Formula | Reduction |
|-----------|---------|-----------|
| `GEMM` | `C = α·op(A)·op(B) + β·C` | base |
| `GEMV` | `y = α·op(A)·x + β·y` | GEMM with `n = 1` |
| `GER` | `A = α·x·yᵀ + A` | GEMM with `k = 1` |
| `SYRK` | `C = α·A·Aᵀ + β·C` | GEMM, one triangle |
| `SYR2K` | `C = α·A·Bᵀ + α·B·Aᵀ + β·C` | two GEMMs |
| `SYMM` | `C = α·A·B + β·C` (`A` sym.) | GEMM, half FLOPs |
| `TRMM` | `B = α·op(A)·B` | GEMM masked to triangle |
| `TRSM` | `X = α·op(A)⁻¹·B` | triangular solve (not GEMM) |
| Batched | `C_i = α·A_i·B_i + β·C_i` | array of GEMMs |
| Strided-batched | same, fixed strides | one GEMM call |
| Linear layer | `Y = X·Wᵀ + b` | GEMM (NT) + fused bias |
| Conv | `im2col` + GEMM | implicit GEMM (`MIOpen`) |
| Attention | `S = QKᵀ`, `O = softmax(S)·V` | two GEMMs + softmax |

---

## 12. Cheat-sheet: rocBLAS function names

```text
Level 1 : rocblas_saxpy  rocblas_sdot  rocblas_sscal  rocblas_snrm2
Level 2 : rocblas_sgemv  rocblas_sger  rocblas_strsv
Level 3 : rocblas_sgemm  rocblas_ssyrk  rocblas_ssyr2k
          rocblas_ssymm  rocblas_strmm  rocblas_strsm
Batched : rocblas_sgemm_batched
Strided : rocblas_sgemm_strided_batched
Grouped : rocblas_sgemm_grouped
Mixed   : rocblas_gemm_ex        (input/compute/output types)
Fused   : hipblasLtMatmul        (bias + activation epilogue)
```

*(Replace the `s` precision prefix with `d` = FP64, `c` = complex FP32, `z` = complex FP64; half/BF16/FP8 go through the `*_ex` / typed APIs.)*

---

*See also: [`cheatsheet-libraries.md`](cheatsheet-libraries.md) for the wider ROCm library map, and [`env/`](env/) for a reproducible rocBLAS/MIOpen lab container (with the runnable [`env/src/gemm_operations.cpp`](env/src/gemm_operations.cpp) example).*
