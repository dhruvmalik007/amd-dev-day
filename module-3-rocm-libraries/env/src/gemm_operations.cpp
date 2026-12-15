// gemm_operations.cpp — Module 3 lab: linear algebra operations via GEMM on ROCm.
//
// Shows how the BLAS operations reduce to GEMM using rocBLAS.
// NOTE: rocBLAS is COLUMN-MAJOR (like cuBLAS). All arrays below are stored
// column-major.
//
//   1. GEMM              C = alpha * A * B + beta * C
//   2. GEMV              y = alpha * A * x + beta * y        (GEMM with n = 1)
//   3. GER               A = alpha * x * y^T + A             (GEMM with k = 1)
//   4. strided-batched   C_i = alpha * A_i * B_i + beta * C_i
//
// Build:  make
// Run:    ./gemm_operations
//
// See ../../gemm-linear-algebra.md for the theory.

#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(call)                                                       \
  do {                                                                        \
    hipError_t _e = (call);                                                   \
    if (_e != hipSuccess) {                                                   \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(_e),       \
              __FILE__, __LINE__);                                            \
      std::exit(EXIT_FAILURE);                                                \
    }                                                                         \
  } while (0)

#define ROCBLAS_CHECK(call)                                                   \
  do {                                                                        \
    rocblas_status _s = (call);                                               \
    if (_s != rocblas_status_success) {                                       \
      fprintf(stderr, "rocBLAS error %d at %s:%d\n", (int)_s, __FILE__,       \
              __LINE__);                                                      \
      std::exit(EXIT_FAILURE);                                                \
    }                                                                         \
  } while (0)

static bool close_enough(const std::vector<float>& got,
                         const std::vector<float>& want, float tol = 1e-4f) {
  if (got.size() != want.size()) return false;
  for (size_t i = 0; i < got.size(); ++i)
    if (std::fabs(got[i] - want[i]) > tol) return false;
  return true;
}

int main() {
  rocblas_handle handle;
  ROCBLAS_CHECK(rocblas_create_handle(&handle));
  int failures = 0;

  // -------------------------------------------------------------- 1. GEMM ----
  // A (m x k) = [[1,2,3],[4,5,6]]     column-major
  // B (k x n) = [[7,8],[9,10],[11,12]]
  // C (m x n) = A * B = [[58,64],[139,154]]
  {
    const rocblas_int m = 2, k = 3, n = 2;
    const float alpha = 1.0f, beta = 0.0f;
    float hA[6] = {1, 4, 2, 5, 3, 6};     // column-major 2x3
    float hB[6] = {7, 9, 11, 8, 10, 12};  // column-major 3x2
    float hC[4] = {0, 0, 0, 0};
    const std::vector<float> want = {58, 139, 64, 154};  // column-major 2x2

    float *dA, *dB, *dC;
    HIP_CHECK(hipMalloc(&dA, sizeof(hA)));
    HIP_CHECK(hipMalloc(&dB, sizeof(hB)));
    HIP_CHECK(hipMalloc(&dC, sizeof(hC)));
    HIP_CHECK(hipMemcpy(dA, hA, sizeof(hA), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, hB, sizeof(hB), hipMemcpyHostToDevice));

    // C = alpha * op(A) * op(B) + beta * C   (op(A)=m x k, op(B)=k x n)
    ROCBLAS_CHECK(rocblas_sgemm(handle, rocblas_operation_none,
                                rocblas_operation_none, m, n, k, &alpha, dA, m,
                                dB, k, &beta, dC, m));
    HIP_CHECK(hipMemcpy(hC, dC, sizeof(hC), hipMemcpyDeviceToHost));

    const bool ok = close_enough({hC[0], hC[1], hC[2], hC[3]}, want);
    printf("GEMM  C = A*B                   : %s\n", ok ? "PASS" : "FAIL");
    failures += !ok;

    HIP_CHECK(hipFree(dA));
    HIP_CHECK(hipFree(dB));
    HIP_CHECK(hipFree(dC));
  }

  // -------------------------------------------------------------- 2. GEMV ----
  // A (m x n) = [[1,2,3],[4,5,6]], x = [1,1,1]  ->  y = A*x = [6,15]
  {
    const rocblas_int m = 2, n = 3;
    const float alpha = 1.0f, beta = 0.0f;
    float hA[6] = {1, 4, 2, 5, 3, 6};  // column-major 2x3
    float hx[3] = {1, 1, 1};
    float hy[2] = {0, 0};
    const std::vector<float> want = {6, 15};

    float *dA, *dx, *dy;
    HIP_CHECK(hipMalloc(&dA, sizeof(hA)));
    HIP_CHECK(hipMalloc(&dx, sizeof(hx)));
    HIP_CHECK(hipMalloc(&dy, sizeof(hy)));
    HIP_CHECK(hipMemcpy(dA, hA, sizeof(hA), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dx, hx, sizeof(hx), hipMemcpyHostToDevice));

    // y = alpha * op(A) * x + beta * y
    ROCBLAS_CHECK(rocblas_sgemv(handle, rocblas_operation_none, m, n, &alpha,
                                dA, m, dx, 1, &beta, dy, 1));
    HIP_CHECK(hipMemcpy(hy, dy, sizeof(hy), hipMemcpyDeviceToHost));

    const bool ok = close_enough({hy[0], hy[1]}, want);
    printf("GEMV  y = A*x  (GEMM n=1)       : %s\n", ok ? "PASS" : "FAIL");
    failures += !ok;

    HIP_CHECK(hipFree(dA));
    HIP_CHECK(hipFree(dx));
    HIP_CHECK(hipFree(dy));
  }

  // --------------------------------------------------------------- 3. GER ----
  // A (m x n) = [[1,2,3],[4,5,6]], x = [1,2], y = [3,4,5]
  // A = alpha * x * y^T + A = [[4,6,8],[10,13,16]]
  {
    const rocblas_int m = 2, n = 3;
    const float alpha = 1.0f;
    float hA[6] = {1, 4, 2, 5, 3, 6};  // column-major 2x3
    float hx[2] = {1, 2};
    float hy[3] = {3, 4, 5};
    const std::vector<float> want = {4, 10, 6, 13, 8, 16};  // column-major 2x3

    float *dA, *dx, *dy;
    HIP_CHECK(hipMalloc(&dA, sizeof(hA)));
    HIP_CHECK(hipMalloc(&dx, sizeof(hx)));
    HIP_CHECK(hipMalloc(&dy, sizeof(hy)));
    HIP_CHECK(hipMemcpy(dA, hA, sizeof(hA), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dx, hx, sizeof(hx), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dy, hy, sizeof(hy), hipMemcpyHostToDevice));

    // A = alpha * x * y^T + A
    ROCBLAS_CHECK(rocblas_sger(handle, m, n, &alpha, dx, 1, dy, 1, dA, m));
    HIP_CHECK(hipMemcpy(hA, dA, sizeof(hA), hipMemcpyDeviceToHost));

    const bool ok =
        close_enough({hA[0], hA[1], hA[2], hA[3], hA[4], hA[5]}, want);
    printf("GER   A = a*x*y^T + A (GEMM k=1): %s\n", ok ? "PASS" : "FAIL");
    failures += !ok;

    HIP_CHECK(hipFree(dA));
    HIP_CHECK(hipFree(dx));
    HIP_CHECK(hipFree(dy));
  }

  // ---------------------------------------------------- 4. strided-batched ---
  // batch 0: A0=[[1,2],[3,4]] B0=[[5,6],[7,8]]  -> C0=[[19,22],[43,50]]
  // batch 1: A1=[[1,0],[0,1]] B1=[[9,10],[11,12]] -> C1=[[9,10],[11,12]]
  {
    const rocblas_int m = 2, n = 2, k = 2, batch = 2;
    const rocblas_int stride = 4;  // 2*2 elements between matrices
    const float alpha = 1.0f, beta = 0.0f;
    // column-major, two matrices back to back
    float hA[8] = {1, 3, 2, 4, /**/ 1, 0, 0, 1};
    float hB[8] = {5, 7, 6, 8, /**/ 9, 11, 10, 12};
    float hC[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const std::vector<float> want = {19, 43, 22, 50, /**/ 9, 11, 10, 12};

    float *dA, *dB, *dC;
    HIP_CHECK(hipMalloc(&dA, sizeof(hA)));
    HIP_CHECK(hipMalloc(&dB, sizeof(hB)));
    HIP_CHECK(hipMalloc(&dC, sizeof(hC)));
    HIP_CHECK(hipMemcpy(dA, hA, sizeof(hA), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, hB, sizeof(hB), hipMemcpyHostToDevice));

    ROCBLAS_CHECK(rocblas_sgemm_strided_batched(
        handle, rocblas_operation_none, rocblas_operation_none, m, n, k, &alpha,
        dA, m, stride, dB, k, stride, &beta, dC, m, stride, batch));
    HIP_CHECK(hipMemcpy(hC, dC, sizeof(hC), hipMemcpyDeviceToHost));

    const bool ok = close_enough(
        {hC[0], hC[1], hC[2], hC[3], hC[4], hC[5], hC[6], hC[7]}, want);
    printf("SBGEMM C_i = A_i*B_i (batch 2)  : %s\n", ok ? "PASS" : "FAIL");
    failures += !ok;

    HIP_CHECK(hipFree(dA));
    HIP_CHECK(hipFree(dB));
    HIP_CHECK(hipFree(dC));
  }

  ROCBLAS_CHECK(rocblas_destroy_handle(handle));

  printf("---\n%s\n", failures ? "RESULT: FAIL" : "RESULT: PASS");
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
