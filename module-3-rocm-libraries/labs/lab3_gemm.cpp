// lab3_gemm.cpp — Module 3, Lab 3: GEMM with rocBLAS
//
// Compute:
//
//     C = alpha * A * B + beta * C
//
// with A = M x K, B = K x N, C = M x N. This operation is GEMM
// (General Matrix Multiply). rocBLAS is COLUMN-MAJOR (like cuBLAS).
//
// The program:
//   1. fills A, B, C with reproducible random data (srand(42)),
//   2. runs one warm-up GEMM (excluded from timing),
//   3. benchmarks 20 GEMMs with HIP events and reports average ms and GFLOPS,
//   4. (extra) spot-checks a few output elements against a CPU reference.
//
// Build:  make            (hipcc, links -lrocblas)
// Run:    ./lab3_gemm
//
// See README.md for the assignment notes and the fixes applied to the original.

#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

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

int main() {
  // Matrix dimensions:
  // A = M x K
  // B = K x N
  // C = M x N
  const int M = 1024, N = 1024, K = 1024;
  const float alpha = 1.0f, beta = 0.1f;
  const int iters = 20;

  // Calculate buffer sizes in bytes
  size_t sA = (size_t)M * K * sizeof(float);
  size_t sB = (size_t)K * N * sizeof(float);
  size_t sC = (size_t)M * N * sizeof(float);

  // Allocate host (CPU) memory
  float *h_A = (float *)malloc(sA);
  float *h_B = (float *)malloc(sB);
  float *h_C = (float *)malloc(sC);
  if (!h_A || !h_B || !h_C) {
    fprintf(stderr, "host allocation failed\n");
    return EXIT_FAILURE;
  }

  // Generate reproducible random input data
  srand(42);
  for (int i = 0; i < M * K; i++) h_A[i] = (float)rand() / RAND_MAX;
  for (int i = 0; i < K * N; i++) h_B[i] = (float)rand() / RAND_MAX;
  // FIX: C is M x N (the original used K*N here — harmless only when M == K).
  for (int i = 0; i < M * N; i++) h_C[i] = (float)rand() / RAND_MAX;

  // Allocate device (GPU) memory
  float *d_A, *d_B, *d_C;
  HIP_CHECK(hipMalloc(&d_A, sA));
  HIP_CHECK(hipMalloc(&d_B, sB));
  HIP_CHECK(hipMalloc(&d_C, sC));

  // Copy matrices from CPU memory to GPU memory
  HIP_CHECK(hipMemcpy(d_A, h_A, sA, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_B, h_B, sB, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_C, h_C, sC, hipMemcpyHostToDevice));

  // Create a rocBLAS context (the cuBLAS-handle equivalent). The handle stores
  // library state and execution context.
  rocblas_handle handle;
  ROCBLAS_CHECK(rocblas_create_handle(&handle));

  // HIP events give accurate GPU timing: CPU timers are misleading because GPU
  // work is asynchronous.
  hipEvent_t t0, t1;
  HIP_CHECK(hipEventCreate(&t0));
  HIP_CHECK(hipEventCreate(&t1));

  // Warm-up run. The first call may include runtime init, kernel load/JIT,
  // cache population and library autotuning — excluded from the measurement.
  ROCBLAS_CHECK(rocblas_sgemm(handle, rocblas_operation_none,
                              rocblas_operation_none, M, N, K, &alpha, d_A, M,
                              d_B, K, &beta, d_C, M));
  HIP_CHECK(hipDeviceSynchronize());

  // Benchmark phase: 20 GEMMs, average time per call.
  HIP_CHECK(hipEventRecord(t0));
  for (int i = 0; i < iters; i++) {
    ROCBLAS_CHECK(rocblas_sgemm(handle, rocblas_operation_none,
                                rocblas_operation_none, M, N, K, &alpha, d_A, M,
                                d_B, K, &beta, d_C, M));
  }
  HIP_CHECK(hipEventRecord(t1));
  HIP_CHECK(hipEventSynchronize(t1));

  float ms;
  HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
  ms /= iters;  // average execution time per GEMM call

  // GEMM performs ~2*M*N*K floating-point operations -> GFLOPS
  double gflops = 2.0 * M * N * K / (ms * 1e-3) / 1e9;

  printf("=== rocBLAS SGEMM ===\n");
  printf("Size:    %dx%dx%d\n", M, N, K);
  printf("Time:    %.3f ms\n", ms);
  printf("GFLOPS:  %.1f\n", gflops);

  // --- Extra: correctness spot-check -------------------------------------
  // Run one clean GEMM (alpha=1, beta=0) into a fresh buffer and compare a few
  // elements with a CPU reference. (The benchmark above accumulates into C.)
  {
    const float one = 1.0f, zero = 0.0f;
    float *d_Cv;
    HIP_CHECK(hipMalloc(&d_Cv, sC));
    ROCBLAS_CHECK(rocblas_sgemm(handle, rocblas_operation_none,
                                rocblas_operation_none, M, N, K, &one, d_A, M,
                                d_B, K, &zero, d_Cv, M));
    HIP_CHECK(hipMemcpy(h_C, d_Cv, sC, hipMemcpyDeviceToHost));

    const int checks[][2] = {{0, 0}, {1, 2}, {511, 511}, {M - 1, N - 1}};
    int bad = 0;
    for (int c = 0; c < 4; c++) {
      int i = checks[c][0], j = checks[c][1];
      double ref = 0.0;
      for (int k = 0; k < K; k++)
        ref += (double)h_A[i + (size_t)k * M] * (double)h_B[k + (size_t)j * K];
      double got = h_C[i + (size_t)j * M];
      if (std::fabs(got - ref) > 1e-2 * (std::fabs(ref) + 1.0)) bad++;
    }
    printf("Verify:  %s\n", bad ? "FAIL" : "PASS");
    HIP_CHECK(hipFree(d_Cv));
  }

  // Cleanup
  ROCBLAS_CHECK(rocblas_destroy_handle(handle));
  HIP_CHECK(hipEventDestroy(t0));
  HIP_CHECK(hipEventDestroy(t1));
  HIP_CHECK(hipFree(d_A));
  HIP_CHECK(hipFree(d_B));
  HIP_CHECK(hipFree(d_C));
  free(h_A);
  free(h_B);
  free(h_C);

  return 0;
}
