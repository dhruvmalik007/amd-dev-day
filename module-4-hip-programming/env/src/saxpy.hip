#include <hip/hip_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define HIP_CHECK(cmd) do {                                 \
    hipError_t e = (cmd);                                   \
    if (e != hipSuccess) {                                  \
        fprintf(stderr, "[HIP_CHECK] %s:%d  %s\n",          \
               __FILE__, __LINE__, hipGetErrorString(e));  \
        exit(EXIT_FAILURE); } } while (0)

__global__ void saxpy(int n, float a, const float* x, float* y) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

int main() {
    const int N = 1 << 22; // 4,194,304 elements
    const size_t bytes = N * sizeof(float);
    const float a = 2.0f;
    const int iters = 10;
    const int block_sizes[] = {64, 128, 256, 512};
    const int num_configs = sizeof(block_sizes) / sizeof(block_sizes[0]);

    float *h_x = new float[N];
    float *h_y = new float[N];
    float *h_y_out = new float[N];
    for (int i = 0; i < N; i++) {
        h_x[i] = 1.0f;
        h_y[i] = 2.0f;
    }

    float *d_x, *d_y;
    HIP_CHECK( hipMalloc(&d_x, bytes) );
    HIP_CHECK( hipMalloc(&d_y, bytes) );
    HIP_CHECK( hipMemcpy(d_x, h_x, bytes, hipMemcpyHostToDevice) );

    hipEvent_t start, stop;
    HIP_CHECK( hipEventCreate(&start) );
    HIP_CHECK( hipEventCreate(&stop) );

    int total_errs = 0;
    printf("SAXPY Sweep (N=%d, iters=%d):\n", N, iters);

    for (int c = 0; c < num_configs; c++) {
        int tpb = block_sizes[c];
        int grid = (N + tpb - 1) / tpb;

        // Warmup
        HIP_CHECK( hipMemcpy(d_y, h_y, bytes, hipMemcpyHostToDevice) );
        saxpy<<<grid, tpb>>>(N, a, d_x, d_y);
        HIP_CHECK( hipGetLastError() );
        HIP_CHECK( hipDeviceSynchronize() );

        // Reset y for timed iterations
        HIP_CHECK( hipMemcpy(d_y, h_y, bytes, hipMemcpyHostToDevice) );

        HIP_CHECK( hipEventRecord(start, 0) );
        for (int it = 0; it < iters; it++) {
            saxpy<<<grid, tpb>>>(N, a, d_x, d_y);
        }
        HIP_CHECK( hipGetLastError() );
        HIP_CHECK( hipEventRecord(stop, 0) );
        HIP_CHECK( hipEventSynchronize(stop) );

        float total_ms = 0.0f;
        HIP_CHECK( hipEventElapsedTime(&total_ms, start, stop) );
        float t_avg_ms = total_ms / iters;
        double t_avg_s = t_avg_ms * 1e-3;
        // 12 * N bytes moved per SAXPY (read x, read y, write y)
        double bw_gbs = (12.0 * N / t_avg_s) / 1e9;

        HIP_CHECK( hipMemcpy(h_y_out, d_y, bytes, hipMemcpyDeviceToHost) );
        float expected = h_y[0] + iters * a * h_x[0];
        int errs = 0;
        for (int i = 0; i < N; i++) {
            if (fabsf(h_y_out[i] - expected) > 1e-5f) {
                errs++;
            }
        }
        total_errs += errs;

        printf("  tpb=%3d | avg=%.4f ms | eff_bw=%.2f GB/s | %s\n",
               tpb, t_avg_ms, bw_gbs, errs ? "FAIL" : "PASS");
    }

    HIP_CHECK( hipEventDestroy(start) );
    HIP_CHECK( hipEventDestroy(stop) );
    HIP_CHECK( hipFree(d_x) );
    HIP_CHECK( hipFree(d_y) );
    delete[] h_x;
    delete[] h_y;
    delete[] h_y_out;

    return total_errs ? 1 : 0;
}
