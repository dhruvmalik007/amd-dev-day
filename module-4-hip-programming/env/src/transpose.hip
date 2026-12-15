#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define HIP_CHECK(cmd) do {                                 \
    hipError_t e = (cmd);                                   \
    if (e != hipSuccess) {                                  \
        fprintf(stderr, "[HIP_CHECK] %s:%d  %s\n",          \
               __FILE__, __LINE__, hipGetErrorString(e));  \
        exit(EXIT_FAILURE); } } while (0)

#define TILE 16

__global__ void transpose_baseline(const float* in, float* out,
                                   int width, int height) {
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;

    if (x < width && y < height) {
        out[x * height + y] = in[y * width + x];
    }
}

__global__ void transpose_lds(const float* in, float* out,
                              int width, int height) {
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    if (x < width && y < height) {
        tile[threadIdx.y][threadIdx.x] = in[y * width + x];
    }

    __syncthreads();

    int tx = blockIdx.y * TILE + threadIdx.x;
    int ty = blockIdx.x * TILE + threadIdx.y;

    if (tx < height && ty < width) {
        out[ty * height + tx] = tile[threadIdx.x][threadIdx.y];
    }
}

static int verify_transpose(const float* in, const float* out,
                            int width, int height) {
    int errs = 0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (out[x * height + y] != in[y * width + x]) {
                errs++;
            }
        }
    }
    return errs;
}

int main() {
    const int width = 1024;
    const int height = 1024;
    const size_t bytes = (size_t)width * height * sizeof(float);

    float *h_in = new float[width * height];
    float *h_out = new float[width * height];
    for (int i = 0; i < width * height; i++) {
        h_in[i] = (float)i;
    }

    float *d_in, *d_out;
    HIP_CHECK( hipMalloc(&d_in, bytes) );
    HIP_CHECK( hipMalloc(&d_out, bytes) );
    HIP_CHECK( hipMemcpy(d_in, h_in, bytes, hipMemcpyHostToDevice) );

    dim3 block(TILE, TILE);
    dim3 grid((width + TILE - 1) / TILE, (height + TILE - 1) / TILE);

    hipEvent_t start, stop;
    HIP_CHECK( hipEventCreate(&start) );
    HIP_CHECK( hipEventCreate(&stop) );
    float ms = 0.0f;

    // 1. Baseline transpose
    HIP_CHECK( hipMemset(d_out, 0, bytes) );
    HIP_CHECK( hipEventRecord(start, 0) );
    transpose_baseline<<<grid, block>>>(d_in, d_out, width, height);
    HIP_CHECK( hipGetLastError() );
    HIP_CHECK( hipEventRecord(stop, 0) );
    HIP_CHECK( hipEventSynchronize(stop) );
    HIP_CHECK( hipEventElapsedTime(&ms, start, stop) );
    HIP_CHECK( hipMemcpy(h_out, d_out, bytes, hipMemcpyDeviceToHost) );
    int errs_base = verify_transpose(h_in, h_out, width, height);
    printf("Transpose Baseline (%dx%d): %.3f ms, Errors=%d - %s\n",
           width, height, ms, errs_base, errs_base ? "FAIL" : "PASS");

    // 2. LDS-tiled transpose
    HIP_CHECK( hipMemset(d_out, 0, bytes) );
    HIP_CHECK( hipEventRecord(start, 0) );
    transpose_lds<<<grid, block>>>(d_in, d_out, width, height);
    HIP_CHECK( hipGetLastError() );
    HIP_CHECK( hipEventRecord(stop, 0) );
    HIP_CHECK( hipEventSynchronize(stop) );
    HIP_CHECK( hipEventElapsedTime(&ms, start, stop) );
    HIP_CHECK( hipMemcpy(h_out, d_out, bytes, hipMemcpyDeviceToHost) );
    int errs_lds = verify_transpose(h_in, h_out, width, height);
    printf("Transpose LDS-Tiled (%dx%d): %.3f ms, Errors=%d - %s\n",
           width, height, ms, errs_lds, errs_lds ? "FAIL" : "PASS");

    HIP_CHECK( hipEventDestroy(start) );
    HIP_CHECK( hipEventDestroy(stop) );
    HIP_CHECK( hipFree(d_in) );
    HIP_CHECK( hipFree(d_out) );
    delete[] h_in;
    delete[] h_out;

    return (errs_base || errs_lds) ? 1 : 0;
}
