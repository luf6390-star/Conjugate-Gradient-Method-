#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

// A is stored row by row, just like the team's vector<double> A.
__global__ void matrixVectorProduct(const double* A, const double* x,
                                    double* y, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    double sum = 0.0;
    for (int col = 0; col < n; ++col) {
        sum += A[static_cast<size_t>(row) * n + col] * x[col];
    }
    y[row] = sum;
}

int main() {
    constexpr int n = 2;
    const double A[n * n] = {4, 1, 1, 3};
    const double x[n] = {1, 2};
    const double expected[n] = {6, 7};
    double y[n] = {};

    double *d_A, *d_x, *d_y;
    check(cudaMalloc(&d_A, sizeof(A)), "allocate A");
    check(cudaMalloc(&d_x, sizeof(x)), "allocate x");
    check(cudaMalloc(&d_y, sizeof(y)), "allocate y");
    check(cudaMemcpy(d_A, A, sizeof(A), cudaMemcpyHostToDevice), "copy A");
    check(cudaMemcpy(d_x, x, sizeof(x), cudaMemcpyHostToDevice), "copy x");

    constexpr int threads = 128;
    const int blocks = (n + threads - 1) / threads;
    matrixVectorProduct<<<blocks, threads>>>(d_A, d_x, d_y, n);
    check(cudaGetLastError(), "launch matvec");
    check(cudaDeviceSynchronize(), "execute matvec");
    check(cudaMemcpy(y, d_y, sizeof(y), cudaMemcpyDeviceToHost), "read y");

    check(cudaFree(d_y), "free y");
    check(cudaFree(d_x), "free x");
    check(cudaFree(d_A), "free A");
    bool passed = true;
    for (int row = 0; row < n; ++row) {
        std::printf("y[%d] = %.12g  (expected %.12g)\n", row, y[row], expected[row]);
        if (!(std::abs(y[row] - expected[row]) <= 1e-12)) passed = false;
    }
    std::puts(passed ? "PASS" : "FAIL");
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
