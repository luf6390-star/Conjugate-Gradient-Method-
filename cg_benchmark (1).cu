#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Vec = std::vector<double>;
using Clock = std::chrono::steady_clock;
constexpr double tolerance = 1e-6;
constexpr int maxIterations = 500;
constexpr int threadsPerBlock = 128;

// Same random draw order and SPD matrix as the group's sequential code.
void generateSPDData(Vec& A, Vec& b, int n) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.1, 1.0);
    Vec M(A.size());
    for (double& value : M) value = dist(rng);
    for (double& value : b) value = dist(rng);
    for (int i = 0; i < n; ++i) {
        const size_t rowI = static_cast<size_t>(i) * n;
        for (int j = i; j < n; ++j) {
            const size_t rowJ = static_cast<size_t>(j) * n;
            double sum = 0.0;
            for (int k = 0; k < n; ++k) sum += M[rowI+k] * M[rowJ+k];
            A[rowI+j] = A[rowJ+i] = sum;
        }
        A[rowI+i] += n;
    }
}

double dotProduct(const Vec& a, const Vec& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}

void cpuMatvec(const Vec& A, const Vec& x, Vec& y) {
    const size_t n = x.size();
    for (size_t row = 0; row < n; ++row) {
        double sum = 0.0;
        for (size_t col = 0; col < n; ++col) sum += A[row*n+col] * x[col];
        y[row] = sum;
    }
}

// From the starter notebook: one CUDA thread computes one output row.
__global__ void matrixVectorProduct(const double* A, const double* x,
                                    double* y, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    double sum = 0.0;
    for (int col = 0; col < n; ++col)
        sum += A[static_cast<size_t>(row)*n+col] * x[col];
    y[row] = sum;
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

struct DeviceBuffer {
    double* data = nullptr;
    explicit DeviceBuffer(size_t count) {
        check(cudaMalloc(&data, count * sizeof(double)), "cudaMalloc");
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// Both timings use this same CG recurrence. The caller selects the matvec.
template<class Matvec>
int conjugateGradient(const Vec& b, Vec& x, Matvec multiply) {
    const int n = static_cast<int>(b.size());
    Vec r(n), p(n), Ap(n);
    multiply(x, r);
    for (int i = 0; i < n; ++i) p[i] = r[i] = b[i] - r[i];
    double rsOld = dotProduct(r, r);
    int completed = 0;
    while (completed < maxIterations && std::sqrt(rsOld) >= tolerance) {
        multiply(p, Ap);
        const double pAp = dotProduct(p, Ap);
        if (!std::isfinite(pAp) || std::abs(pAp) < 1e-15) break;
        const double alpha = rsOld / pAp;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        ++completed;
        const double rsNew = dotProduct(r, r);
        if (!std::isfinite(rsNew) || std::abs(rsOld) < 1e-15) break;
        const double beta = rsNew / rsOld;
        for (int i = 0; i < n; ++i) p[i] = r[i] + beta * p[i];
        rsOld = rsNew;
    }
    return completed;
}

int cudaCG(const Vec& A, const Vec& b, Vec& x) {
    const int n = static_cast<int>(b.size());
    const size_t bytes = b.size() * sizeof(double);
    const int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;
    DeviceBuffer matrix(A.size()), input(n), output(n);
    check(cudaMemcpy(matrix.data, A.data(), A.size()*sizeof(double),
                     cudaMemcpyHostToDevice), "copy matrix to GPU");
    auto multiply = [&](const Vec& v, Vec& y) {
        check(cudaMemcpy(input.data, v.data(), bytes, cudaMemcpyHostToDevice), "copy vector to GPU");
        matrixVectorProduct<<<blocks, threadsPerBlock>>>(matrix.data, input.data, output.data, n);
        check(cudaGetLastError(), "launch matvec");
        // Blocking copy waits for the kernel before the CPU uses y.
        check(cudaMemcpy(y.data(), output.data, bytes, cudaMemcpyDeviceToHost), "read matvec");
    };
    return conjugateGradient(b, x, multiply);
}

double trueResidual(const Vec& A, const Vec& b, const Vec& x) {
    Vec r(x.size());
    cpuMatvec(A, x, r);
    for (size_t i = 0; i < r.size(); ++i) r[i] = b[i] - r[i];
    return std::sqrt(dotProduct(r, r));
}

struct Result { double ms; int iterations; double residual; };

template<class Solver>
Result measure(Solver solve, const Vec& A, const Vec& b, Vec& x) {
    const auto start = Clock::now();
    const int iterations = solve();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
    return {ms, iterations, trueResidual(A, b, x)};
}

void label(const char* name) {
    std::cout << std::left << std::setw(18) << name << ": ";
}

void printResult(const char* title, const Result& result) {
    std::cout << "\n" << title << ":\n";
    label("Execution Time"); std::cout << result.ms << " ms\n";
    label("Iterations");     std::cout << result.iterations << '\n';
    label("Final Residual"); std::cout << result.residual << '\n';
    label("Converged");      std::cout << (result.residual < tolerance ? "Yes" : "No") << '\n';
}

bool run(int n) {
    Vec A(static_cast<size_t>(n)*n), b(n), xCPU(n, 0.0), xGPU(n, 0.0);
    generateSPDData(A, b, n);  // Shared setup is outside both timers.
    auto hostMultiply = [&](const Vec& v, Vec& y) { cpuMatvec(A, v, y); };
    const Result cpu = measure([&] { return conjugateGradient(b, xCPU, hostMultiply); }, A, b, xCPU);
    const Result gpu = measure([&] { return cudaCG(A, b, xGPU); }, A, b, xGPU);

    Vec diff(n);
    for (int i = 0; i < n; ++i) diff[i] = xCPU[i] - xGPU[i];
    const double difference = std::sqrt(dotProduct(diff, diff));
    // Since A = M*M^T + n*I, its smallest eigenvalue is at least n.
    const bool verified = cpu.residual < tolerance && gpu.residual < tolerance
                       && difference <= 2.0 * tolerance / n;
    const std::string line(40, '=');
    std::cout << std::fixed << std::setprecision(6)
              << line << "\n             RESULTS\n" << line << '\n';
    label("Matrix Dimension"); std::cout << n << " x " << n << '\n';
    label("CUDA Threads/Block"); std::cout << threadsPerBlock << '\n';
    printResult("Sequential CG", cpu);
    printResult("CUDA CG", gpu);
    std::cout << '\n' << line << '\n';
    label("Speedup (Ts/Tp)"); std::cout << cpu.ms / gpu.ms << "x\n";
    label("Solution Check"); std::cout << (verified ? "PASS" : "FAIL") << '\n';
    return verified;
}

int main(int argc, char** argv) {
    try {
        check(cudaSetDevice(0), "select GPU");
        // Exclude one-time CUDA context setup, include per-solve allocations and copies.
        check(cudaFree(nullptr), "initialize CUDA");
        if (argc == 1) return run(500) ? EXIT_SUCCESS : EXIT_FAILURE;
        bool allPassed = true;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            size_t end = 0;
            int n = std::stoi(arg, &end);
            if (end != arg.size() || n < 1 || n > 20000)
                throw std::invalid_argument("Matrix dimension must be an integer from 1 to 20000.");
            if (!run(n)) allPassed = false;
        }
        return allPassed ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
