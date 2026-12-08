// ==================================================
// AMCS2103 Parallel and Distributed Computing
// Conjugate Gradient (CG) Method: Sequential vs OpenMP
//
// The program solves Ax = b, where A is a dense
// symmetric positive definite (SPD) matrix, with the
// CG method. It runs a sequential version and an
// OpenMP version on the same data, then compares
// their execution time, speedup, efficiency and
// solution.
//
// OpenMP strategy (loop parallelism, fork-join model):
//  - Matrix-vector product: 1D row-wise domain
//    decomposition with parallel for schedule(static)
//  - Dot products: parallel for with reduction(+)
//  - Vector updates: element-wise parallel for loops
//  - The CG iterations themselves stay in order,
//    because each one needs the result of the last.
// ==================================================

#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>
#include <iomanip>
#include <limits>
#include <omp.h>

using namespace std;
using namespace chrono;

const int MAX_ITERATIONS = 500;   // stop if CG has not converged by then
const double TOLERANCE = 1e-6;    // converged when ||r|| < TOLERANCE

// Each execution time is the average of RUNS runs
// (after 1 warm-up run), so the timing is more stable.
const int RUNS = 3;

// Result returned by both CG solvers
struct CGResult {
    int iterations;     // number of CG iterations done
    double residual;    // final residual norm ||r||
    bool converged;     // true if the residual reached TOLERANCE
};

// --------------------------------------------------
// Sequential Dot Product
// Returns a . b = sum of a[i] * b[i]
// --------------------------------------------------
double dotProductSequential(
    const vector<double>& a,
    const vector<double>& b,
    int n
) {
    double result = 0.0;

    for (int i = 0; i < n; i++) {
        result += a[i] * b[i];
    }

    return result;
}

// --------------------------------------------------
// OpenMP Dot Product
// reduction(+:result) gives every thread its own
// private copy of result. Each thread adds its share
// of the elements, and OpenMP adds the private copies
// together at the end. This avoids a race condition
// on result without using critical or atomic.
// --------------------------------------------------
double dotProductOpenMP(
    const vector<double>& a,
    const vector<double>& b,
    int n,
    int threads
) {
    double result = 0.0;

#pragma omp parallel for num_threads(threads) reduction(+:result)
    for (int i = 0; i < n; i++) {
        result += a[i] * b[i];
    }

    return result;
}

// --------------------------------------------------
// Sequential Matrix-Vector Multiplication
// y = A * x, where A is stored row by row
// (element A[i][j] is at A[i * n + j])
// --------------------------------------------------
void matrixVectorSequential(
    const vector<double>& A,
    const vector<double>& x,
    vector<double>& y,
    int n
) {
    for (int i = 0; i < n; i++) {
        double sum = 0.0;

        for (int j = 0; j < n; j++) {
            sum += A[i * n + j] * x[j];
        }

        y[i] = sum;
    }
}

// --------------------------------------------------
// OpenMP Matrix-Vector Multiplication
// Uses 1D Row-wise Domain Decomposition
// The rows are divided into equal contiguous blocks,
// one block per thread (schedule(static)). Every row
// has n elements, so every block has the same amount
// of work. Each thread writes only to its own y[i],
// so no locking is needed. sum is declared inside the
// loop, so it is private to each thread.
// --------------------------------------------------
void matrixVectorOpenMP(
    const vector<double>& A,
    const vector<double>& x,
    vector<double>& y,
    int n,
    int threads
) {
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < n; i++) {
        double sum = 0.0;

        for (int j = 0; j < n; j++) {
            sum += A[i * n + j] * x[j];
        }

        y[i] = sum;
    }
}

// --------------------------------------------------
// Sequential Conjugate Gradient Method
// Solves A x = b. x holds the starting guess (zeros)
// and is overwritten with the solution.
// --------------------------------------------------
CGResult conjugateGradientSequential(
    const vector<double>& A,
    const vector<double>& b,
    vector<double>& x,
    int n
) {
    // r = residual, p = search direction, Ap = A * p
    vector<double> r(n), p(n), Ap(n);

    // Initial residual: r = b - A*x, first direction p = r
    matrixVectorSequential(A, x, Ap, n);

    for (int i = 0; i < n; i++) {
        r[i] = b[i] - Ap[i];
        p[i] = r[i];
    }

    double rsOld = dotProductSequential(r, r, n);   // rsOld = r . r

    for (int iter = 0; iter < MAX_ITERATIONS; iter++) {

        // Stop if the residual is already small enough
        double residual = sqrt(rsOld);

        if (residual < TOLERANCE) {
            return { iter, residual, true };
        }

        // Ap = A*p
        matrixVectorSequential(A, p, Ap, n);

        double pAp = dotProductSequential(p, Ap, n);   // pAp = p . Ap

        // Safeguard: stop if p . Ap is zero or negative,
        // which should not happen for an SPD matrix
        if (pAp <= 1e-15) {
            return { iter, residual, false };
        }

        // Step length along the search direction
        double alpha = rsOld / pAp;

        // Update x and r
        // x = x + alpha * p,  r = r - alpha * Ap
        for (int i = 0; i < n; i++) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }

        double rsNew = dotProductSequential(r, r, n);   // rsNew = r . r
        residual = sqrt(rsNew);

        if (residual < TOLERANCE) {
            return { iter + 1, residual, true };
        }

        // beta makes the new direction A-conjugate to the old ones
        double beta = rsNew / rsOld;

        // Update p
        // p = r + beta * p
        for (int i = 0; i < n; i++) {
            p[i] = r[i] + beta * p[i];
        }

        rsOld = rsNew;
    }

    // Did not converge within MAX_ITERATIONS
    return {
        MAX_ITERATIONS,
        sqrt(rsOld),
        false
    };
}

// --------------------------------------------------
// OpenMP Conjugate Gradient Method
// Same steps as the sequential version, but every
// loop over the vector elements runs in parallel.
// The outer iteration loop stays serial, because each
// iteration needs p, r and rsOld from the previous one.
// alpha, beta and the convergence check are only a few
// operations, so they run on the main thread.
// --------------------------------------------------
CGResult conjugateGradientOpenMP(
    const vector<double>& A,
    const vector<double>& b,
    vector<double>& x,
    int n,
    int threads
) {
    // r = residual, p = search direction, Ap = A * p
    vector<double> r(n), p(n), Ap(n);

    // Initial residual: r = b - A*x
    matrixVectorOpenMP(A, x, Ap, n, threads);

    // Each element is independent, so the loop is split
    // between the threads
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < n; i++) {
        r[i] = b[i] - Ap[i];
        p[i] = r[i];
    }

    double rsOld = dotProductOpenMP(r, r, n, threads);   // rsOld = r . r

    for (int iter = 0; iter < MAX_ITERATIONS; iter++) {

        // Convergence check (main thread)
        double residual = sqrt(rsOld);

        if (residual < TOLERANCE) {
            return { iter, residual, true };
        }

        // Ap = A*p (parallel, row-wise decomposition)
        matrixVectorOpenMP(A, p, Ap, n, threads);

        double pAp = dotProductOpenMP(p, Ap, n, threads);   // parallel reduction

        // Safeguard: stop if p . Ap is zero or negative
        if (pAp <= 1e-15) {
            return { iter, residual, false };
        }

        double alpha = rsOld / pAp;   // step length (main thread)

        // Update x and r
        // Element-wise update, each thread updates its own
        // block of elements
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < n; i++) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }

        double rsNew = dotProductOpenMP(r, r, n, threads);   // parallel reduction
        residual = sqrt(rsNew);

        if (residual < TOLERANCE) {
            return { iter + 1, residual, true };
        }

        double beta = rsNew / rsOld;   // main thread

        // Update p
        // p = r + beta * p, no dependency between elements
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < n; i++) {
            p[i] = r[i] + beta * p[i];
        }

        rsOld = rsNew;
    }

    // Did not converge within MAX_ITERATIONS
    return {
        MAX_ITERATIONS,
        sqrt(rsOld),
        false
    };
}

// --------------------------------------------------
// Generate the Same SPD Matrix and Vector b
// A = M * M^T + nI is symmetric positive definite,
// and adding nI makes it well conditioned. The fixed
// seed (42) gives the same data in every run, so the
// sequential and OpenMP versions solve the same system.
// --------------------------------------------------
void generateSPDData(
    vector<double>& A,
    vector<double>& b,
    int n
) {
    mt19937 rng(42);
    uniform_real_distribution<double> dist(0.1, 1.0);

    vector<double> M(static_cast<size_t>(n) * n);

    // Generate random matrix M
    for (int i = 0; i < n * n; i++) {
        M[i] = dist(rng);
    }

    // Generate b
    for (int i = 0; i < n; i++) {
        b[i] = dist(rng);
    }

    // Generate A = M * M^T + nI
    // Only the upper half is calculated (j >= i) and
    // copied to the lower half, because A is symmetric.
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {

            double sum = 0.0;

            for (int k = 0; k < n; k++) {
                sum += M[i * n + k] * M[j * n + k];
            }

            if (i == j) {
                sum += n;   // add n to the diagonal
            }

            A[i * n + j] = sum;
            A[j * n + i] = sum;
        }
    }
}

// --------------------------------------------------
// Compare the Two Solutions
// Returns ||x1 - x2||, the distance between the
// sequential and OpenMP solutions. A value close to 0
// means OpenMP gives the same answer.
// --------------------------------------------------
double compareSolutions(
    const vector<double>& x1,
    const vector<double>& x2,
    int n
) {
    double difference = 0.0;

    for (int i = 0; i < n; i++) {
        double d = x1[i] - x2[i];
        difference += d * d;
    }

    return sqrt(difference);
}

// --------------------------------------------------
// Main Function
// --------------------------------------------------
int main() {
    int n;                                        // matrix dimension
    int numThreads;                               // entered by the user at run time
    int maxThreads = omp_get_num_procs();         // number of logical processors

    cout << "========================================\n";
    cout << "  Sequential vs OpenMP CG Comparison\n";
    cout << "========================================\n";

    // Repeat until the user enters 0
    while (true) {
        cout << "\nEnter matrix dimension (1 - 5000, 0 to exit): ";
        cin >> n;

        if (cin && n == 0) {
            break;                                // exit the program
        }

        // Reject text, negative numbers and sizes above 5000
        if (!cin || n < 0 || n > 5000) {
            cout << "Invalid dimension. Enter a value from 1 to 5000.\n";
            cin.clear();                          // reset the error state
            cin.ignore(numeric_limits<streamsize>::max(), '\n');   // discard the bad input
            continue;                             // ask again
        }

        // Ask for the number of threads, so no need to recompile
        cout << "Enter number of threads (1 - " << maxThreads << "): ";
        cin >> numThreads;

        if (!cin || numThreads <= 0 || numThreads > maxThreads) {
            cout << "Invalid number of threads. Enter a value from 1 to "
                << maxThreads << ".\n";
            cin.clear();
            cin.ignore(numeric_limits<streamsize>::max(), '\n');
            continue;
        }

        // Turn off dynamic adjustment, so OpenMP always uses
        // exactly the number of threads entered
        omp_set_dynamic(0);

        cout << "\nGenerating SPD matrix...\n";

        // size_t avoids integer overflow for large n
        size_t totalElements = static_cast<size_t>(n) * n;

        // Vectors are created inside try, so a failed
        // allocation is caught instead of crashing the program.
        vector<double> A, b;

        try {
            A.resize(totalElements);
            b.resize(n);
            generateSPDData(A, b, n);
        }
        catch (const bad_alloc&) {
            cout << "Memory allocation failed. Try a smaller dimension.\n";
            continue;
        }

        cout << "Matrix generation completed.\n";

        // Both solvers start from x = 0
        vector<double> xSequential(n, 0.0);
        vector<double> xOpenMP(n, 0.0);

        CGResult seqResult;
        CGResult ompResult;

        // ==========================================
        // Run Sequential CG
        // 1 warm-up run (loads the data into the cache)
        // + average of RUNS timed runs.
        // x is reset to 0 before every run.
        // Matrix generation is not included in the time.
        // ==========================================
        cout << "\nRunning Sequential CG...\n";

        seqResult = conjugateGradientSequential(A, b, xSequential, n);   // warm-up

        double sequentialTime = 0.0;

        for (int run = 0; run < RUNS; run++) {
            xSequential.assign(n, 0.0);

            auto seqStart = high_resolution_clock::now();

            seqResult = conjugateGradientSequential(
                A, b, xSequential, n
            );

            auto seqEnd = high_resolution_clock::now();

            sequentialTime += duration<double, milli>(seqEnd - seqStart).count();
        }

        sequentialTime /= RUNS;   // Ts = average sequential time (ms)

        // ==========================================
        // Run OpenMP CG
        // 1 warm-up run (also creates the OpenMP thread
        // pool, so that cost is not timed)
        // + average of RUNS timed runs.
        // ==========================================
        cout << "Running OpenMP CG...\n";

        ompResult = conjugateGradientOpenMP(A, b, xOpenMP, n, numThreads); // warm-up

        double openMPTime = 0.0;

        for (int run = 0; run < RUNS; run++) {
            xOpenMP.assign(n, 0.0);

            auto ompStart = high_resolution_clock::now();

            ompResult = conjugateGradientOpenMP(
                A, b, xOpenMP, n, numThreads
            );

            auto ompEnd = high_resolution_clock::now();

            openMPTime += duration<double, milli>(ompEnd - ompStart).count();
        }

        openMPTime /= RUNS;   // Tp = average OpenMP time (ms)

        // ==========================================
        // Calculate Performance
        // Speedup    S = Ts / Tp
        // Efficiency E = S / P x 100%
        // ==========================================
        double speedup = sequentialTime / openMPTime;

        double efficiency = speedup / numThreads * 100.0;

        double solutionDifference =
            compareSolutions(xSequential, xOpenMP, n);

        // ==========================================
        // Display Results
        // ==========================================
        cout << fixed << setprecision(6);

        cout << "\n========================================\n";
        cout << "             RESULTS\n";
        cout << "========================================\n";

        cout << "Matrix Dimension : " << n << " x " << n << "\n";
        cout << "OpenMP Threads   : " << numThreads << "\n";
        cout << "Timing           : average of " << RUNS << " runs\n";

        cout << "\nSequential CG:\n";
        cout << "Execution Time   : " << sequentialTime << " ms\n";
        cout << "Iterations       : " << seqResult.iterations << "\n";
        cout << "Final Residual   : " << scientific << seqResult.residual << fixed << "\n";
        cout << "Converged        : "
            << (seqResult.converged ? "Yes" : "No") << "\n";

        cout << "\nOpenMP CG:\n";
        cout << "Execution Time   : " << openMPTime << " ms\n";
        cout << "Iterations       : " << ompResult.iterations << "\n";
        cout << "Final Residual   : " << scientific << ompResult.residual << fixed << "\n";
        cout << "Converged        : "
            << (ompResult.converged ? "Yes" : "No") << "\n";

        cout << "\n========================================\n";
        cout << "       PERFORMANCE COMPARISON\n";
        cout << "========================================\n";

        cout << "Speedup          : " << speedup << "x\n";
        cout << "Parallel Efficiency: " << efficiency << "%\n";
        cout << "Solution Difference: " << scientific << solutionDifference << fixed << "\n";

        if (openMPTime < sequentialTime) {
            cout << "\nOpenMP is faster than Sequential.\n";
        }
        else {
            cout << "\nSequential is faster than OpenMP.\n";
        }

        cout << "========================================\n";
    }

    cout << "\nProgram exited. Goodbye!\n";
    return 0;
}
