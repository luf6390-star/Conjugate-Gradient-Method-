#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <string>
#include <sstream>
#include <cstdlib>
#include <algorithm>
#include <mpi.h>

using namespace std;

void clearScreen() {
#if defined(_WIN32) || defined(_WIN64)
    system("cls");
#else
    system("clear");
#endif
}

void handleInputError(const string& errorMessage) {
    cout << errorMessage << endl;
    cout << "--> Press Enter to clear error screen and try again...";
    string dummy;
    getline(cin, dummy);
    clearScreen();
}

void computePartition(int n, int size, vector<int>& counts, vector<int>& displs) {
    counts.resize(size);
    displs.resize(size);
    int base = n / size;
    int rem = n % size;
    int offset = 0;
    for (int r = 0; r < size; ++r) {
        counts[r] = base + (r < rem ? 1 : 0);
        displs[r] = offset;
        offset += counts[r];
    }
}

double localDot(const double* a, const double* b, int local_n) {
    double sum = 0.0;
    for (int i = 0; i < local_n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void localMatVec(const double* local_A, const double* full_x, double* local_y, int local_n, int n) {
    for (int i = 0; i < local_n; ++i) {
        double sum = 0.0;
        size_t rowOffset = static_cast<size_t>(i) * n;
        for (int j = 0; j < n; ++j) {
            sum += local_A[rowOffset + j] * full_x[j];
        }
        local_y[i] = sum;
    }
}

bool generateSPDDataRoot(vector<double>& A, vector<double>& b, int n) {
    mt19937 rng(42);
    uniform_real_distribution<double> dist(0.1, 1.0);

    try {
        A.assign(static_cast<size_t>(n) * n, 0.0);
        b.resize(n);
        vector<double> M(static_cast<size_t>(n) * n);

        for (size_t i = 0; i < static_cast<size_t>(n) * n; ++i) {
            M[i] = dist(rng);
        }
        for (int i = 0; i < n; ++i) {
            b[i] = dist(rng);
        }

        for (int i = 0; i < n; ++i) {
            size_t rowI = static_cast<size_t>(i) * n;
            for (int j = i; j < n; ++j) {
                double sum = 0.0;
                size_t rowJ = static_cast<size_t>(j) * n;
                for (int k = 0; k < n; ++k) {
                    sum += M[rowI + k] * M[rowJ + k];
                }
                A[rowI + j] = sum;
                A[rowJ + i] = sum;
            }
            A[rowI + i] += n;
        }
    }
    catch (const bad_alloc&) {
        cerr << "\n[Error] Out of memory when generating matrix on rank 0!" << endl;
        return false;
    }
    return true;
}

bool getValidMatrixDimension(int& n) {
    string inputStr;
    while (true) {
        cout << "\nEnter Matrix Dimension N (e.g., 1000, 1500, 2000, 2500, 3000)";
        cout << "\nor type 'q' or 'exit' to quit: ";

        if (!getline(cin, inputStr)) {
            return false;
        }

        size_t start = inputStr.find_first_not_of(" \t\r\n");
        if (start == string::npos) {
            handleInputError("\n[Input Warning] Empty input! Please enter a valid integer or 'q'.");
            cout << "==================================================" << endl;
            cout << "      MPI Conjugate Gradient (CG) Solver          " << endl;
            cout << "==================================================" << endl;
            continue;
        }
        size_t end = inputStr.find_last_not_of(" \t\r\n");
        string trimmed = inputStr.substr(start, end - start + 1);

        if (trimmed == "q" || trimmed == "Q" || trimmed == "exit" || trimmed == "EXIT") {
            return false;
        }

        stringstream ss(trimmed);
        int tempVal;
        char remainingChar;
        if (ss >> tempVal && !(ss >> remainingChar)) {
            if (tempVal <= 0) {
                handleInputError("\n[Input Warning] Matrix dimension must be a POSITIVE integer (> 0).");
                cout << "==================================================" << endl;
                cout << "      MPI Conjugate Gradient (CG) Solver          " << endl;
                cout << "==================================================" << endl;
            }
            else if (tempVal > 20000) {
                handleInputError("\n[Input Warning] Dimension too large (N > 20000). System memory might crash!");
                cout << "==================================================" << endl;
                cout << "      MPI Conjugate Gradient (CG) Solver          " << endl;
                cout << "==================================================" << endl;
            }
            else {
                n = tempVal;
                return true;
            }
        }
        else {
            handleInputError("\n[Input Warning] Invalid input! Non-integer or invalid characters detected.");
            cout << "==================================================" << endl;
            cout << "      MPI Conjugate Gradient (CG) Solver          " << endl;
            cout << "==================================================" << endl;
        }
    }
}

int conjugateGradientMPI(
    const double* local_A,
    const double* local_b,
    vector<double>& local_x,
    int local_n,
    int n,
    const vector<int>& counts,
    const vector<int>& displs,
    int maxIters,
    double tol
) {
    vector<double> local_r(local_n), local_p(local_n), local_Ap(local_n);
    vector<double> full_p(n, 0.0);

    MPI_Allgatherv(local_x.data(), local_n, MPI_DOUBLE,
        full_p.data(), counts.data(), displs.data(), MPI_DOUBLE,
        MPI_COMM_WORLD);

    localMatVec(local_A, full_p.data(), local_Ap.data(), local_n, n);
    for (int i = 0; i < local_n; ++i) {
        local_r[i] = local_b[i] - local_Ap[i];
        local_p[i] = local_r[i];
    }

    double local_rsOld = localDot(local_r.data(), local_r.data(), local_n);
    double rsOld = 0.0;
    MPI_Allreduce(&local_rsOld, &rsOld, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    for (int iter = 0; iter < maxIters; ++iter) {
        if (sqrt(rsOld) < tol) {
            return iter;
        }

        MPI_Allgatherv(local_p.data(), local_n, MPI_DOUBLE,
            full_p.data(), counts.data(), displs.data(), MPI_DOUBLE,
            MPI_COMM_WORLD);

        localMatVec(local_A, full_p.data(), local_Ap.data(), local_n, n);

        double local_pAp = localDot(local_p.data(), local_Ap.data(), local_n);
        double pAp = 0.0;
        MPI_Allreduce(&local_pAp, &pAp, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        if (abs(pAp) < 1e-15) {
            return -1;
        }

        double alpha = rsOld / pAp;

        for (int i = 0; i < local_n; ++i) {
            local_x[i] += alpha * local_p[i];
            local_r[i] -= alpha * local_Ap[i];
        }

        double local_rsNew = localDot(local_r.data(), local_r.data(), local_n);
        double rsNew = 0.0;
        MPI_Allreduce(&local_rsNew, &rsNew, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        if (abs(rsOld) < 1e-15) {
            return iter;
        }

        double beta = rsNew / rsOld;

        for (int i = 0; i < local_n; ++i) {
            local_p[i] = local_r[i] + beta * local_p[i];
        }

        rsOld = rsNew;
    }

    return maxIters;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0) {
        cout << "==================================================" << endl;
        cout << "      MPI Conjugate Gradient (CG) Solver          " << endl;
        cout << "==================================================" << endl;
        cout << "Running with " << size << " MPI process(es)." << endl;
    }

    while (true) {
        int n = 0;
        int status = 1;

        if (rank == 0) {
            if (!getValidMatrixDimension(n)) {
                status = 0;
            }
        }

        MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (status == 0) {
            break;
        }
        MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

        int maxIters = 500;
        double tol = 1e-6;

        vector<int> rowCounts, rowDispls;
        vector<int> elemCounts, elemDispls;
        computePartition(n, size, rowCounts, rowDispls);

        for (int r = 0; r < size; ++r) {
            elemCounts.push_back(rowCounts[r] * n);
            elemDispls.push_back(rowDispls[r] * n);
        }

        int local_n = rowCounts[rank];
        vector<double> local_A(static_cast<size_t>(local_n) * n);
        vector<double> local_b(local_n);
        vector<double> local_x(local_n, 0.0);

        vector<double> full_A, full_b;
        int genOk = 1;

        if (rank == 0) {
            cout << "\nGenerating " << n << "x" << n << " SPD Matrix on rank 0..." << endl;
            if (!generateSPDDataRoot(full_A, full_b, n)) {
                genOk = 0;
            }
            else {
                cout << "Data generation complete. Distributing rows & starting benchmark..." << endl;
            }
        }

        MPI_Bcast(&genOk, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!genOk) {
            continue;
        }

        MPI_Scatterv(full_A.data(), elemCounts.data(), elemDispls.data(), MPI_DOUBLE,
            local_A.data(), local_n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(full_b.data(), rowCounts.data(), rowDispls.data(), MPI_DOUBLE,
            local_b.data(), local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        full_A.clear();
        full_A.shrink_to_fit();
        full_b.clear();
        full_b.shrink_to_fit();

        fill(local_x.begin(), local_x.end(), 0.0);
        conjugateGradientMPI(
            local_A.data(), local_b.data(), local_x,
            local_n, n, rowCounts, rowDispls,
            maxIters, tol
        );

        const int RUNS = 5;
        vector<double> times;
        times.reserve(RUNS);
        int finalIters = 0;

        for (int run = 0; run < RUNS; ++run) {
            fill(local_x.begin(), local_x.end(), 0.0);
            MPI_Barrier(MPI_COMM_WORLD);
            double startTime = MPI_Wtime();

            finalIters = conjugateGradientMPI(
                local_A.data(), local_b.data(), local_x,
                local_n, n, rowCounts, rowDispls,
                maxIters, tol
            );

            MPI_Barrier(MPI_COMM_WORLD);
            double endTime = MPI_Wtime();
            times.push_back((endTime - startTime) * 1000.0);
        }

        vector<double> full_x;
        if (rank == 0) {
            full_x.resize(n);
        }
        MPI_Gatherv(local_x.data(), local_n, MPI_DOUBLE,
            full_x.data(), rowCounts.data(), rowDispls.data(), MPI_DOUBLE,
            0, MPI_COMM_WORLD);

        if (rank == 0) {
            sort(times.begin(), times.end());
            double medianTime = times[RUNS / 2];
            double sumTime = 0.0;
            for (double t : times) {
                sumTime += t;
            }
            double avgTime = sumTime / RUNS;

            cout << "----------------------------------------" << endl;
            if (finalIters == -1) {
                cout << "Status               : Division by zero avoided" << endl;
            }
            else if (finalIters >= maxIters) {
                cout << "Status               : Reached max iterations (" << maxIters << ")" << endl;
            }
            else {
                cout << "Converged In         : " << finalIters << " iterations" << endl;
            }
            cout << "Matrix Size          : " << n << " x " << n << endl;
            cout << "MPI Processes (P)    : " << size << endl;
            cout << "MPI Median Time (Tp) : " << medianTime << " ms" << endl;
            cout << "MPI Avg Time (5 runs): " << avgTime << " ms" << endl;
            cout << "Solution x[0]        : " << full_x[0] << endl;
            cout << "----------------------------------------" << endl;
        }
    }

    if (rank == 0) {
        cout << "\nProgram exited successfully. Goodbye!" << endl;
    }

    MPI_Finalize();
    return 0;
}