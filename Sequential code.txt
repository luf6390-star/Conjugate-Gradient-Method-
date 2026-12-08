#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>
#include <string>
#include <sstream>
#include <limits>
#include <cstdlib> // For system("cls") or system("clear")

using namespace std;

// Utility function to clear screen across Windows and Linux/Mac
void clearScreen() {
#if defined(_WIN32) || defined(_WIN64)
    system("cls");
#else
    system("clear");
#endif
}

// Helper to pause after an error and clear screen upon key press
void handleInputError(const string& errorMessage) {
    cout << errorMessage << endl;
    cout << "--> Press Enter to clear error screen and try again...";
    string dummy;
    getline(cin, dummy);
    clearScreen();
}

// Vector dot product
double dotProduct(const double* a, const double* b, int n) {
    double result = 0.0;
    for (int i = 0; i < n; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

// Matrix-vector multiplication using 1D contiguous memory array
void matrixVectorProduct(const double* A, const double* x, double* y, int n) {
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        int rowOffset = i * n;
        for (int j = 0; j < n; ++j) {
            sum += A[rowOffset + j] * x[j];
        }
        y[i] = sum;
    }
}

// Sequential Conjugate Gradient Algorithm with division safeguards
void conjugateGradient(const double* A, const double* b, double* x, int n, int maxIters, double tol) {
    vector<double> r(n), p(n), Ap(n);

    matrixVectorProduct(A, x, r.data(), n);
    for (int i = 0; i < n; ++i) {
        r[i] = b[i] - r[i];
        p[i] = r[i];
    }

    double rsOld = dotProduct(r.data(), r.data(), n);

    for (int iter = 0; iter < maxIters; ++iter) {
        if (sqrt(rsOld) < tol) {
            cout << "Converged in " << iter << " iterations." << endl;
            return;
        }

        matrixVectorProduct(A, p.data(), Ap.data(), n);
        double pAp = dotProduct(p.data(), Ap.data(), n);

        if (abs(pAp) < 1e-15) {
            cout << "Warning: Division by zero avoided (pAp is close to 0)." << endl;
            return;
        }

        double alpha = rsOld / pAp;

        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }

        double rsNew = dotProduct(r.data(), r.data(), n);

        if (abs(rsOld) < 1e-15) {
            cout << "Converged (Residual reached zero threshold)." << endl;
            return;
        }

        double beta = rsNew / rsOld;

        for (int i = 0; i < n; ++i) {
            p[i] = r[i] + beta * p[i];
        }

        rsOld = rsNew;
    }
    cout << "Reached maximum iterations without full convergence." << endl;
}

// Generate SPD Matrix with reproducibility and memory error check
bool generateSPDData(double* A, double* b, int n) {
    mt19937 rng(42);
    uniform_real_distribution<double> dist(0.1, 1.0);

    try {
        vector<double> M(static_cast<size_t>(n) * n);
        for (size_t i = 0; i < static_cast<size_t>(n) * n; ++i) {
            M[i] = dist(rng);
        }
        for (int i = 0; i < n; ++i) {
            b[i] = dist(rng);
        }

        for (int i = 0; i < n; ++i) {
            int rowI = i * n;
            for (int j = i; j < n; ++j) {
                double sum = 0.0;
                int rowJ = j * n;
                for (int k = 0; k < n; ++k) {
                    sum += M[rowI + k] * M[rowJ + k];
                }
                A[rowI + j] = sum;
                A[rowJ + i] = sum;
            }
            A[rowI + i] += n;
        }
    }
    catch (const bad_alloc& e) {
        cerr << "\n[Error] Out of memory when generating matrix!" << endl;
        return false;
    }
    return true;
}

// Robust Function to process user input cleanly
bool getValidMatrixDimension(int& n) {
    string inputStr;
    while (true) {
        cout << "\nEnter Matrix Dimension N (e.g., 1000, 1500, 2000, 2500, 3000)";
        cout << "\nor type 'q' or 'exit' to quit: ";

        if (!getline(cin, inputStr)) {
            return false;
        }

        // Trim leading and trailing spaces
        size_t start = inputStr.find_first_not_of(" \t\r\n");
        if (start == string::npos) {
            handleInputError("\n[Input Warning] Empty input! Please enter a valid integer or 'q'.");
            cout << "==================================================" << endl;
            cout << "   Sequential Conjugate Gradient (CG) Solver      " << endl;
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
                cout << "   Sequential Conjugate Gradient (CG) Solver      " << endl;
                cout << "==================================================" << endl;
            }
            else if (tempVal > 20000) {
                handleInputError("\n[Input Warning] Dimension too large (N > 20000). System memory might crash!");
                cout << "==================================================" << endl;
                cout << "   Sequential Conjugate Gradient (CG) Solver      " << endl;
                cout << "==================================================" << endl;
            }
            else {
                n = tempVal;
                return true; // Input is valid, proceed without screen clearing
            }
        }
        else {
            handleInputError("\n[Input Warning] Invalid input! Non-integer or invalid characters detected.");
            cout << "==================================================" << endl;
            cout << "   Sequential Conjugate Gradient (CG) Solver      " << endl;
            cout << "==================================================" << endl;
        }
    }
}

int main() {
    int n;
    cout << "==================================================" << endl;
    cout << "   Sequential Conjugate Gradient (CG) Solver      " << endl;
    cout << "==================================================" << endl;

    // Continuous benchmark loop
    while (getValidMatrixDimension(n)) {
        int maxIters = 500;
        double tol = 1e-6;

        cout << "\nGenerating " << n << "x" << n << " SPD Matrix (1D Memory)..." << endl;

        try {
            vector<double> A(static_cast<size_t>(n) * n);
            vector<double> b(n);
            vector<double> x(n, 0.0);

            if (!generateSPDData(A.data(), b.data(), n)) {
                continue;
            }
            cout << "Data generation complete. Starting benchmark..." << endl;

            auto startTime = chrono::high_resolution_clock::now();
            conjugateGradient(A.data(), b.data(), x.data(), n, maxIters, tol);
            auto endTime = chrono::high_resolution_clock::now();

            chrono::duration<double, milli> elapsedTime = endTime - startTime;

            // Output block designed for easy screenshotting
            cout << "----------------------------------------" << endl;
            cout << "Matrix Size          : " << n << " x " << n << endl;
            cout << "Sequential Time (Ts) : " << elapsedTime.count() << " ms" << endl;
            cout << "----------------------------------------" << endl;
        }
        catch (const bad_alloc& e) {
            handleInputError("\n[Memory Error] Failed to allocate array. Dimension N=" + to_string(n) + " is too large.");
            cout << "==================================================" << endl;
            cout << "   Sequential Conjugate Gradient (CG) Solver      " << endl;
            cout << "==================================================" << endl;
        }
    }

    cout << "\nProgram exited successfully. Goodbye!" << endl;
    return 0;
}

