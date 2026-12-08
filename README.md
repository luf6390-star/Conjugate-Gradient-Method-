# Conjugate Gradient Method with CUDA

## Overview

This project solves dense symmetric positive definite linear systems of the form `Ax = b` using the Conjugate Gradient (CG) method. It compares a sequential CPU solver with a CUDA-assisted solver using the same input matrix and right-hand-side vector.

The CUDA solver uses the GPU for matrix–vector multiplication, with one CUDA thread computing one matrix row. The CPU handles dot products, vector updates and convergence checks.

## Files

| File | Description |
| --- | --- |
| `matvec_practice.cu` | Runs a small matrix–vector multiplication example on the GPU and checks the result against the expected values. |
| `cg_benchmark.cu` | Runs the sequential CPU and CUDA-assisted CG solvers, measures execution time and verifies their solutions. |

## Requirements

- An NVIDIA GPU with CUDA support
- NVIDIA CUDA Toolkit with the `nvcc` compiler
- A C++17-compatible host compiler

The programs were tested on an NVIDIA Tesla T4 GPU in Google Colab.

## Build and Run

Run the following commands from the directory containing both `.cu` files. In Google Colab, select a GPU runtime and place `%%bash` on the first line of the cell containing the commands.

### Matrix–vector multiplication example

```bash
nvcc -O2 -std=c++17 -arch=native matvec_practice.cu -o matvec_practice
./matvec_practice
```

### Conjugate Gradient benchmark

```bash
nvcc -O2 -std=c++17 -arch=native cg_benchmark.cu -o cg_benchmark
./cg_benchmark 1000 1500 2000 2500 3000
```

Each argument specifies the dimension of a square matrix. For example, `1000` runs the benchmark on a `1000 × 1000` matrix.

The benchmark uses **128 CUDA threads per block** by default. To test another block size, change `threadsPerBlock` in `cg_benchmark.cu`, recompile and run the benchmark again.

## Expected Output

The matrix–vector multiplication example prints `y[0] = 6` and `y[1] = 7` and reports `PASS` when both results match the expected values.

For each matrix size, the benchmark prints the CUDA block size and the CPU and CUDA execution times in milliseconds. It also reports the iteration count, final residual, convergence status and solution check.

The reported speedup is the sequential CPU time divided by the CUDA time from the same benchmark run. `Solution Check` reports `PASS` when both residuals meet the convergence tolerance and the two solutions agree within the program's verification threshold.
