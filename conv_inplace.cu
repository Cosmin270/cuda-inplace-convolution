// CUDA Project - Laboratory 2
// Convolution with a 3x3 kernel, the result is stored in the same matrix F (in-place).
// We are not allowed to allocate a second matrix, only temporary vectors (rows).
//
// Border rule: outside the matrix we use the closest border element
// (F[-1][j] = F[0][j], F[n][j] = F[n-1][j], F[i][-1] = F[i][0], F[i][m] = F[i][m-1]).
//
// How to run:
//   conv_inplace gen    n m k file [seed]          -> generates a random input file
//   conv_inplace seq    date.txt output.txt         -> sequential version (CPU)
//   conv_inplace cuda   date.txt output.txt [stripRows] -> CUDA version (1 thread / element)
//   conv_inplace verify file1 file2                -> checks if two files are identical

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "file_io.h"

#define K 3

// if a CUDA function returns an error we print it and stop the program
void checkCuda(cudaError_t err, int line) {
    if (err != cudaSuccess) {
        printf("CUDA error: %s (line %d)\n", cudaGetErrorString(err), line);
        exit(1);
    }
}
#define CUDA_CHECK(call) checkCuda(call, __LINE__)

// the kernel C is stored in constant memory on the GPU
__constant__ int deviceKernel[K * K];


// computes the new value of the element from column j
// rowAbove, row, rowBelow must contain the ORIGINAL values of rows i-1, i, i+1
// (used both on the CPU and on the GPU)
__host__ __device__ inline int convolvePixel(const int* rowAbove, const int* row, const int* rowBelow,
                                             int j, int m, const int* C) {
    int left = j - 1;
    if (left < 0) {
        left = 0;
    }
    int right = j + 1;
    if (right > m - 1) {
        right = m - 1;
    }

    int sum = 0;
    sum += rowAbove[left] * C[0] + rowAbove[j] * C[1] + rowAbove[right] * C[2];
    sum += row[left] * C[3] + row[j] * C[4] + row[right] * C[5];
    sum += rowBelow[left] * C[6] + rowBelow[j] * C[7] + rowBelow[right] * C[8];
    return sum;
}


// ------------------------------- SEQUENTIAL VERSION -------------------------------
// We go through the rows from top to bottom and we keep 2 temporary vectors:
//   oldAbove   = original values of row i-1 (row i-1 is already overwritten in F)
//   oldCurrent = original values of row i   (we copy it before overwriting it)
// Row i+1 is not modified yet, so we read it directly from F.
// Extra memory: 2 vectors of size m -> O(m)
void convolveSequential(int* F, int n, int m, int* C) {
    int* oldAbove = new int[m];
    int* oldCurrent = new int[m];

    // above row 0 we have row 0 again (border rule)
    for (int j = 0; j < m; j++) {
        oldAbove[j] = F[j];
    }

    for (int i = 0; i < n; i++) {
        // save row i
        for (int j = 0; j < m; j++) {
            oldCurrent[j] = F[i * m + j];
        }

        // the row below: row i+1, or row n-1 again if i is the last row
        int* rowBelow;
        if (i < n - 1) {
            rowBelow = &F[(i + 1) * m];
        } else {
            rowBelow = oldCurrent;
        }

        // compute row i and write it in F
        for (int j = 0; j < m; j++) {
            F[i * m + j] = convolvePixel(oldAbove, oldCurrent, rowBelow, j, m, C);
        }

        // for the next row, row i becomes the row above
        int* aux = oldAbove;
        oldAbove = oldCurrent;
        oldCurrent = aux;
    }

    delete[] oldAbove;
    delete[] oldCurrent;
}


// ------------------------------- CUDA VERSION (STRIPS) -------------------------------
// One thread for every element. The matrix is processed in strips of stripRows rows,
// one strip after another. For every strip:
//   1. we copy the original rows of the strip into a buffer, plus the row above
//      and the row below the strip:
//        buffer row 0          = row above the strip
//        buffer rows 1..rows   = rows of the strip
//        buffer row rows+1     = row below the strip
//   2. we start one thread for every element of the strip; every thread reads from the
//      buffer and writes the result in F.
// The row above the strip was overwritten by the previous strip, but its original values
// are still in the buffer (it was the last row of the previous strip).
//
// Extra memory: (stripRows + 2) * m, stripRows is a constant (256) -> O(m)

__global__ void convolveStrip(int* F, int* buffer, int firstRow, int rows, int m) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;   // column
    int r = blockIdx.y * blockDim.y + threadIdx.y;   // row inside the strip
    if (r >= rows || j >= m) {
        return;
    }

    // row r of the strip is row r+1 in the buffer
    int* rowAbove = &buffer[r * m];
    int* row = &buffer[(r + 1) * m];
    int* rowBelow = &buffer[(r + 2) * m];

    F[(firstRow + r) * m + j] = convolvePixel(rowAbove, row, rowBelow, j, m, deviceKernel);
}


// ------------------------------- HOST FUNCTIONS -------------------------------

// the results of a GPU run
struct GpuResult {
    float computeMs;    // time for the kernels only (this is the time we report)
    float totalMs;      // kernels + copying the matrix to the GPU and back
    int extraBytes;     // extra memory used on the GPU (without the matrix)
    int stripRows;      // height of a strip
};

float elapsedMs(cudaEvent_t start, cudaEvent_t stop) {
    float ms = 0;
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
}

// The first CUDA calls are slow (the driver starts), so we run the kernel once
// on a 1x1 matrix before measuring anything.
void warmUpGpu() {
    int* matrix;   // a 1x1 matrix
    int* buffer;   // its buffer: row above + the row + row below
    CUDA_CHECK(cudaMalloc(&matrix, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&buffer, 3 * sizeof(int)));
    CUDA_CHECK(cudaMemset(matrix, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(buffer, 0, 3 * sizeof(int)));

    convolveStrip<<<1, 1>>>(matrix, buffer, 0, 1, 1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(matrix);
    cudaFree(buffer);
}


// CUDA version (strips, one thread for every element)
GpuResult runCudaStrips(int* F, int n, int m, int* C, int stripRows) {
    warmUpGpu();
    CUDA_CHECK(cudaMemcpyToSymbol(deviceKernel, C, K * K * sizeof(int)));

    if (stripRows <= 0) {
        stripRows = 256;
    }
    if (stripRows > n) {
        stripRows = n;
    }
    int rowSize = m * sizeof(int);   // size of one row in bytes

    // memory on the GPU: the matrix and the buffer with stripRows + 2 rows
    int* dF;
    int* dBuffer;
    CUDA_CHECK(cudaMalloc(&dF, n * m * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dBuffer, (stripRows + 2) * rowSize));

    cudaEvent_t totalStart, computeStart, computeStop, totalStop;
    cudaEventCreate(&totalStart);
    cudaEventCreate(&computeStart);
    cudaEventCreate(&computeStop);
    cudaEventCreate(&totalStop);

    // copy the matrix to the GPU
    cudaEventRecord(totalStart);
    CUDA_CHECK(cudaMemcpy(dF, F, n * m * sizeof(int), cudaMemcpyHostToDevice));

    cudaEventRecord(computeStart);

    // blocks of 32 x 8 = 256 threads, x goes along the row
    dim3 threads(32, 8);

    for (int firstRow = 0; firstRow < n; firstRow += stripRows) {
        int rows = stripRows;
        if (firstRow + rows > n) {
            rows = n - firstRow;   // the last strip can be smaller
        }

        // buffer row 0 = the row above the strip
        if (firstRow == 0) {
            // above row 0 we have row 0 again
            CUDA_CHECK(cudaMemcpy(dBuffer, dF, rowSize, cudaMemcpyDeviceToDevice));
        } else {
            // the last row of the previous strip is still in the buffer, at position stripRows
            CUDA_CHECK(cudaMemcpy(dBuffer, &dBuffer[stripRows * m], rowSize, cudaMemcpyDeviceToDevice));
        }

        // buffer rows 1 .. rows+1 = the rows of the strip and the row below
        if (firstRow + rows < n) {
            // the row below is not modified yet, so we copy rows+1 rows together
            CUDA_CHECK(cudaMemcpy(&dBuffer[m], &dF[firstRow * m], (rows + 1) * rowSize, cudaMemcpyDeviceToDevice));
        } else {
            // last strip: below the last row we have the last row again
            CUDA_CHECK(cudaMemcpy(&dBuffer[m], &dF[firstRow * m], rows * rowSize, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(&dBuffer[(rows + 1) * m], &dF[(n - 1) * m], rowSize, cudaMemcpyDeviceToDevice));
        }

        // one thread for every element of the strip
        dim3 blocks((m + 31) / 32, (rows + 7) / 8);
        convolveStrip<<<blocks, threads>>>(dF, dBuffer, firstRow, rows, m);
        CUDA_CHECK(cudaGetLastError());
    }

    cudaEventRecord(computeStop);

    // copy the result back
    CUDA_CHECK(cudaMemcpy(F, dF, n * m * sizeof(int), cudaMemcpyDeviceToHost));
    cudaEventRecord(totalStop);

    GpuResult result;
    result.computeMs = elapsedMs(computeStart, computeStop);
    result.totalMs = elapsedMs(totalStart, totalStop);
    result.extraBytes = (stripRows + 2) * rowSize;
    result.stripRows = stripRows;

    cudaEventDestroy(totalStart);
    cudaEventDestroy(computeStart);
    cudaEventDestroy(computeStop);
    cudaEventDestroy(totalStop);
    cudaFree(dF);
    cudaFree(dBuffer);
    return result;
}


// ------------------------------- MAIN -------------------------------

void printUsage() {
    printf("usage:\n");
    printf("  conv_inplace gen    n m k file [seed]\n");
    printf("  conv_inplace seq    input output\n");
    printf("  conv_inplace cuda   input output [stripRows]\n");
    printf("  conv_inplace verify file1 file2\n");
    exit(1);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printUsage();
    }
    char* mode = argv[1];

    // generate the input file
    if (strcmp(mode, "gen") == 0) {
        if (argc < 6) {
            printUsage();
        }
        int seed = 12345;
        if (argc > 6) {
            seed = atoi(argv[6]);
        }
        generateInput(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), argv[5], seed);
        return 0;
    }

    // compare two output files
    if (strcmp(mode, "verify") == 0) {
        if (argc < 4) {
            printUsage();
        }
        return verifyFiles(argv[2], argv[3]);
    }

    if (argc < 4) {
        printUsage();
    }

    // read the input (not included in the measured time)
    InputData in = readInput(argv[2]);
    if (in.k != K) {
        printf("Only k = 3 is supported\n");
        return 1;
    }
    int n = in.n;
    int m = in.m;
    int* F = in.F;
    int* C = in.C;

    if (strcmp(mode, "seq") == 0) {
        auto start = std::chrono::high_resolution_clock::now();
        convolveSequential(F, n, m, C);
        auto stop = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(stop - start).count();

        int extraBytes = 2 * m * sizeof(int);
        printf("RESULT mode=seq n=%d m=%d compute_ms=%.4f total_ms=%.4f extra_bytes=%d\n",
               n, m, ms, ms, extraBytes);
    }
    else if (strcmp(mode, "cuda") == 0) {
        int stripRows = 256;
        if (argc > 4) {
            stripRows = atoi(argv[4]);
        }
        GpuResult r = runCudaStrips(F, n, m, C, stripRows);
        int threadsPerLaunch = r.stripRows * m;
        printf("RESULT mode=cuda n=%d m=%d strip_rows=%d threads_per_launch=%d compute_ms=%.4f total_ms=%.4f extra_bytes=%d\n",
               n, m, r.stripRows, threadsPerLaunch, r.computeMs, r.totalMs, r.extraBytes);
    }
    else {
        printUsage();
    }

    // write the result (not included in the measured time)
    writeMatrix(argv[3], F, n, m);

    delete[] in.F;
    delete[] in.C;
    return 0;
}
