# CUDA Project – Laboratory 2: In-place 3x3 Convolution

**Team:** _Student 1 name_, _Student 2 name_ – _group_

**Contents:** 1. Requirements analysis · 2. Design: sequential algorithm · 3. Design: CUDA thread partitioning · 4. Design: data structures and functions · 5. Implementation details · 6. Test cases and results · 7. Results analysis · 8. Space complexity · 9. Conclusions · 10. Files

## 1. Requirements analysis

The program applies a 3x3 convolution kernel **C** to a matrix **F** (n rows, m columns) and stores the result **back in F**, using only temporary vectors. The project solves the Laboratory 2 problem (maximum grade 10).

Each element is replaced by the weighted sum of itself and its 8 neighbours:

```
F'[i][j] = F[i-1][j-1]*C[0][0] + F[i-1][j]*C[0][1] + F[i-1][j+1]*C[0][2]
         + F[i  ][j-1]*C[1][0] + F[i  ][j]*C[1][1] + F[i  ][j+1]*C[1][2]
         + F[i+1][j-1]*C[2][0] + F[i+1][j]*C[2][1] + F[i+1][j+1]*C[2][2]
```

**Border rule.** Elements outside the matrix take the value of the nearest border element: `F[-1][j] = F[0][j]`, `F[n][j] = F[n-1][j]`, `F[i][-1] = F[i][0]`, `F[i][m] = F[i][m-1]`, and the same for the corners. In code this is done by clamping the indices.

**Laboratory 2 requirements:**

- Postcondition: the initial matrix F contains the filtered image.
- Constraint: no result matrix and no temporary matrix may be allocated; only temporary vectors, with O(n) space complexity.
- The sequential version must also use temporary vectors.
- Kernel size k = 3, dynamic allocation, input read from `date.txt`, result written to `output.txt`.

**Why in-place is difficult.** Computing row i needs the **original** values of rows i-1, i and i+1. If F is overwritten while it is being processed, row i-1 already contains new values when row i is computed. Every algorithm below therefore saves a copy of exactly the rows it is about to lose.

---

## 2. Design: sequential algorithm (CPU)

Function: `convolveSequential`.

The rows are processed from top to bottom with two temporary vectors of length m:

- `oldAbove` – original values of row i-1 (row i-1 has already been overwritten in F)
- `oldCurrent` – original values of row i

For every row i:

1. Copy row i into `oldCurrent`.
2. Choose the row below: row i+1 is not modified yet, so it is read directly from F. For the last row, the row below is row n-1 itself (`oldCurrent`).
3. Compute every element of row i from `oldAbove`, `oldCurrent` and the row below, and write it into F.
4. Swap the two pointers: the original row i becomes the row above for the next step (no data is copied).

At the start, `oldAbove` is a copy of row 0 (border rule: row -1 = row 0).

**Extra memory:** 2 vectors of length m → **O(m)**.

The sequential version is the reference for correctness (every parallel output is compared with it) and gives Tseq for the speedup.

---

## 3. Design: CUDA thread partitioning

The CUDA version follows the style required by the project: **one thread for every element** that is computed. The kernel C is stored in `__constant__` memory, because all threads read the same 9 values and constant memory broadcasts them to a whole warp in one read. The CPU and the GPU use the same function `convolvePixel` (declared `__host__ __device__`).

### 3.1 In-place CUDA version: strips (`cuda` mode)

The matrix is processed in horizontal **strips** of R rows (R = 64, 256 or 1024), one strip after another. For every strip:

1. The original rows needed by the strip are copied into a buffer (`cudaMemcpy` device → device):

   | Buffer row | Content |
   |---|---|
   | 0 | original row above the strip |
   | 1 … rows | original rows of the strip |
   | rows + 1 | original row below the strip |

2. The kernel `convolveStrip` is launched with **R × m threads**, one per element. Every thread reads its 3×3 neighbourhood from the buffer (which contains only original values) and writes the result into F. Since no thread reads from F during this kernel, overwriting F is safe and no synchronisation between threads is needed.

The row above a strip was overwritten by the previous strip, but its original values are still in the buffer (it was the last row of the previous strip, buffer row R), so it is moved to buffer row 0 before the next strip is copied. For the first strip, row 0 is used (border rule); for the last strip, the row below is row n-1 again.

**Thread partitioning.** Blocks have 32 × 8 = 256 threads (`dim3 threads(32, 8)`); the grid has ⌈m/32⌉ × ⌈rows/8⌉ blocks. x runs along the row, so the 32 threads of a warp read 32 consecutive integers (coalesced memory access). Thread (x, y) of block (bx, by) computes column `j = bx·32 + x` and strip row `r = by·8 + y`; threads outside the strip return immediately.

Example: for m = 10000 and R = 256, one launch has 313 × 32 blocks × 256 threads = 2,560,000 threads, one per element of the strip.

**Extra memory:** a buffer of R + 2 rows; R is a constant → **O(m)**.

---

## 4. Design: data structures and functions

### 4.1 Data structures

| Name | Type / size | Where | Purpose |
|---|---|---|---|
| `F` | `int[n * m]`, row-major: element (i, j) is `F[i * m + j]` | host (`new int[]`), GPU (`cudaMalloc`) | the matrix; at the end it contains the filtered image |
| `C` / `deviceKernel` | `int[9]` | host / GPU `__constant__` memory | the 3x3 kernel, row-major |
| `oldAbove`, `oldCurrent` | `int[m]` each | host | sequential version: original rows i-1 and i |
| `buffer` | `int[(R + 2) * m]` | GPU | CUDA version: original rows of the current strip + the row above and below |
| `InputData` | struct: `n`, `m`, `k`, `F`, `C` | host | the content of `date.txt` |
| `GpuResult` | struct: `computeMs`, `totalMs`, `extraBytes`, `stripRows` | host | the measurements of one GPU run |

### 4.2 Functions

**Computation (`conv_inplace.cu`)**

| Function | Runs on | Input / precondition | Result / postcondition |
|---|---|---|---|
| `convolvePixel(rowAbove, row, rowBelow, j, m, C)` | CPU and GPU | 3 rows of length m holding original values of rows i-1, i, i+1; 0 ≤ j < m | returns the new value of element (i, j); columns -1 and m are clamped (border rule) |
| `convolveSequential(F, n, m, C)` | CPU | F is n × m, C is 3 × 3 | F contains the filtered image; uses 2 vectors of length m |
| `convolveStrip(F, buffer, firstRow, rows, m)` | GPU kernel, grid (⌈m/32⌉, ⌈rows/8⌉), 32 × 8 threads | `buffer` holds the original rows firstRow-1 … firstRow+rows (clamped) | rows firstRow … firstRow+rows-1 of F contain their filtered values |
| `runCudaStrips(F, n, m, C, stripRows)` | CPU | F, C on the host | copies F to the GPU, for every strip fills `buffer` and runs `convolveStrip`, copies F back; returns the times |
| `warmUpGpu()` | CPU | – | the kernel has been launched once on a 1x1 matrix (driver start-up is not measured) |
| `elapsedMs(start, stop)` | CPU | 2 recorded CUDA events | time between them in ms |
| `checkCuda(err, line)` | CPU | result of a CUDA call | stops the program with a message if the call failed |

**Input / output (`file_io.h`)**

| Function | Input / precondition | Result / postcondition |
|---|---|---|
| `readInput(path)` | file in the `date.txt` format | `InputData` with F and C allocated with `new` |
| `writeMatrix(path, F, n, m)` | F is n × m | the file contains n lines of m integers |
| `generateInput(n, m, k, path, seed)` | – | random input file: elements in [0, 255], kernel values in [-2, 2] |
| `verifyFiles(pathA, pathB)` | two files | returns 0 if they are identical byte by byte, 1 otherwise |
| `FastReader`, `FastWriter` | – | read / write integers through a 4 MB buffer |

### 4.3 Relations between functions

```
main
 ├─ gen    → generateInput
 ├─ verify → verifyFiles
 └─ seq / cuda
       readInput
       ├─ seq  → convolveSequential ───────────┐
       └─ cuda → runCudaStrips → convolveStrip ┴─→ convolvePixel
       writeMatrix
```

---

## 5. Implementation details

### Input / output

- `date.txt` contains `n m`, the matrix (n lines of m integers), `k`, and the kernel (k lines of k integers).
- The file is generated beforehand with random numbers (`conv_inplace gen n m 3 date.txt 2026`): elements in [0, 255], kernel values in [-2, 2]. The fixed seed makes the input identical for every run.
- The result matrix is written to `output.txt`.
- Reading and writing use 4 MB buffers (`file_io.h`) because the 10000×10000 file has about 400 MB of text.

### Time measurement

- Only the computation is measured; reading and writing the files are not included.
- CPU: `std::chrono::high_resolution_clock` around `convolveSequential`.
- GPU: `cudaEvent` timestamps recorded on the GPU around the kernels (`computeMs`). CPU timers are not used for the GPU because kernel launches are asynchronous.
- The time including the copies host → device → host is also reported (`totalMs`), for the analysis.
- Before measuring, `warmUpGpu()` runs every kernel once on a 1×1 matrix, so driver start-up and kernel loading are not included.

### Correctness verification

Each test case uses the same `date.txt` for all runs. The output of the first sequential run is saved as `output_seq.txt`. After **every** run (sequential and parallel, all 10 executions) `output.txt` is compared byte by byte with `output_seq.txt` (`conv_inplace verify`). All runs passed.

### Testing procedure

The script `run_tests.ps1` runs everything automatically. For every matrix size it:

1. generates `date.txt`;
2. runs the sequential version 10 times; each run is a separate execution of the program;
3. runs every CUDA configuration 10 times, also as separate executions, and verifies every run;
4. saves the times of **every run** in `runs.csv` (compute time, time with GPU transfers, whole-program time);
5. computes the arithmetic mean of the 10 runs and the speedup Tseq / Tpar, and saves them in `results.csv` / `results.md`.

Three times are measured for every run:

- **compute time** – only the computation (inside the program);
- **time with transfers** – computation + copying the matrix to the GPU and back (inside the program);
- **whole program** – the complete execution, including reading `date.txt` and writing `output.txt` (measured by the script).

### Test environment

| Component | Value |
|---|---|
| CPU | AMD Ryzen 5 5600X, 6 cores |
| RAM | 32 GB |
| GPU | NVIDIA GeForce RTX 3060, 12 GB, 28 multiprocessors, compute capability 8.6 |
| CUDA Toolkit | 13.3 |
| Host compiler | MSVC 14.44 (Visual Studio 2022) |
| Compile command | `nvcc -O3 -std=c++14 -arch=sm_86` |
| OS | Windows 11 Pro |

---

## 6. Test cases and results

Test cases (Laboratory 2, k = 3): N = M = 10, N = M = 1000, N = M = 10000. Every variant was executed 10 times as separate program executions, and every execution was verified against the sequential output (all 120 runs passed). The time of every single run is in `runs.csv`; the tables show the arithmetic mean of the 10 runs.

Columns:

- **Compute time** – only the computation (kernels on the GPU / the convolution loop on the CPU).
- **Time with transfers** – computation + copying the matrix to the GPU and back.
- **Whole program** – the complete execution, including reading `date.txt`, CUDA start-up and writing `output.txt`.
- **Speedup** = Tseq / Tpar, computed with the compute time.
- **Extra memory** = memory used besides the matrix itself.

### 6.1 N = M = 10, k = 3

| Variant | Strip rows | Threads per launch | Compute time (ms) | Time with transfers (ms) | Whole program (ms) | Speedup | Extra memory |
|---|---|---|---|---|---|---|---|
| Sequential (CPU) | – | 1 | **0.0012** | 0.0012 | 11.4 | 1.00 | 80 B |
| CUDA in-place | 10 | 100 | 0.1532 | 0.2791 | 128.8 | 0.01 | 0.5 KB |

For 10×10 every strip height (64, 256, 1024) is capped at n = 10, so the three CUDA configurations are identical; the table shows the best of the three.

### 6.2 N = M = 1000, k = 3

| Variant | Strip rows | Threads per launch | Compute time (ms) | Time with transfers (ms) | Whole program (ms) | Speedup | Extra memory |
|---|---|---|---|---|---|---|---|
| Sequential (CPU) | – | 1 | 3.1388 | 3.1388 | 27.3 | 1.00 | 7.8 KB |
| CUDA in-place | 64 | 64,000 | 1.2654 | 2.1474 | 136.9 | 2.48 | 257.8 KB |
| CUDA in-place | 256 | 256,000 | 0.2797 | 1.1641 | 136.4 | 11.22 | 1.0 MB |
| CUDA in-place | 1000 | 1,000,000 | **0.1344** | 1.0315 | 136.0 | **23.35** | 3.8 MB |

### 6.3 N = M = 10000, k = 3

| Variant | Strip rows | Threads per launch | Compute time (ms) | Time with transfers (ms) | Whole program (ms) | Speedup | Extra memory |
|---|---|---|---|---|---|---|---|
| Sequential (CPU) | – | 1 | 308.5021 | 308.5021 | 1,569.5 | 1.00 | 78.1 KB |
| CUDA in-place | 64 | 640,000 | 10.2428 | 87.7276 | 1,461.0 | 30.12 | 2.5 MB |
| CUDA in-place | 256 | 2,560,000 | 5.6147 | 80.9114 | 1,447.2 | 54.95 | 9.8 MB |
| CUDA in-place | 1024 | 10,240,000 | **5.3388** | 121.6485 | 1,487.2 | **57.79** | 39.1 MB |

### 6.4 Best variant for each size

| Matrix size | Best variant | Compute time (ms) | Speedup |
|---|---|---|---|
| 10 × 10 | Sequential (CPU) | 0.0012 | 1.00 |
| 1000 × 1000 | CUDA in-place, 1000 rows per strip (one strip) | 0.1344 | 23.35 |
| 10000 × 10000 | CUDA in-place, 1024 rows per strip | 5.3388 | 57.79 |

For 10000 × 10000, strips of 256 rows are almost as fast (5.61 ms, speedup 54.95) with a quarter of the extra memory (9.8 MB instead of 39.1 MB), so R = 256 is the best compromise.

---

## 7. Results analysis

**Sequential vs CUDA (compute time).**

- **10 × 10:** the sequential version is the fastest. Launching a kernel and copying the strip take tens of microseconds, much more than the 900 multiplications of the whole problem. The GPU is not useful for such small inputs.
- **1000 × 1000:** CUDA is up to 23× faster than the sequential version.
- **10000 × 10000:** CUDA is up to 58× faster (308.5 ms → 5.34 ms).

**Effect of the strip height.**

- Each strip costs 2–3 device-to-device copies and one kernel launch. With small strips (64 rows) there are many strips (16 for n = 1000, 157 for n = 10000), so these fixed costs dominate and fewer threads are launched each time: 1.27 ms on 1000 × 1000 and 10.24 ms on 10000 × 10000.
- With taller strips, millions of threads are launched at once and the GPU is fully used. On 10000 × 10000, 256 and 1024 rows per strip give 5.61 ms and 5.34 ms.
- On 1000 × 1000 the best choice is a single strip of 1000 rows (0.134 ms). The buffer is then as large as the matrix, so for medium matrices the fastest configuration uses more extra memory; R = 256 (0.280 ms, 1 MB) keeps the extra memory at a quarter of the matrix.

**Memory transfers.** Copying the 381 MB matrix to the GPU and back takes about 75–77 ms, about 14× longer than the computation itself. Including the transfers, the GPU is still about 3.8× faster than the CPU (80.9 ms vs 308.5 ms with R = 256). The 121.6 ms measured with R = 1024 comes from a few slower transfers in individual runs (see `runs.csv`), not from the computation.

**Whole program.** The whole execution is dominated by things that are not computation:

- Every CUDA run has a fixed start-up cost of about 110 ms (creating the CUDA context). This is why for 10 × 10 and 1000 × 1000 the whole GPU program (≈120–137 ms) is slower than the whole sequential program (11 ms and 27 ms).
- For 10000 × 10000, reading and writing the 400 MB text files take about 1.2 s. The whole program is only about 8% faster with CUDA (1,447 ms vs 1,570 ms), even though the computation is 55–58× faster.

---

## 8. Space complexity

| Variant | Extra memory | Formula | Complexity |
|---|---|---|---|
| Sequential (CPU) | 2 rows | 2 · m | O(m) |
| CUDA in-place (strips) | buffer of R + 2 rows | (R + 2) · m, R = constant | O(m) |
| A second matrix (not allowed, for reference) | n · m | n · m | O(n · m) |

Both variants respect the Laboratory 2 constraint: the extra memory grows only with the row length m, never with the number of rows n. The matrix F itself is the only n × m allocation (on the host and on the GPU). For 10000 × 10000 the extra memory is 78 KB (sequential) and 9.8 MB (CUDA, R = 256), compared with 381.5 MB for a second matrix.

---

## 9. Conclusions

- The CUDA version computes the correct result in place: all runs were identical to the sequential output.
- The GPU is not worth it for very small matrices (10 × 10), where the sequential version is fastest.
- For 1000 × 1000 the CUDA version is up to 23× faster; for 10000 × 10000 it is up to 58× faster (55× with R = 256 and a 9.8 MB buffer).
- The strip height is a trade-off: taller strips mean fewer launches and more threads per launch (faster), but a larger buffer.
- The in-place version needs 9.8 MB of extra memory (R = 256) instead of the 381.5 MB a second matrix would need.
- For large matrices, the transfers between CPU and GPU take much longer than the computation, and for the whole program reading and writing the files dominate.

---

## 10. Files

| File | Content |
|---|---|
| `conv_inplace.cu` | sequential version, CUDA in-place version (strips), `main` |
| `file_io.h` | reading / writing files, input generator, output verification |
| `build.ps1` | compilation with nvcc |
| `run_tests.ps1` | runs all tests 10 times, verifies every run, writes `runs.csv` (every run) and `results.csv` / `results.md` (averages) |
| `runs.csv` | the times of every single run |
| `results.csv`, `results.md` | the averages of the 10 runs |
| `date.txt` | input file |
| `output.txt` | result matrix |
