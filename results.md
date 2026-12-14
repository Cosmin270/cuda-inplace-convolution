| Matrix | Variant | Strip rows | Threads per block | Threads per launch | Compute time (ms) | Time with transfers (ms) | Whole program (ms) | Speedup (Tseq/Tpar) | Extra memory |
|---|---|---|---|---|---|---|---|---|---|
| 10x10 | sequential (CPU) | - | 1 | 1 | 0,0012 | 0,0012 | 11,4 | 1,00 | 0,1 KB |
| 10x10 | CUDA in-place (1 thread / element) | 10 | 256 | 100 | 0,1532 | 0,2791 | 128,8 | 0,01 | 0,5 KB |
| 10x10 | CUDA in-place (1 thread / element) | 10 | 256 | 100 | 0,1950 | 0,3498 | 120,2 | 0,01 | 0,5 KB |
| 10x10 | CUDA in-place (1 thread / element) | 10 | 256 | 100 | 0,1593 | 0,2844 | 119,9 | 0,01 | 0,5 KB |
| 1000x1000 | sequential (CPU) | - | 1 | 1 | 3,1388 | 3,1388 | 27,3 | 1,00 | 7,8 KB |
| 1000x1000 | CUDA in-place (1 thread / element) | 64 | 256 | 64000 | 1,2654 | 2,1474 | 136,9 | 2,48 | 257,8 KB |
| 1000x1000 | CUDA in-place (1 thread / element) | 256 | 256 | 256000 | 0,2797 | 1,1641 | 136,4 | 11,22 | 1.007,8 KB |
| 1000x1000 | CUDA in-place (1 thread / element) | 1000 | 256 | 1000000 | 0,1344 | 1,0315 | 136,0 | 23,35 | 3.914,1 KB |
| 10000x10000 | sequential (CPU) | - | 1 | 1 | 308,5021 | 308,5021 | 1.569,5 | 1,00 | 78,1 KB |
| 10000x10000 | CUDA in-place (1 thread / element) | 64 | 256 | 640000 | 10,2428 | 87,7276 | 1.461,0 | 30,12 | 2.578,1 KB |
| 10000x10000 | CUDA in-place (1 thread / element) | 256 | 256 | 2560000 | 5,6147 | 80,9114 | 1.447,2 | 54,95 | 10.078,1 KB |
| 10000x10000 | CUDA in-place (1 thread / element) | 1024 | 256 | 10240000 | 5,3388 | 121,6485 | 1.487,2 | 57,79 | 40.078,1 KB |
