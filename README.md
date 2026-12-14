# CUDA Project – Laboratory 2 (in-place 3x3 convolution)

Full documentation: `DOCUMENTATION.md`.

## Build

```
.\build.ps1
```

## Run

```
conv_inplace gen  10000 10000 3 date.txt 2026   # create the input file once
conv_inplace seq  date.txt output.txt           # sequential version
conv_inplace cuda date.txt output.txt 256       # CUDA version, 256 rows per strip
conv_inplace verify output.txt output_seq.txt   # compare two output files
```

## Tests

```
.\run_tests.ps1
```

Runs every variant 10 times for 10x10, 1000x1000 and 10000x10000, verifies every run against the sequential output, writes every run to `runs.csv` and the averages to `results.csv` / `results.md`.
