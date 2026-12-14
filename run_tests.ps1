# Performance testing script.
#
# For every test case:
#   - generates the input file date.txt once (the same input for all runs)
#   - runs every variant 10 times, each run is a separate execution of the program
#   - after EVERY run, compares output.txt with the output of the sequential version
#   - saves the times of EVERY run in runs.csv:
#       compute_ms  = time of the computation only (measured inside the program)
#       total_ms    = computation + copying data to/from the GPU (measured inside the program)
#       program_ms  = time of the whole program execution (measured by this script)
#   - saves the averages of the 10 runs in results.csv and results.md
param(
    [int]$Runs = 10,
    [int[]]$StripRows = @(64, 256, 1024)
)
$ErrorActionPreference = "Stop"
$exe = Join-Path $PSScriptRoot "conv_inplace.exe"
if (-not (Test-Path $exe)) { throw "conv_inplace.exe not found - run build.ps1 first" }
Set-Location $PSScriptRoot

$cases = @(
    @{ n = 10;    m = 10    },
    @{ n = 1000;  m = 1000  },
    @{ n = 10000; m = 10000 }
)

$runsFile = "runs.csv"
"n,m,variant,config,run,compute_ms,total_ms,program_ms,verified" | Set-Content $runsFile -Encoding utf8

# Runs the program once, measures the whole execution and returns the values from its RESULT line.
function Invoke-Run([string[]]$argList) {
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    $out = & $exe @argList
    $watch.Stop()
    if ($LASTEXITCODE -ne 0) { throw "run failed: $($argList -join ' ')" }

    $line = $out | Where-Object { $_ -like "RESULT*" } | Select-Object -First 1
    $values = @{}
    foreach ($pair in ($line -split ' ' | Where-Object { $_ -like '*=*' })) {
        $parts = $pair -split '='
        $values[$parts[0]] = $parts[1]
    }
    $values["program_ms"] = $watch.Elapsed.TotalMilliseconds
    return $values
}

# Compares output.txt with the output of the sequential version.
function Test-Output {
    & $exe verify "output.txt" "output_seq.txt" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "VERIFICATION FAILED" }
}

# Runs one variant $Runs times, verifies and logs every run, returns the averages.
function Invoke-Variant([int]$n, [int]$m, [string]$variant, [string]$config, [string[]]$argList, [bool]$isReference) {
    $sumCompute = 0.0; $sumTotal = 0.0; $sumProgram = 0.0
    for ($r = 1; $r -le $Runs; $r++) {
        $res = Invoke-Run $argList
        if ($isReference -and $r -eq 1) {
            Copy-Item output.txt output_seq.txt -Force   # the first sequential run is the reference
        }
        Test-Output
        "{0},{1},{2},{3},{4},{5},{6},{7},OK" -f $n, $m, $variant, $config, $r, `
            $res.compute_ms, $res.total_ms, $res.program_ms.ToString([Globalization.CultureInfo]::InvariantCulture) |
            Add-Content $runsFile -Encoding utf8
        $sumCompute += [double]$res.compute_ms
        $sumTotal   += [double]$res.total_ms
        $sumProgram += $res.program_ms
    }
    return @{ res = $res; compute = $sumCompute / $Runs; total = $sumTotal / $Runs; program = $sumProgram / $Runs }
}

$rows = @()
foreach ($c in $cases) {
    $n = $c.n; $m = $c.m
    Write-Host "=== n=$n m=$m ===" -ForegroundColor Cyan
    & $exe gen $n $m 3 date.txt 2026 | Out-Null

    # ---- sequential (the reference) ----
    $a = Invoke-Variant $n $m "sequential" "-" @("seq", "date.txt", "output.txt") $true
    $tSeq = $a.compute
    $rows += [pscustomobject]@{ n=$n; m=$m; variant="sequential (CPU)"; strip_rows="-"; threads=1; total_threads=1
        compute_ms=$a.compute; total_ms=$a.total; program_ms=$a.program; speedup=1.0; extra_bytes=$a.res.extra_bytes }
    Write-Host ("seq            : {0:N4} ms   (whole program {1:N1} ms)" -f $a.compute, $a.program)

    # ---- CUDA in-place: strips, one thread per element ----
    foreach ($sr in $StripRows) {
        $a = Invoke-Variant $n $m "cuda" "strip_rows=$sr" @("cuda", "date.txt", "output.txt", "$sr") $false
        $rows += [pscustomobject]@{ n=$n; m=$m; variant="CUDA in-place (1 thread / element)"; strip_rows=$a.res.strip_rows; threads=256
            total_threads=$a.res.threads_per_launch
            compute_ms=$a.compute; total_ms=$a.total; program_ms=$a.program; speedup=$tSeq / $a.compute; extra_bytes=$a.res.extra_bytes }
        Write-Host ("cuda r={0,-5} : {1:N4} ms   OK" -f $a.res.strip_rows, $a.compute)
    }

}

$rows | Export-Csv results.csv -NoTypeInformation

$md = @("| Matrix | Variant | Strip rows | Threads per block | Threads per launch | Compute time (ms) | Time with transfers (ms) | Whole program (ms) | Speedup (Tseq/Tpar) | Extra memory |",
        "|---|---|---|---|---|---|---|---|---|---|")
foreach ($r in $rows) {
    $md += "| {0}x{1} | {2} | {3} | {4} | {5} | {6:N4} | {7:N4} | {8:N1} | {9:N2} | {10:N1} KB |" -f `
        $r.n, $r.m, $r.variant, $r.strip_rows, $r.threads, $r.total_threads, $r.compute_ms, $r.total_ms, $r.program_ms, $r.speedup, ([double]$r.extra_bytes / 1024)
}
$md | Set-Content results.md -Encoding utf8
Write-Host "`nAll runs verified. Every run is in runs.csv, the averages are in results.csv / results.md" -ForegroundColor Green
