# Builds conv_inplace.exe. Uses VS 2022 (D:\Visual Studio\Product) for the C++ host compiler
# and CUDA 13.3. RTX 3060 = compute capability 8.6 -> sm_86.
$vcvars = "D:\Visual Studio\Product\VC\Auxiliary\Build\vcvars64.bat"
$nvcc   = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe"
Set-Location $PSScriptRoot
cmd /c "`"$vcvars`" >nul 2>&1 && `"$nvcc`" -O3 -std=c++14 -arch=sm_86 -o conv_inplace.exe conv_inplace.cu"
if ($LASTEXITCODE -eq 0) { Write-Host "Build OK" -ForegroundColor Green } else { Write-Host "Build FAILED" -ForegroundColor Red }
