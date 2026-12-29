# Assemble the GPU (CUDA) bundle for maia3-uci on Windows.
#
#   cargo build --release --features cuda,embed-weights
#   pwsh scripts/make-bundle.ps1 -Out dist/maia3-uci-gpu
#
# Produces $Out containing maia3-uci.exe (weights compiled in), the ONNX
# Runtime DLLs (core + CUDA/shared providers, dropped next to the exe by ort's
# copy-dylibs), the model cards and the license files. The CUDA math libraries
# (cuDNN 9 / cuBLAS / cudart / cufft) are NOT bundled: the GPU build assumes a
# normal NVIDIA setup is installed and on the PATH (CUDA 12 + cuDNN 9). Windows
# finds DLLs next to the exe, so there is no wrapper to run — point your GUI
# straight at maia3-uci.exe.
param(
    [string]$Out = "dist/maia3-uci-gpu"
)
$ErrorActionPreference = "Stop"

$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$rel  = Join-Path $root "target/release"
$exe  = Join-Path $rel "maia3-uci.exe"
if (-not (Test-Path $exe)) {
    throw "build first: cargo build --release --features cuda,embed-weights"
}

if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
New-Item -ItemType Directory -Force -Path $Out | Out-Null

Write-Host "binary (weights embedded) + ONNX Runtime DLLs"
Copy-Item $exe $Out
# ort's copy-dylibs drops onnxruntime.dll and the provider DLLs next to the exe.
Get-ChildItem (Join-Path $rel "*.dll") | ForEach-Object { Copy-Item $_.FullName $Out }

Copy-Item (Join-Path $root "scripts/INSTALL.md") $Out
Copy-Item (Join-Path $root "LICENSE") $Out
Copy-Item (Join-Path $root "NOTICE") $Out
Copy-Item (Join-Path $root "README.md") $Out
$cards = if ($env:MODEL) { "models/MODEL_CARD-$($env:MODEL).md" } else { "models/MODEL_CARD-*.md" }
Get-ChildItem (Join-Path $root $cards) | ForEach-Object { Copy-Item $_.FullName $Out }

Write-Host ""
Write-Host "bundle ready: $Out"
"{0:N0} MB" -f ((Get-ChildItem -Recurse $Out | Measure-Object Length -Sum).Sum / 1MB)
