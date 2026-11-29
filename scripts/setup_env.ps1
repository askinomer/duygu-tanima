# Yeni .venv kurulumu (Windows PowerShell). CUDA için önce:
#   $env:TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu124"
param([string]$Py = "3.12")
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (-not (Test-Path .venv)) { py -$Py -m venv .venv }
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
if ($env:TORCH_INDEX_URL) { & $python -m pip install torch torchaudio --index-url $env:TORCH_INDEX_URL }
& $python -m pip install -r requirements-v2.txt
& $python -m pip check
& $python -m ser.doctor --config configs/v2/natural_en_de.yaml --freeze
