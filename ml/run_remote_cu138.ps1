# Turn-key Remote PC (Windows) runner:
# Creates an ISOLATED `ml\.venv` via `uv` and borrows `torch` (cu138) READ-ONLY
# from another project's `.venv` via `_external_cu138.pth` — zero pollution to that project!
#
# First run:
#   .\run_remote_cu138.ps1 -SourceVenv C:\path\to\other-project\.venv
# Subsequent runs (after ml\.venv is linked):
#   .\run_remote_cu138.ps1

param(
    [Alias("VenvPath")]
    [string]$SourceVenv = $env:CU138_SOURCE_VENV
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$LocalVenv = Join-Path $PSScriptRoot ".venv"
$LocalPython = Join-Path $LocalVenv "Scripts\python.exe"

if (-not [string]::IsNullOrWhiteSpace($SourceVenv)) {
    Write-Host "=== [1/4] Setting up isolated ml\.venv borrowing cu138 read-only from: $SourceVenv ==="
    python setup_isolated_venv.py --source-venv $SourceVenv --target-venv $LocalVenv
} elseif (Test-Path $LocalPython) {
    Write-Host "=== [1/4] Reusing already-linked isolated venv: $LocalVenv ==="
} elseif (-not [string]::IsNullOrWhiteSpace($env:VIRTUAL_ENV)) {
    Write-Host "=== [1/4] Setting up isolated ml\.venv borrowing cu138 read-only from active venv: $env:VIRTUAL_ENV ==="
    python setup_isolated_venv.py --source-venv $env:VIRTUAL_ENV --target-venv $LocalVenv
} else {
    Write-Error @"
ml\.venv belum dibuat dan -SourceVenv belum diberikan.
Jalankan sekali dengan menunjuk venv cu138 milik project lain (100% read-only):
  .\run_remote_cu138.ps1 -SourceVenv C:\path\ke\project-lain\.venv
"@
    exit 1
}

Write-Host "=== [2/4] Verifying GPU & running automated tests inside isolated ml\.venv ==="
& $LocalPython -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
& $LocalPython -m pytest tests -v

Write-Host "=== [3/4] Downloading Indonesian CORD-v2 OCR JSON annotations ==="
& $LocalPython download_cord.py --output-dir data_cache/cord

Write-Host "=== [4/4] Launching full Byte-MQA training (with --resume & Android asset deploy) ==="
New-Item -ItemType Directory -Force -Path "artifacts" | Out-Null
& $LocalPython -u train_remote_gpu.py `
  --samples 65000 `
  --val-samples 1500 `
  --ood-samples 600 `
  --pretrain-epochs 3 `
  --finetune-epochs 10 `
  --batch-size 32 `
  --num-workers 4 `
  --resume `
  --deploy-android-asset `
  --output-dir artifacts 2>&1 | Tee-Object -FilePath "artifacts\remote_train.log" -Append
