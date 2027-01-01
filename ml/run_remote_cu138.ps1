# Turn-key Remote PC (Windows) runner:
# Creates an ISOLATED `ml\.venv` via `uv` and borrows `torch` (cu138) READ-ONLY
# from another project's `.venv` via `_external_cu138.pth` — zero pollution to that project!
# Keeps ALL temp dirs, pytest basetemp, and HuggingFace CORD caches strictly on this drive (never fills C:\)!
#
# First run:
#   .\run_remote_cu138.ps1 -SourceVenv E:\Robby\Diffusion-Model\.venv
# Subsequent runs (after ml\.venv is linked):
#   .\run_remote_cu138.ps1

param(
    [Alias("VenvPath")]
    [string]$SourceVenv = $env:CU138_SOURCE_VENV
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Keep ALL temporary files, ONNX scratch files, and HuggingFace caches on the project drive (e.g. E:\)
$DataCache = Join-Path $PSScriptRoot "data_cache"
$TmpDir = Join-Path $DataCache "tmp"
$HfCache = Join-Path $DataCache "hf_cache"
$PytestTmp = Join-Path $DataCache "pytest_tmp"
New-Item -ItemType Directory -Force -Path $TmpDir, $HfCache | Out-Null
$env:TEMP = $TmpDir
$env:TMP = $TmpDir
$env:TMPDIR = $TmpDir
$env:HF_HOME = $HfCache
$env:HF_DATASETS_CACHE = Join-Path $HfCache "datasets"

function Invoke-Checked {
    param([scriptblock]$Cmd, [string]$StepName)
    & $Cmd
    if ($LASTEXITCODE -ne 0) {
        throw "Step gagal ($StepName) dengan exit code $LASTEXITCODE."
    }
}

$LocalVenv = Join-Path $PSScriptRoot ".venv"
$LocalPython = Join-Path $LocalVenv "Scripts\python.exe"
$LocalPth = Join-Path $LocalVenv "Lib\site-packages\_external_cu138.pth"

if (-not [string]::IsNullOrWhiteSpace($SourceVenv)) {
    Write-Host "=== [1/4] Setting up isolated ml\.venv borrowing cu138 read-only from: $SourceVenv ==="
    Invoke-Checked -StepName "setup_isolated_venv" -Cmd {
        python setup_isolated_venv.py --source-venv $SourceVenv --target-venv $LocalVenv
    }
} elseif ((Test-Path $LocalPython) -and (Test-Path $LocalPth)) {
    Write-Host "=== [1/4] Reusing already-linked isolated venv: $LocalVenv ==="
} elseif (-not [string]::IsNullOrWhiteSpace($env:VIRTUAL_ENV)) {
    Write-Host "=== [1/4] Setting up isolated ml\.venv borrowing cu138 read-only from active venv: $env:VIRTUAL_ENV ==="
    Invoke-Checked -StepName "setup_isolated_venv" -Cmd {
        python setup_isolated_venv.py --source-venv $env:VIRTUAL_ENV --target-venv $LocalVenv
    }
} else {
    Write-Error @"
ml\.venv belum terhubung (_external_cu138.pth belum ada) dan -SourceVenv belum diberikan.
Jalankan sekali dengan menunjuk venv cu138 milik project lain (100% read-only):
  .\run_remote_cu138.ps1 -SourceVenv E:\path\ke\project-lain\.venv
"@
    exit 1
}

Write-Host "=== [2/4] Verifying GPU & running automated tests inside isolated ml\.venv (temp on project drive) ==="
Invoke-Checked -StepName "gpu_check" -Cmd {
    & $LocalPython -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
}
Invoke-Checked -StepName "pytest" -Cmd {
    & $LocalPython -m pytest tests -v --basetemp="$PytestTmp"
}
Remove-Item -Path $PytestTmp -Recurse -Force -ErrorAction SilentlyContinue
& $LocalPython -m keuangan_ml.process_logger --step pytest_passed --summary "Seluruh unit test pytest di Remote PC lulus" --output-dir artifacts

Write-Host "=== [3/4] Downloading Indonesian CORD-v2 OCR JSON annotations (cache: $HfCache) ==="
Invoke-Checked -StepName "download_cord" -Cmd {
    & $LocalPython download_cord.py --output-dir data_cache/cord
}

Write-Host "=== [4/4] Launching full Byte-MQA training (with --resume & Android asset deploy) ==="
New-Item -ItemType Directory -Force -Path "artifacts" | Out-Null
# PowerShell 5.1 converts ANY stderr warning piped via 2>&1 into a terminating error if ErrorActionPreference=Stop.
# Temporarily switch to Continue and check $LASTEXITCODE explicitly instead.
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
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
$trainExit = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($trainExit -ne 0) {
    throw "Step gagal (train_remote_gpu) dengan exit code $trainExit."
}
