#!/usr/bin/env bash
set -euo pipefail

# Turn-key Remote PC (Linux/WSL) runner:
# Creates an ISOLATED `ml/.venv` via `uv` and borrows `torch` (cu138) READ-ONLY
# from another project's `.venv` via `_external_cu138.pth` — zero pollution to that project!
# Keeps ALL temp dirs, pytest basetemp, and HuggingFace CORD caches strictly inside `ml/data_cache/`.
#
# First run:
#   ./run_remote_cu138.sh --source-venv /path/to/other-project/.venv
# Subsequent runs (after ml/.venv is linked):
#   ./run_remote_cu138.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_CACHE="$SCRIPT_DIR/data_cache"
TMP_DIR="$DATA_CACHE/tmp"
HF_CACHE="$DATA_CACHE/hf_cache"
PYTEST_TMP="$DATA_CACHE/pytest_tmp"
mkdir -p "$TMP_DIR" "$HF_CACHE"
export TMPDIR="$TMP_DIR"
export TEMP="$TMP_DIR"
export TMP="$TMP_DIR"
export HF_HOME="$HF_CACHE"
export HF_DATASETS_CACHE="$HF_CACHE/datasets"

SOURCE_VENV="${CU138_SOURCE_VENV:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-venv|--venv)
      SOURCE_VENV="${2:-}"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: ./run_remote_cu138.sh [--source-venv /path/to/other-project/.venv]"
      exit 1
      ;;
  esac
done

LOCAL_VENV="$SCRIPT_DIR/.venv"
LOCAL_PYTHON="$LOCAL_VENV/bin/python"
HAS_PTH="$(find "$LOCAL_VENV" -name "_external_cu138.pth" 2>/dev/null | head -n 1 || true)"

if [[ -n "$SOURCE_VENV" ]]; then
  echo "=== [1/4] Setting up isolated ml/.venv borrowing cu138 read-only from: $SOURCE_VENV ==="
  python3 setup_isolated_venv.py --source-venv "$SOURCE_VENV" --target-venv "$LOCAL_VENV"
elif [[ -x "$LOCAL_PYTHON" && -n "$HAS_PTH" ]]; then
  echo "=== [1/4] Reusing already-linked isolated venv: $LOCAL_VENV ==="
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
  echo "=== [1/4] Setting up isolated ml/.venv borrowing cu138 read-only from active venv: $VIRTUAL_ENV ==="
  python3 setup_isolated_venv.py --source-venv "$VIRTUAL_ENV" --target-venv "$LOCAL_VENV"
else
  echo "ERROR: ml/.venv belum terhubung (_external_cu138.pth belum ada) dan --source-venv belum diberikan."
  echo "Jalankan sekali dengan menunjuk venv cu138 milik project lain (100% read-only):"
  echo "  ./run_remote_cu138.sh --source-venv /path/ke/project-lain/.venv"
  exit 1
fi

echo "=== [2/4] Verifying GPU & running automated tests inside isolated ml/.venv ==="
"$LOCAL_PYTHON" -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
"$LOCAL_PYTHON" -m pytest tests -v --basetemp="$PYTEST_TMP"
rm -rf "$PYTEST_TMP"
"$LOCAL_PYTHON" -m keuangan_ml.process_logger --step pytest_passed --summary "Seluruh unit test pytest di Remote PC lulus" --output-dir artifacts

echo "=== [3/4] Downloading Indonesian CORD-v2 OCR JSON annotations (cache: $HF_CACHE) ==="
"$LOCAL_PYTHON" download_cord.py --output-dir data_cache/cord

echo "=== [4/4] Launching full Byte-MQA training (with --resume & Android asset deploy) ==="
mkdir -p artifacts
"$LOCAL_PYTHON" -u train_remote_gpu.py \
  --samples 65000 \
  --val-samples 1500 \
  --ood-samples 600 \
  --pretrain-epochs 3 \
  --finetune-epochs 10 \
  --batch-size 32 \
  --num-workers 4 \
  --resume \
  --deploy-android-asset \
  --output-dir artifacts 2>&1 | tee -a artifacts/remote_train.log
