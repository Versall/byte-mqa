"""Create an isolated `Keuangan/ml/.venv` via `uv` that borrows `torch` (cu138) READ-ONLY
from another project's `venv` via a 1-line `_external_cu138.pth` bridge file.

Guarantees:
  - 0 files modified, installed, or upgraded in the other project's `venv`.
  - 0 GB extra disk & 0 seconds re-downloading PyTorch/CUDA `cu138`.
  - Exact matching Python base interpreter ABI (`uv venv --python <base_python>`).
  - Isolated `Keuangan/ml/.venv` packages take precedence on `sys.path`.

Usage:
    python ml/setup_isolated_venv.py --source-venv /path/to/other-project/.venv
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict

ML_DIR = Path(__file__).resolve().parent
PTH_FILENAME = "_external_cu138.pth"


def find_venv_python(venv_dir: Path) -> Path:
    candidates = [
        venv_dir / "bin" / "python",
        venv_dir / "bin" / "python3",
        venv_dir / "Scripts" / "python.exe",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Python executable tidak ditemukan di dalam venv '{venv_dir}'.")


def find_site_packages(venv_python: Path) -> Path:
    code = "import sysconfig; print(sysconfig.get_path('purelib'))"
    res = subprocess.run([str(venv_python), "-c", code], capture_output=True, text=True, check=True)
    return Path(res.stdout.strip()).resolve()


def inspect_source_venv(source_python: Path) -> Dict[str, str]:
    """Read-only probe of the external project's venv to locate its base Python ABI & torch site-packages."""
    probe = (
        "import json, sys, pathlib, torch; "
        "base_exe = getattr(sys, '_base_executable', sys.executable); "
        "torch_site = str(pathlib.Path(torch.__file__).resolve().parent.parent); "
        "print(json.dumps({"
        "'base_python': base_exe, "
        "'python_version': f'{sys.version_info.major}.{sys.version_info.minor}', "
        "'torch_version': torch.__version__, "
        "'cuda_version': str(torch.version.cuda), "
        "'torch_site_packages': torch_site"
        "}))"
    )
    res = subprocess.run([str(source_python), "-c", probe], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Gagal memeriksa `torch` di source venv ('{source_python}'):\n{res.stderr.strip()}"
        )
    return json.loads(res.stdout.strip())


def write_pth_bridge(target_site_packages: Path, source_site_packages: Path) -> Path:
    """Write a 1-line `.pth` file into target_venv so it borrows `torch` read-only from source_venv."""
    target_site_packages.mkdir(parents=True, exist_ok=True)
    pth_path = target_site_packages / PTH_FILENAME
    pth_path.write_text(str(source_site_packages.resolve()) + "\n", encoding="utf-8")
    return pth_path


def setup_isolated_venv(source_venv: Path, target_venv: Path = ML_DIR / ".venv") -> Path:
    src = source_venv.resolve()
    dst = target_venv.resolve()
    if src == dst:
        raise ValueError(f"--source-venv dan --target-venv tidak boleh sama ({src}).")

    src_python = find_venv_python(src)
    info = inspect_source_venv(src_python)
    print(
        f"[Bridge] Source venv (READ-ONLY): {src}\n"
        f"         Python {info['python_version']} | PyTorch {info['torch_version']} | CUDA {info['cuda_version']}\n"
        f"         Base Python: {info['base_python']}",
        flush=True,
    )

    if not dst.exists():
        print(f"[Bridge] Creating isolated venv at '{dst}' matching Python {info['python_version']} via uv...", flush=True)
        subprocess.run(["uv", "venv", str(dst), "--python", info["base_python"]], check=True)
    else:
        print(f"[Bridge] Reusing existing isolated venv at '{dst}'.", flush=True)

    dst_python = find_venv_python(dst)
    dst_site = find_site_packages(dst_python)
    pth_file = write_pth_bridge(dst_site, Path(info["torch_site_packages"]))
    print(f"[Bridge] Linked read-only cu138 site-packages via: {pth_file}", flush=True)

    print(f"[Bridge] Installing Keuangan companion deps ONLY into '{dst}' (source venv untouched)...", flush=True)
    subprocess.run(
        ["uv", "pip", "install", "--python", str(dst_python), "-e", f"{ML_DIR}[dev]"],
        check=True,
    )
    # Re-ensure .pth bridge remains intact after uv pip install
    write_pth_bridge(dst_site, Path(info["torch_site_packages"]))

    # Verify isolated venv imports BOTH local Keuangan/onnx AND borrowed torch cu138 cleanly
    verify_code = (
        "import torch, onnx, onnxruntime, keuangan_ml; "
        "print('[Bridge OK] torch:', torch.__version__, '| cuda:', torch.version.cuda, "
        "'| gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', "
        "'| torch_path:', torch.__file__)"
    )
    subprocess.run([str(dst_python), "-c", verify_code], check=True)
    # Record successful read-only venv bridge setup into ml/artifacts/PROCESS_LOG.md
    log_cmd = [
        str(dst_python),
        "-m",
        "keuangan_ml.process_logger",
        "--step",
        "venv_bridge_ready",
        "--summary",
        f"Isolated venv '{dst.name}' terhubung read-only ke '{src}' (PyTorch {info['torch_version']}, CUDA {info['cuda_version']})",
        "--output-dir",
        str(ML_DIR / "artifacts"),
    ]
    subprocess.run(log_cmd, check=False)
    return dst_python


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create isolated Keuangan/ml/.venv borrowing PyTorch cu138 read-only from another project's venv."
    )
    parser.add_argument(
        "--source-venv",
        type=str,
        default=os.environ.get("CU138_SOURCE_VENV") or os.environ.get("VIRTUAL_ENV") or "",
        help="Path to the other project's venv containing PyTorch cu138 (never modified)",
    )
    parser.add_argument(
        "--target-venv",
        type=str,
        default=str(ML_DIR / ".venv"),
        help="Destination isolated venv for Keuangan/ml (default: ml/.venv)",
    )
    args = parser.parse_args()
    if not args.source_venv:
        raise SystemExit(
            "ERROR: Berikan --source-venv /path/ke/project-lain/.venv (atau set CU138_SOURCE_VENV)."
        )
    setup_isolated_venv(Path(args.source_venv), Path(args.target_venv))


if __name__ == "__main__":
    main()
