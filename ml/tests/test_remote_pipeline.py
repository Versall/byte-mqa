"""Automated tests for uv pyproject.toml (cu138) and Remote PC GPU training + --resume checkpoint recovery."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_toml_uv_cu138_configuration() -> None:
    pyproject_path = ML_ROOT / "pyproject.toml"
    assert pyproject_path.exists()
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    # setuptools strictly forbids readme pointing outside pyproject.toml directory (e.g. "../README.md")
    readme = str(data["project"].get("readme", ""))
    assert ".." not in readme

    extras = data["project"]["optional-dependencies"]
    assert "cpu" in extras
    assert "cu138" in extras
    assert "dev" in extras

    # Ensure torch is NOT in base dependencies so `uv pip install -e ".[dev]"` preserves pre-installed cu138 torch
    base_deps = [d.lower() for d in data["project"]["dependencies"]]
    assert not any(d.startswith("torch") for d in base_deps)
    assert any(d.startswith("onnxscript") for d in base_deps)

    indexes = {idx["name"]: idx["url"] for idx in data["tool"]["uv"]["index"]}
    assert indexes["pytorch-cu138"] == "https://download.pytorch.org/whl/cu138"
    assert indexes["pytorch-cpu"] == "https://download.pytorch.org/whl/cpu"

    for runner_name in ("run_remote_cu138.sh", "run_remote_cu138.ps1"):
        txt = (ML_ROOT / runner_name).read_text(encoding="utf-8")
        assert "setup_isolated_venv.py" in txt
        assert "uv sync" not in txt


def test_cross_project_pth_bridge_is_readonly_on_source_venv(tmp_path: Path) -> None:
    sys.path.insert(0, str(ML_ROOT))
    from setup_isolated_venv import PTH_FILENAME, write_pth_bridge

    source_site = tmp_path / "other_project_venv" / "site-packages"
    target_site = tmp_path / "keuangan_venv" / "site-packages"
    source_site.mkdir(parents=True)
    marker = source_site / "torch_marker.txt"
    marker.write_text("cu138", encoding="utf-8")
    before_source_files = sorted(p.name for p in source_site.iterdir())

    pth = write_pth_bridge(target_site, source_site)
    assert pth.name == PTH_FILENAME
    assert pth.read_text(encoding="utf-8").strip() == str(source_site.resolve())

    # Guarantee source project's venv was NOT modified at all
    after_source_files = sorted(p.name for p in source_site.iterdir())
    assert after_source_files == before_source_files
    assert marker.read_text(encoding="utf-8") == "cu138"


def test_remote_train_quick_smoke_and_resume_checkpoint(tmp_path: Path) -> None:
    script = ML_ROOT / "train_remote_gpu.py"
    out_dir = tmp_path / "remote_artifacts"

    # Run 1: Fresh quick-smoke run
    res1 = subprocess.run(
        [sys.executable, str(script), "--quick-smoke", "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res1.returncode == 0, f"Initial run failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}"

    onnx_int8 = out_dir / "keuangan_byte_mqa_int8.onnx"
    latest_ckpt = out_dir / "latest_checkpoint.pt"
    best_ckpt = out_dir / "keuangan_byte_mqa_best.pt"
    log_jsonl = out_dir / "train_log.jsonl"
    eval_json = out_dir / "evaluation_report.json"

    assert onnx_int8.exists()
    assert (onnx_int8.stat().st_size / (1024 * 1024)) < 14.0
    assert latest_ckpt.exists()
    assert best_ckpt.exists()
    assert log_jsonl.exists()
    assert eval_json.exists()

    lines = [json.loads(line) for line in log_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(row["stage"] == "pretrain" for row in lines)
    assert any(row["stage"] == "finetune" for row in lines)

    # Verify automated append-only success logging (process_history.jsonl & PROCESS_LOG.md)
    proc_jsonl = out_dir / "process_history.jsonl"
    proc_md = out_dir / "PROCESS_LOG.md"
    assert proc_jsonl.exists()
    assert proc_md.exists()
    proc_events = [json.loads(line) for line in proc_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    recorded_steps = {ev["step"] for ev in proc_events}
    assert {"dataset_prepared", "pretrain_epoch_done", "finetune_epoch_done", "final_eval_done", "onnx_int8_exported"} <= recorded_steps
    assert all(ev["status"] == "SUCCESS" for ev in proc_events)
    assert "BERHASIL" in proc_md.read_text(encoding="utf-8")

    # Run 2: Resume from saved checkpoint (should detect completed pretrain & finetune cleanly)
    res2 = subprocess.run(
        [sys.executable, str(script), "--quick-smoke", "--resume", "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, f"Resume run failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"
    assert "Resuming from checkpoint" in res2.stdout
    assert "Pretraining already completed in resumed checkpoint." in res2.stdout
    assert "Fine-tuning already completed in resumed checkpoint." in res2.stdout
