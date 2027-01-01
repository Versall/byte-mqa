"""Dedicated Remote PC NVIDIA CUDA (cu138) Training, Resume, OOD Eval, & ONNX INT8 Pipeline.

Usage on Remote PC (cu138) with uv:
    cd ml
    uv sync --extra cu138 --extra dev
    uv run python download_cord.py --output-dir data_cache/cord
    uv run python -u train_remote_gpu.py --resume --deploy-android-asset

Usage for local CPU quick smoke test:
    python ml/train_remote_gpu.py --quick-smoke --output-dir ml/artifacts
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
sys.path.insert(0, str(ML_DIR))

from keuangan_ml.data.cord_mapper import load_cord_directory
from keuangan_ml.data.synthetic_generator import (
    ReceiptByteDataset,
    collate_byte_batch,
    generate_multimodal_dataset,
)
from keuangan_ml.export_onnx import export_and_quantize_onnx
from keuangan_ml.model.byte_mqa_encoder import KeuanganByteMQAConfig, KeuanganByteMQAEncoder
from keuangan_ml.process_logger import log_process_success
from keuangan_ml.schema import EncodedByteSample
from keuangan_ml.training.evaluate import evaluate_records
from keuangan_ml.training.trainer import (
    TrainConfig,
    configure_cuda_backend,
    train_mlm_epoch,
    train_multitask_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & export KeuanganByteMQAEncoder on Remote PC CUDA (cu138)")
    parser.add_argument("--samples", type=int, default=65000, help="Number of synthetic training samples")
    parser.add_argument("--val-samples", type=int, default=1500, help="Number of in-distribution validation samples")
    parser.add_argument("--ood-samples", type=int, default=600, help="Number of strictly disjoint OOD test samples")
    parser.add_argument("--cord-dir", type=str, default=str(ML_DIR / "data_cache" / "cord"), help="Path to CORD JSON dir")
    parser.add_argument("--auto-download-cord", action="store_true", help="Auto-download CORD-v2 if cord-dir is empty")
    parser.add_argument("--cord-oversample", type=int, default=5, help="Oversampling factor for real CORD receipts")
    parser.add_argument("--pretrain-epochs", type=int, default=3, help="Byte-Span Masking pretraining epochs")
    parser.add_argument("--finetune-epochs", type=int, default=10, help="Multi-Task BIO + Classification epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers on CUDA")
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak AdamW learning rate")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA for faster training")
    parser.add_argument("--resume", action="store_true", help="Resume from latest_checkpoint.pt if present")
    parser.add_argument("--deploy-android-asset", action="store_true", help="Copy trained INT8 ONNX & metadata to android-app/assets")
    parser.add_argument("--output-dir", type=str, default=str(ML_DIR / "artifacts"), help="Output artifacts directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick-smoke", action="store_true", help="Fast local CPU smoke run")
    return parser.parse_args()


def _unwrap_model(model: torch.nn.Module) -> KeuanganByteMQAEncoder:
    return getattr(model, "_orig_mod", model)  # type: ignore[return-value]


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _atomic_torch_save(payload: Dict[str, Any], target_path: Path) -> None:
    """Write checkpoint atomically (tmp -> os.replace) so interrupted writes never corrupt checkpoints."""
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, _ = configure_cuda_backend(device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl = out_dir / "train_log.jsonl"
    latest_ckpt_path = out_dir / "latest_checkpoint.pt"
    best_ckpt_path = out_dir / "keuangan_byte_mqa_best.pt"

    if args.quick_smoke:
        args.samples = 24
        args.val_samples = 9
        args.ood_samples = 6
        args.pretrain_epochs = 1
        args.finetune_epochs = 1
        args.batch_size = 4
        args.num_workers = 0

    gpu_info = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"[KeuanganByteMQA Remote] Device={device} ({gpu_info}) | "
        f"CUDA={torch.version.cuda} | AMP={amp_dtype} | QuickSmoke={args.quick_smoke}",
        flush=True,
    )
    t_start = time.perf_counter()

    # 1. Dataset preparation (65k synthetic + optional real CORD receipts + OOD test set)
    print(f"[1/5] Generating {args.samples} train, {args.val_samples} val, {args.ood_samples} OOD samples...", flush=True)
    train_recs = generate_multimodal_dataset(num_samples=args.samples, seed=args.seed, ood=False, noisy=True)
    val_recs = generate_multimodal_dataset(num_samples=args.val_samples, seed=args.seed + 101, ood=False, noisy=True)
    ood_recs = generate_multimodal_dataset(num_samples=args.ood_samples, seed=args.seed + 999, ood=True, noisy=True)

    train_encoded: List[EncodedByteSample] = [r.encoded for r in train_recs]

    cord_count = 0
    cord_dir = Path(args.cord_dir) if args.cord_dir else None
    if cord_dir is not None:
        if args.auto_download_cord and (not cord_dir.exists() or not any(cord_dir.glob("*.json"))):
            from download_cord import download_cord_json
            download_cord_json(cord_dir)
        if cord_dir.exists():
            cord_samples = load_cord_directory(cord_dir)
            cord_count = len(cord_samples)
            if cord_count > 0:
                print(f"      Loaded {cord_count} real CORD receipts (oversample x{args.cord_oversample}).", flush=True)
                for _ in range(max(1, args.cord_oversample)):
                    train_encoded.extend(cord_samples)

    train_ds = ReceiptByteDataset(train_encoded, layout_dropout=0.15, seed=args.seed)
    effective_workers = args.num_workers if device.type == "cuda" else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_byte_batch,
        num_workers=effective_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(effective_workers > 0),
    )
    log_process_success(
        step="dataset_prepared",
        summary=(
            f"Siap {len(train_encoded)} sampel latih ({args.samples} sintetis + {cord_count}x{args.cord_oversample} CORD), "
            f"{args.val_samples} val, {args.ood_samples} OOD"
        ),
        details={
            "train_total": len(train_encoded),
            "synthetic_train": args.samples,
            "cord_loaded": cord_count,
            "val_samples": args.val_samples,
            "ood_samples": args.ood_samples,
        },
        output_dir=out_dir,
    )

    # 2. Build 8-layer KeuanganByteMQAEncoder (+ optional torch.compile on CUDA)
    cfg = KeuanganByteMQAConfig()
    base_model = KeuanganByteMQAEncoder(cfg).to(device)
    model: torch.nn.Module = base_model
    if args.compile and device.type == "cuda" and hasattr(torch, "compile"):
        print("      Compiling model with torch.compile()...", flush=True)
        model = torch.compile(base_model)  # type: ignore[assignment]

    print(
        f"[2/5] Initialized KeuanganByteMQAEncoder ({base_model.count_parameters():,} inference params, {cfg.n_layers} layers)",
        flush=True,
    )

    tcfg = TrainConfig(
        lr=args.lr,
        use_amp=(device.type == "cuda"),
        log_every=(1 if args.quick_smoke else 200),
        seed=args.seed,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=tcfg.weight_decay)

    max_smoke_steps = 2 if args.quick_smoke else None
    total_ft_steps = max(1, (max_smoke_steps or len(train_loader)) * max(1, args.finetune_epochs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_ft_steps, eta_min=1e-5)

    start_pretrain_ep = 1
    start_finetune_ep = 1
    best_score = -1.0
    pretrain_history: List[Dict[str, Any]] = []
    finetune_history: List[Dict[str, Any]] = []

    if args.resume and latest_ckpt_path.exists():
        print(f"      Resuming from checkpoint: {latest_ckpt_path}", flush=True)
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        _unwrap_model(model).load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_pretrain_ep = int(ckpt.get("next_pretrain_epoch", 1))
        start_finetune_ep = int(ckpt.get("next_finetune_epoch", 1))
        best_score = float(ckpt.get("best_score", -1.0))
        pretrain_history = list(ckpt.get("pretrain_history", []))
        finetune_history = list(ckpt.get("finetune_history", []))
        print(
            f"      Resumed state: next_pretrain_ep={start_pretrain_ep}, "
            f"next_finetune_ep={start_finetune_ep}, best_score={best_score:.4f}",
            flush=True,
        )

    def save_latest_checkpoint(next_pre_ep: int, next_ft_ep: int) -> None:
        _atomic_torch_save(
            {
                "config": cfg.__dict__,
                "model_state_dict": _unwrap_model(model).state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "next_pretrain_epoch": next_pre_ep,
                "next_finetune_epoch": next_ft_ep,
                "best_score": best_score,
                "pretrain_history": pretrain_history,
                "finetune_history": finetune_history,
            },
            latest_ckpt_path,
        )

    # 3. Byte-Span Masking Pretraining
    if start_pretrain_ep <= args.pretrain_epochs:
        print(f"[3/5] Byte-Span Masking Pretraining (epochs {start_pretrain_ep}..{args.pretrain_epochs})...", flush=True)
        for ep in range(start_pretrain_ep, args.pretrain_epochs + 1):
            mlm_loss = train_mlm_epoch(model, train_loader, optimizer, device, tcfg, max_steps=max_smoke_steps)  # type: ignore[arg-type]
            entry = {"stage": "pretrain", "epoch": ep, "mlm_loss": round(mlm_loss, 5)}
            pretrain_history.append(entry)
            _append_jsonl(log_jsonl, entry)
            save_latest_checkpoint(next_pre_ep=ep + 1, next_ft_ep=start_finetune_ep)
            log_process_success(
                step="pretrain_epoch_done",
                summary=f"Pretrain Epoch {ep}/{args.pretrain_epochs} selesai (mlm_loss={mlm_loss:.4f})",
                details=entry,
                output_dir=out_dir,
            )
            print(f"      Pretrain Epoch {ep}/{args.pretrain_epochs} - mlm_loss={mlm_loss:.4f}", flush=True)
    else:
        print("[3/5] Pretraining already completed in resumed checkpoint.", flush=True)

    # 4. Multi-Task Fine-Tuning with Per-Epoch Validation & Best Checkpoint Tracking
    if start_finetune_ep <= args.finetune_epochs:
        print(f"[4/5] Multi-Task Fine-Tuning (epochs {start_finetune_ep}..{args.finetune_epochs})...", flush=True)
        for ep in range(start_finetune_ep, args.finetune_epochs + 1):
            metrics = train_multitask_epoch(
                model, train_loader, optimizer, device, tcfg, scheduler=scheduler, max_steps=max_smoke_steps  # type: ignore[arg-type]
            )
            eval_sub = evaluate_records(_unwrap_model(model), list(val_recs[:300]) + list(ood_recs[:150]), device=device)
            overall = eval_sub.get("OVERALL", {})
            ood_m = eval_sub.get("OOD_UNSEEN", {})
            score = float(overall.get("entity_f1", 0.0)) + float(overall.get("total_exact_match", 0.0))

            entry = {
                "stage": "finetune",
                "epoch": ep,
                **metrics,
                "val_entity_f1": overall.get("entity_f1", 0.0),
                "val_total_em": overall.get("total_exact_match", 0.0),
                "val_cat_acc": overall.get("category_top1_acc", 0.0),
                "ood_entity_f1": ood_m.get("entity_f1", 0.0),
                "ood_total_em": ood_m.get("total_exact_match", 0.0),
            }
            finetune_history.append(entry)
            _append_jsonl(log_jsonl, entry)

            if score >= best_score:
                best_score = score
                _atomic_torch_save(
                    {"config": cfg.__dict__, "state_dict": _unwrap_model(model).state_dict()},
                    best_ckpt_path,
                )
                log_process_success(
                    step="best_checkpoint_saved",
                    summary=f"Best checkpoint diperbarui pada Fine-Tune Epoch {ep} (score={best_score:.4f})",
                    details={"epoch": ep, "best_score": round(best_score, 4)},
                    output_dir=out_dir,
                )

            save_latest_checkpoint(next_pre_ep=args.pretrain_epochs + 1, next_ft_ep=ep + 1)
            log_process_success(
                step="finetune_epoch_done",
                summary=(
                    f"Fine-Tune Epoch {ep}/{args.finetune_epochs} selesai "
                    f"(loss={metrics['loss_total']:.4f}, val_f1={entry['val_entity_f1']:.4f}, "
                    f"val_tot_em={entry['val_total_em']:.4f}, ood_f1={entry['ood_entity_f1']:.4f})"
                ),
                details=entry,
                output_dir=out_dir,
            )
            print(
                f"      Finetune Epoch {ep}/{args.finetune_epochs} - "
                f"loss={metrics['loss_total']:.4f} | val_f1={entry['val_entity_f1']:.4f} "
                f"val_tot_em={entry['val_total_em']:.4f} | ood_f1={entry['ood_entity_f1']:.4f} "
                f"(best={best_score:.4f})",
                flush=True,
            )
    else:
        print("[4/5] Fine-tuning already completed in resumed checkpoint.", flush=True)

    # Reload best checkpoint before final full evaluation & ONNX INT8 export
    final_model = _unwrap_model(model)
    if best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        final_model.load_state_dict(best_ckpt["state_dict"])
        print(f"[5/5] Loaded best checkpoint ({best_ckpt_path}) for final eval & ONNX INT8 export...", flush=True)
    else:
        _atomic_torch_save({"config": cfg.__dict__, "state_dict": final_model.state_dict()}, best_ckpt_path)

    eval_report = evaluate_records(final_model, list(val_recs) + list(ood_recs), device=device)
    ov = eval_report.get("OVERALL", {})
    ood_r = eval_report.get("OOD_UNSEEN", {})
    log_process_success(
        step="final_eval_done",
        summary=(
            f"Evaluasi penuh selesai: overall_f1={ov.get('entity_f1', 0.0):.4f}, "
            f"total_em={ov.get('total_exact_match', 0.0):.4f}, ood_f1={ood_r.get('entity_f1', 0.0):.4f}"
        ),
        details=eval_report,
        output_dir=out_dir,
    )

    onnx_report = export_and_quantize_onnx(final_model, output_dir=out_dir, max_int8_mb=14.0)
    log_process_success(
        step="onnx_int8_exported",
        summary=(
            f"Model ONNX INT8 diekspor ({onnx_report['int8_size_mb']} MB, "
            f"latency_512B={onnx_report['cpu_latency_ms'].get('L_512_ms')} ms)"
        ),
        details=onnx_report,
        output_dir=out_dir,
    )

    if args.deploy_android_asset:
        android_assets = REPO_ROOT / "android-app" / "app" / "src" / "main" / "assets"
        android_assets.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_report["int8_path"], android_assets / "keuangan_byte_mqa_int8.onnx")
        shutil.copy2(onnx_report["metadata_path"], android_assets / "label_metadata.json")
        log_process_success(
            step="android_asset_deployed",
            summary=f"Model INT8 ({onnx_report['int8_size_mb']} MB) & metadata disalin ke {android_assets}",
            output_dir=out_dir,
        )
        print(f"      Deployed INT8 model & metadata to {android_assets}", flush=True)

    full_report = {
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "device": f"{device} ({gpu_info})",
        "cuda_version": torch.version.cuda,
        "cord_samples_loaded": cord_count,
        "pretrain_history": pretrain_history,
        "finetune_history": finetune_history,
        "evaluation": eval_report,
        "onnx_export": onnx_report,
    }
    report_path = out_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== REMOTE TRAINING & EXPORT DONE ===", flush=True)
    print(f"INT8 ONNX Model : {onnx_report['int8_path']} ({onnx_report['int8_size_mb']} MB)", flush=True)
    print(f"Label Metadata  : {onnx_report['metadata_path']}", flush=True)
    print(f"CPU Latency     : {onnx_report['cpu_latency_ms']}", flush=True)
    print(f"Eval Report     : {report_path}", flush=True)


if __name__ == "__main__":
    main()
