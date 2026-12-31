"""Byte-Span Masking (ByT5-style) pretraining & Multi-Task BIO + Classification fine-tuning.

Optimized for dedicated NVIDIA CUDA (cu138) Remote PCs:
  - TF32 matmul & cuDNN acceleration
  - Automatic bfloat16 mixed precision (zero GradScaler overhead) with fp16 fallback
  - Periodic throughput (samples/sec) & peak VRAM logging
"""

from __future__ import annotations

import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from keuangan_ml.model.byte_mqa_encoder import KeuanganByteMQAEncoder
from keuangan_ml.schema import BYTE_OFFSET, MASK_ID, NUM_BIO_LABELS


def configure_cuda_backend(device: torch.device) -> Tuple[Optional[torch.dtype], bool]:
    """Configure TF32 & determine optimal AMP dtype (bf16 preferred on modern CUDA GPUs).

    Returns (amp_dtype, use_grad_scaler).
    """
    if device.type != "cuda":
        return None, False

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def create_byte_span_mask(
    byte_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_ratio: float = 0.20,
    min_span: int = 3,
    max_span: int = 12,
    rng: Optional[random.Random] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Replace random contiguous spans of 3..12 UTF-8 bytes with [MASK] for pretraining."""
    r = rng or random.Random()
    masked = byte_ids.clone()
    targets = torch.full_like(byte_ids, -100)
    bsz, seq_len = byte_ids.shape

    for b in range(bsz):
        valid_positions = [
            i for i in range(seq_len) if attention_mask[b, i].item() == 1 and byte_ids[b, i].item() >= BYTE_OFFSET
        ]
        if len(valid_positions) < min_span:
            continue
        target_mask_count = max(min_span, int(len(valid_positions) * mask_ratio))
        masked_count = 0
        attempts = 0
        while masked_count < target_mask_count and attempts < 40:
            attempts += 1
            start_pos = r.choice(valid_positions)
            span_len = r.randint(min_span, max_span)
            for pos in range(start_pos, min(seq_len, start_pos + span_len)):
                if attention_mask[b, pos].item() == 1 and byte_ids[b, pos].item() >= BYTE_OFFSET:
                    if targets[b, pos].item() == -100:
                        targets[b, pos] = byte_ids[b, pos]
                        masked[b, pos] = MASK_ID
                        masked_count += 1
    return masked, targets


class FocalCrossEntropyLoss(nn.Module):
    """Multi-class Focal Loss with ignore_index=-100 to boost rare BIO tags (DISCOUNT, TAX_ADMIN)."""

    def __init__(self, gamma: float = 1.5, ignore_index: int = -100, label_smoothing: float = 0.02) -> None:
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid_mask = targets != self.ignore_index
        if valid_mask.sum().item() == 0:
            return logits.sum() * 0.0
        ce = F.cross_entropy(
            logits,
            targets,
            ignore_index=self.ignore_index,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce.clamp(max=20.0))
        focal = ((1.0 - pt) ** self.gamma) * ce
        return focal[valid_mask].mean()


def compute_multitask_loss(
    bio_logits: torch.Tensor,
    doc_logits: torch.Tensor,
    cashflow_logits: torch.Tensor,
    category_logits: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    bio_criterion: Optional[nn.Module] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    crit_bio = bio_criterion or FocalCrossEntropyLoss(gamma=1.5)
    loss_bio = crit_bio(bio_logits.reshape(-1, NUM_BIO_LABELS), batch["bio_labels"].reshape(-1))
    loss_doc = F.cross_entropy(doc_logits, batch["doc_type_ids"])
    loss_cf = F.cross_entropy(cashflow_logits, batch["cashflow_type_ids"])
    loss_cat = F.cross_entropy(category_logits, batch["category_ids"], label_smoothing=0.05)

    total = 2.0 * loss_bio + 0.35 * loss_doc + 0.50 * loss_cf + 0.85 * loss_cat
    return total, {
        "loss_total": float(total.detach().item()),
        "loss_bio": float(loss_bio.detach().item()),
        "loss_doc": float(loss_doc.detach().item()),
        "loss_cf": float(loss_cf.detach().item()),
        "loss_cat": float(loss_cat.detach().item()),
    }


@dataclass
class TrainConfig:
    lr: float = 5e-4
    weight_decay: float = 0.02
    grad_clip: float = 1.0
    use_amp: bool = True
    log_every: int = 200
    seed: int = 42


def _autocast_ctx(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if device.type == "cuda" and amp_dtype is not None:
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return nullcontext()


def _vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    return 0.0


def train_mlm_epoch(
    model: KeuanganByteMQAEncoder,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: TrainConfig,
    max_steps: Optional[int] = None,
) -> float:
    """Run one epoch (or max_steps) of Byte-Span Masking pretraining."""
    model.train()
    rng = random.Random(cfg.seed)
    amp_dtype, use_scaler = configure_cuda_backend(device) if cfg.use_amp else (None, False)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    running_loss = 0.0
    steps = 0
    seen_samples = 0
    t0 = time.perf_counter()

    for batch in dataloader:
        if max_steps is not None and steps >= max_steps:
            break
        byte_ids = batch["byte_ids"].to(device, non_blocking=(device.type == "cuda"))
        coords = batch["coords"].to(device, non_blocking=(device.type == "cuda"))
        mask = batch["attention_mask"].to(device, non_blocking=(device.type == "cuda"))
        masked_ids, mlm_targets = create_byte_span_mask(byte_ids, mask, rng=rng)
        if (mlm_targets != -100).sum().item() == 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(device, amp_dtype):
            mlm_logits = model.forward_mlm(masked_ids, coords, mask)
            loss = F.cross_entropy(
                mlm_logits.reshape(-1, mlm_logits.size(-1)),
                mlm_targets.reshape(-1),
                ignore_index=-100,
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        running_loss += float(loss.detach().item())
        steps += 1
        seen_samples += int(byte_ids.size(0))

        if cfg.log_every > 0 and steps % cfg.log_every == 0:
            elapsed = max(1e-6, time.perf_counter() - t0)
            print(
                f"        [MLM step {steps}] loss={running_loss / steps:.4f} | "
                f"{seen_samples / elapsed:.1f} samples/s | vram={_vram_mb(device):.0f} MB",
                flush=True,
            )

    return running_loss / max(1, steps)


def train_multitask_epoch(
    model: KeuanganByteMQAEncoder,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: TrainConfig,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    max_steps: Optional[int] = None,
) -> Dict[str, float]:
    """Run one epoch (or max_steps) of Multi-Task BIO + Doc/Cashflow/Category fine-tuning."""
    model.train()
    bio_crit = FocalCrossEntropyLoss(gamma=1.5)
    amp_dtype, use_scaler = configure_cuda_backend(device) if cfg.use_amp else (None, False)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    sums = {"loss_total": 0.0, "loss_bio": 0.0, "loss_doc": 0.0, "loss_cf": 0.0, "loss_cat": 0.0}
    steps = 0
    seen_samples = 0
    t0 = time.perf_counter()

    for batch in dataloader:
        if max_steps is not None and steps >= max_steps:
            break
        non_blocking = device.type == "cuda"
        batch_dev = {k: v.to(device, non_blocking=non_blocking) for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)

        with _autocast_ctx(device, amp_dtype):
            bio_l, doc_l, cf_l, cat_l = model(
                batch_dev["byte_ids"], batch_dev["coords"], batch_dev["attention_mask"]
            )
            loss, metrics = compute_multitask_loss(bio_l, doc_l, cf_l, cat_l, batch_dev, bio_crit)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()
        for k, v in metrics.items():
            sums[k] += v
        steps += 1
        seen_samples += int(batch_dev["byte_ids"].size(0))

        if cfg.log_every > 0 and steps % cfg.log_every == 0:
            elapsed = max(1e-6, time.perf_counter() - t0)
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"        [FT step {steps}] loss={sums['loss_total'] / steps:.4f} "
                f"bio={sums['loss_bio'] / steps:.4f} cat={sums['loss_cat'] / steps:.4f} | "
                f"lr={cur_lr:.2e} | {seen_samples / elapsed:.1f} samples/s | vram={_vram_mb(device):.0f} MB",
                flush=True,
            )

    return {k: round(v / max(1, steps), 5) for k, v in sums.items()}
