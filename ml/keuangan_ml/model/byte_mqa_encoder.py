"""KeuanganByteMQAEncoder: UTF-8 Byte-Level 8-Layer Bidirectional Block-Compressed Full-MQA Encoder.

Key architectural properties:
  - Input: Raw UTF-8 bytes (vocab=264, 0% OOD, 0 KB external tokenizer) + 2D Spatial Box (0=[NO_LAYOUT], 1..1000=OCR).
  - Stage 1A: Local Byte Conv-SwiGLU + pure-MatMul 4x overlapping patch compression (L -> L/4) + U-Net byte skip.
  - Stage 1B: 8 layers of Bidirectional Block-Compressed Full Attention + MQA (1 shared K/V head, 6 Q heads, 1D RoPE)
              with DeepSeek-style overlapping token-block compression (l=8, s=4 -> L/16) and parallel Gated Depthwise Conv1D.
              No KV Cache (non-causal) and no sparse top-k selection (100% dense ARM NEON / XNNPACK friendly).
  - Stage 1C: Pure-MatMul 4x upsampling + byte skip -> 25 byte-level BIO tags; Masked Attentive Pooling -> doc/cashflow/category.
  - ONNX Runtime Mobile INT8 safe: all heavy projections are nn.Linear (MatMul) quantized to QInt8 (< 14 MB),
    while tiny depthwise convs (~85 KB total) stay FP32 to avoid unsupported ConvInteger ops on CPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from keuangan_ml.schema import (
    CASHFLOW_TYPES,
    COUPLE_CATEGORIES,
    DOC_TYPES,
    NUM_BIO_LABELS,
    VOCAB_SIZE,
)


@dataclass
class KeuanganByteMQAConfig:
    vocab_size: int = VOCAB_SIZE  # 264
    d_byte: int = 192
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    d_head: int = 64
    d_kv_latent: int = 128
    ffn_dim: int = 640  # Tuned so 8-layer ONNX INT8 model lands cleanly at ~13.1 MB (< 14 MB budget)
    coord_vocab: int = 1001  # 0=[NO_LAYOUT], 1..1000=normalized OCR coordinates
    d_coord_each: int = 24  # 6 * 24 = 144 -> Linear(144, d_byte)
    num_bio_labels: int = NUM_BIO_LABELS  # 25
    num_doc_types: int = len(DOC_TYPES)  # 3
    num_cashflow_types: int = len(CASHFLOW_TYPES)  # 3
    num_categories: int = len(COUPLE_CATEGORIES)  # 12
    dropout: float = 0.05


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class LocalByteConvSwiGLU(nn.Module):
    """Lightweight byte-resolution local morphology block (Depthwise Conv1D + SwiGLU)."""

    def __init__(self, dim: int, kernel_size: int = 5, hidden_dim: int = 320) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.dw_conv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=True
        )
        self.w_up_gate = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, mask_f: torch.Tensor) -> torch.Tensor:
        u = self.norm(x)
        u = self.dw_conv(u.transpose(1, 2)).transpose(1, 2)
        g1, g2 = self.w_up_gate(u).chunk(2, dim=-1)
        out = self.w_down(F.silu(g1) * g2)
        return (x + out) * mask_f


class OverlappingBlockCompress4x(nn.Module):
    """Pure-MatMul 4x overlapping block compressor (block l=8, stride s=4, pad=2).

    Mathematically identical to Conv1d(C_in, C_out, kernel_size=8, stride=4, padding=2)
    when input length T is divisible by 4, while exporting cleanly as MatMul for INT8 quantization.
    """

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.c_in = c_in
        self.proj = nn.Linear(8 * c_in, c_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C_in] where T % 4 == 0
        bsz = x.shape[0]
        x_pad = F.pad(x, (0, 0, 2, 2))  # [B, T + 4, C_in]
        w_left = x_pad[:, :-4, :].reshape(bsz, -1, 4 * self.c_in)
        w_right = x_pad[:, 4:, :].reshape(bsz, -1, 4 * self.c_in)
        windows = torch.cat([w_left, w_right], dim=-1)  # [B, T/4, 8*C_in]
        return self.proj(windows)


def apply_rope_1d(
    x: torch.Tensor,
    inv_freq: torch.Tensor,
    stride: float = 1.0,
    offset: float = 0.0,
) -> torch.Tensor:
    """ONNX-safe 1D Rotary Position Embedding using real float32 ops (no view_as_complex)."""
    seq_len = x.shape[2]
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32) * stride + offset
    angles = pos.unsqueeze(-1) * inv_freq.unsqueeze(0)  # [seq_len, d_head/2]
    cos = torch.cos(angles).unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, d_head/2]
    sin = torch.sin(angles).unsqueeze(0).unsqueeze(0)
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class BidirectionalCompressedMQABlock(nn.Module):
    """DeepSeek-inspired Block-Compressed Full Bidirectional MQA + Parallel Gated Local Conv1D + SwiGLU."""

    def __init__(self, cfg: KeuanganByteMQAConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.d_model = cfg.d_model
        self.scale = 1.0 / math.sqrt(cfg.d_head)

        self.norm1 = RMSNorm(cfg.d_model)
        # Multi-head Queries
        self.w_q = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_head, bias=False)

        # DeepSeek-style Low-Rank Overlapping Block Compressor (phi_KV) + MQA (1 shared K/V head)
        self.w_kv_down = nn.Linear(cfg.d_model, cfg.d_kv_latent, bias=False)
        self.kv_block_compress = OverlappingBlockCompress4x(cfg.d_kv_latent, cfg.d_kv_latent)
        self.kv_norm = RMSNorm(cfg.d_kv_latent)
        self.w_k = nn.Linear(cfg.d_kv_latent, cfg.d_head, bias=False)  # 1 shared head (MQA)
        self.w_v = nn.Linear(cfg.d_kv_latent, cfg.d_head, bias=False)  # 1 shared head (MQA)

        # Parallel fine-grained local detail branch (replaces sparse sliding window without dynamic indexing)
        self.local_dwconv = nn.Conv1d(
            cfg.d_model, cfg.d_model, kernel_size=7, padding=3, groups=cfg.d_model, bias=True
        )
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # SwiGLU Feed-Forward Network
        self.norm2 = RMSNorm(cfg.d_model)
        self.w_up_gate = nn.Linear(cfg.d_model, cfg.ffn_dim * 2, bias=False)
        self.w_down = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, cfg.d_head, 2, dtype=torch.float32) / cfg.d_head))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        h: torch.Tensor,
        seq_mask_f: torch.Tensor,
        cmp_mask_f: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h.shape
        u = self.norm1(h) * seq_mask_f.unsqueeze(-1)

        # Multi-head Queries at full backbone length L_seq (with 1D RoPE)
        q = self.w_q(u).reshape(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        q = apply_rope_1d(q, self.inv_freq, stride=1.0, offset=0.0)

        # DeepSeek-style Block Compression (L_seq -> L_cmp = L_seq / 4) -> Single shared K/V head (MQA)
        c_in = F.silu(self.w_kv_down(u)) * seq_mask_f.unsqueeze(-1)
        c_kv = self.kv_norm(self.kv_block_compress(c_in))
        k = self.w_k(c_kv).unsqueeze(1)  # [B, 1, L_cmp, d_head]
        k = apply_rope_1d(k, self.inv_freq, stride=4.0, offset=1.5)
        v = self.w_v(c_kv).unsqueeze(1)  # [B, 1, L_cmp, d_head]

        # 100% Dense Full Bidirectional Attention (non-causal, non-sparse, zero KV cache)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, L_seq, L_cmp]
        mask_bias = (1.0 - cmp_mask_f).unsqueeze(1).unsqueeze(2) * (-1e4)
        attn = torch.softmax(scores + mask_bias, dim=-1)
        global_out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)

        # Parallel Gated Local Context Conv1D
        local_feat = self.local_dwconv(u.transpose(1, 2)).transpose(1, 2)
        gate = torch.sigmoid(self.w_gate(u))
        h = h + self.w_o(global_out + gate * local_feat)

        # SwiGLU FFN
        z = self.norm2(h)
        g1, g2 = self.w_up_gate(z).chunk(2, dim=-1)
        h = h + self.w_down(F.silu(g1) * g2)
        return h * seq_mask_f.unsqueeze(-1)


class KeuanganByteMQAEncoder(nn.Module):
    """Unified UTF-8 Byte-Level Multi-Task Encoder for Receipts, Digital Screenshots, & User Text."""

    def __init__(self, cfg: KeuanganByteMQAConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or KeuanganByteMQAConfig()
        c = self.cfg

        # Embeddings (micro footprint)
        self.byte_emb = nn.Embedding(c.vocab_size, c.d_byte)
        self.coord_embs = nn.ModuleList([nn.Embedding(c.coord_vocab, c.d_coord_each) for _ in range(6)])
        self.coord_proj = nn.Linear(6 * c.d_coord_each, c.d_byte, bias=False)
        self.emb_norm = RMSNorm(c.d_byte)

        # Stage 1A: Local Byte Encoder + 4x Overlapping Patch Downsampler
        self.byte_enc1 = LocalByteConvSwiGLU(c.d_byte, kernel_size=5, hidden_dim=320)
        self.byte_enc2 = LocalByteConvSwiGLU(c.d_byte, kernel_size=5, hidden_dim=320)
        self.patch_down = OverlappingBlockCompress4x(c.d_byte, c.d_model)
        self.patch_norm = RMSNorm(c.d_model)

        # Stage 1B: 8-Layer Bidirectional Block-Compressed Full-MQA Backbone
        self.layers = nn.ModuleList([BidirectionalCompressedMQABlock(c) for _ in range(c.n_layers)])
        self.backbone_norm = RMSNorm(c.d_model)

        # Stage 1C: Pure-MatMul 4x Byte Decompressor + Residual Skip + Head A (25 BIO tags)
        self.patch_up = nn.Linear(c.d_model, 4 * c.d_byte, bias=False)
        self.byte_dec = LocalByteConvSwiGLU(c.d_byte, kernel_size=5, hidden_dim=320)
        self.bio_head = nn.Linear(c.d_byte, c.num_bio_labels)

        # Masked Attentive Pooling -> Head B (doc_type, cashflow_type) & Head C (12 couple categories)
        self.pool_attn = nn.Linear(c.d_model, 1)
        self.doc_head = nn.Linear(c.d_model, c.num_doc_types)
        self.cashflow_head = nn.Linear(c.d_model, c.num_cashflow_types)
        self.category_head = nn.Linear(c.d_model, c.num_categories)

        # Optional Pretraining Head (Byte-Span Masking MLM; excluded from ONNX inference graph)
        self.mlm_head = nn.Linear(c.d_byte, c.vocab_size)

    def _encode_features(
        self,
        byte_ids: torch.Tensor,
        coords: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, byte_len = byte_ids.shape
        mask_f = attention_mask.to(torch.float32)
        mask_3d = mask_f.unsqueeze(-1)

        # Byte + 2D Spatial Box embeddings
        b_feat = self.byte_emb(byte_ids)
        c_parts = [self.coord_embs[i](coords[:, :, i]) for i in range(6)]
        c_feat = self.coord_proj(torch.cat(c_parts, dim=-1))
        x_byte = self.emb_norm(b_feat + c_feat) * mask_3d

        # Stage 1A: Local Byte Encoder + save skip connection + 4x Downsample (L -> L/4)
        x_byte = self.byte_enc1(x_byte, mask_3d)
        x_byte = self.byte_enc2(x_byte, mask_3d)
        byte_skip = x_byte

        h = self.patch_norm(self.patch_down(x_byte))  # [B, L/4, d_model]
        seq_mask_f = mask_f.reshape(bsz, -1, 4).amax(dim=-1)  # [B, L/4]
        cmp_mask_f = seq_mask_f.reshape(bsz, -1, 4).amax(dim=-1)  # [B, L/16]
        h = h * seq_mask_f.unsqueeze(-1)

        # Stage 1B: 8-Layer Bidirectional Compressed Full-Attention + MQA
        for layer in self.layers:
            h = layer(h, seq_mask_f, cmp_mask_f)
        h = self.backbone_norm(h) * seq_mask_f.unsqueeze(-1)

        # Stage 1C: 4x Upsample back to byte resolution + U-Net residual skip
        up_byte = self.patch_up(h).reshape(bsz, byte_len, self.cfg.d_byte)
        byte_repr = self.byte_dec((up_byte + byte_skip) * mask_3d, mask_3d)

        # Masked Attentive Pooling over backbone latent tokens
        pool_scores = self.pool_attn(h).squeeze(-1) + (1.0 - seq_mask_f) * (-1e4)
        pool_weights = torch.softmax(pool_scores, dim=-1).unsqueeze(-1)
        pooled = torch.sum(h * pool_weights, dim=1)  # [B, d_model]
        return byte_repr, pooled, mask_f

    def forward(
        self,
        byte_ids: torch.Tensor,
        coords: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Production forward pass (exported cleanly to ONNX Opset 17)."""
        byte_repr, pooled, _ = self._encode_features(byte_ids, coords, attention_mask)
        bio_logits = self.bio_head(byte_repr)  # [B, L, 25]
        doc_logits = self.doc_head(pooled)  # [B, 3]
        cashflow_logits = self.cashflow_head(pooled)  # [B, 3]
        category_logits = self.category_head(pooled)  # [B, 12]
        return bio_logits, doc_logits, cashflow_logits, category_logits

    def forward_mlm(
        self,
        byte_ids: torch.Tensor,
        coords: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Byte-Span Masking pretraining forward pass (predicting original byte IDs)."""
        byte_repr, _, _ = self._encode_features(byte_ids, coords, attention_mask)
        return self.mlm_head(byte_repr)  # [B, L, 264]

    def count_parameters(self, include_mlm: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if not include_mlm:
            total -= sum(p.numel() for p in self.mlm_head.parameters())
        return total
