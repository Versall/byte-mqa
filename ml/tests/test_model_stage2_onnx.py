"""End-to-end automated tests for Fase 2: KeuanganByteMQAEncoder, Smoke-Training, ONNX INT8 (<14MB), & Stage 2."""

from __future__ import annotations

import datetime
import random
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from keuangan_ml.data.synthetic_generator import (
    ReceiptByteDataset,
    collate_byte_batch,
    generate_multimodal_dataset,
)
from keuangan_ml.export_onnx import export_and_quantize_onnx
from keuangan_ml.model.byte_mqa_encoder import KeuanganByteMQAConfig, KeuanganByteMQAEncoder
from keuangan_ml.schema import (
    BIO_LABEL2ID,
    DOC_TYPE2ID,
    CASHFLOW_TYPE2ID,
    CATEGORY2ID,
    ByteSpanToken,
    encode_lines_to_bytes,
)
from keuangan_ml.stage2.validator_formatter import (
    MerchantRule,
    build_transaction_draft,
    format_draft_for_google_sheets,
    parse_idr_amount,
    resolve_indonesian_date,
)
from keuangan_ml.training.trainer import TrainConfig, train_mlm_epoch, train_multitask_epoch


def test_model_variable_sequence_lengths_and_param_budget() -> None:
    torch.manual_seed(42)
    model = KeuanganByteMQAEncoder(KeuanganByteMQAConfig())
    model.eval()

    params = model.count_parameters(include_mlm=False)
    assert 9_000_000 <= params <= 15_000_000, f"Unexpected param count: {params}"

    for seq_len in (64, 256, 512, 1024):
        byte_ids = torch.randint(8, 120, (2, seq_len), dtype=torch.long)
        coords = torch.randint(0, 1001, (2, seq_len, 6), dtype=torch.long)
        mask = torch.ones((2, seq_len), dtype=torch.long)
        with torch.no_grad():
            bio_l, doc_l, cf_l, cat_l = model(byte_ids, coords, mask)
        assert bio_l.shape == (2, seq_len, 25)
        assert doc_l.shape == (2, 3)
        assert cf_l.shape == (2, 3)
        assert cat_l.shape == (2, 12)
        assert torch.isfinite(bio_l).all()


def test_smoke_training_mlm_and_multitask_convergence() -> None:
    torch.manual_seed(7)
    # Use a compact 2-layer config for fast CPU convergence smoke test
    cfg = KeuanganByteMQAConfig(n_layers=2, d_model=192, n_heads=3, d_head=64, d_kv_latent=64, ffn_dim=256, d_byte=96)
    model = KeuanganByteMQAEncoder(cfg)
    device = torch.device("cpu")

    recs = generate_multimodal_dataset(num_samples=8, seed=11, noisy=False)
    ds = ReceiptByteDataset([r.encoded for r in recs], layout_dropout=0.0)
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_byte_batch)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    tcfg = TrainConfig(lr=3e-3, use_amp=False)

    # 1. Byte-Span Masking pretraining step runs cleanly without NaN
    mlm_loss = train_mlm_epoch(model, loader, opt, device, tcfg, max_steps=2)
    assert np.isfinite(mlm_loss) and mlm_loss > 0.0

    # 2. Multi-task fine-tuning loss decreases monotonically over 12 epochs on mini-batch
    losses = []
    for _ in range(12):
        m = train_multitask_epoch(model, loader, opt, device, tcfg)
        assert np.isfinite(m["loss_total"])
        losses.append(m["loss_total"])
    assert losses[-1] < losses[0] * 0.65, f"Expected loss drop, got {losses[0]:.3f} -> {losses[-1]:.3f}"


def test_real_onnx_opset17_int8_export_size_under_14mb_and_runtime(tmp_path: Path) -> None:
    torch.manual_seed(42)
    # Full production 8-layer architecture!
    model = KeuanganByteMQAEncoder(KeuanganByteMQAConfig())
    report = export_and_quantize_onnx(model, output_dir=tmp_path, max_int8_mb=14.0)

    print("ONNX Export Report:", report)
    assert report["within_size_budget"], f"INT8 model too big: {report['int8_size_mb']} MB >= 14.0 MB"
    assert report["int8_size_mb"] < 14.0
    assert all(sim > 0.97 for sim in report["cosine_similarities"]), f"Low INT8 parity: {report['cosine_similarities']}"

    # Test variable length dynamic inference in ONNX Runtime (L=128 bytes -> pure user text coords=0)
    sess = ort.InferenceSession(report["int8_path"], providers=["CPUExecutionProvider"])
    out = sess.run(
        None,
        {
            "byte_ids": np.random.randint(8, 120, size=(1, 128), dtype=np.int64),
            "coords": np.zeros((1, 128, 6), dtype=np.int64),
            "attention_mask": np.ones((1, 128), dtype=np.int64),
        },
    )
    assert out[0].shape == (1, 128, 25)
    assert out[1].shape == (1, 3)
    assert out[2].shape == (1, 3)
    assert out[3].shape == (1, 12)


def test_stage2_colloquial_idr_dates_math_validation_and_sheets_formatting() -> None:
    # Colloquial & OCR IDR parser
    assert parse_idr_amount("36rb", is_ocr=False) == 36000
    assert parse_idr_amount("1.5jt", is_ocr=False) == 1500000
    assert parse_idr_amount("1,5 juta", is_ocr=False) == 1500000
    assert parse_idr_amount("45k", is_ocr=False) == 45000
    assert parse_idr_amount("Rp 15.5O0,-", is_ocr=True) == 15500
    assert parse_idr_amount("25,000.00", is_ocr=True) == 25000

    # Formal & relative Indonesian date resolver
    ref = datetime.date(2026, 12, 31)
    assert resolve_indonesian_date("kemarin", ref) == ("2026-12-30", False)
    assert resolve_indonesian_date("2 hari lalu", ref) == ("2026-12-29", False)
    assert resolve_indonesian_date("31 Des 2026", ref) == ("2026-12-31", False)
    assert resolve_indonesian_date("15/08/26", ref) == ("2026-08-15", False)
    assert resolve_indonesian_date(None, ref) == ("2026-12-31", True)

    # Full Stage 2 TransactionDraft with glued token Rp36rb, Couple Merchant Memory, & Duplicate Warning
    line = [
        ByteSpanToken("beli", (0, 0, 0, 0), entity="O"),
        ByteSpanToken("kopi kenangan", (0, 0, 0, 0), entity="MERCHANT"),
        ByteSpanToken("2 cup", (0, 0, 0, 0), entity="ITEM_QTY"),
        ByteSpanToken("Rp", (0, 0, 0, 0), entity="O"),
        ByteSpanToken("36rb", (0, 0, 0, 0), entity="TOTAL", no_space_before=True),
        ByteSpanToken("qris", (0, 0, 0, 0), entity="PAYMENT_METHOD"),
        ByteSpanToken("kemarin", (0, 0, 0, 0), entity="DATE"),
    ]
    enc = encode_lines_to_bytes([line], doc_type="USER_TEXT", include_labels=True)
    assert enc.bio_labels is not None
    pred_ids = [0 if x == -100 else x for x in enc.bio_labels]
    probs = [0.97] * len(pred_ids)

    doc_probs = [0.01, 0.01, 0.98]
    cf_probs = [0.99, 0.005, 0.005]
    cat_probs = [0.0] * 12
    cat_probs[CATEGORY2ID["MAKAN_JAJAN"]] = 0.96

    draft = build_transaction_draft(
        byte_ids=enc.byte_ids,
        bio_pred_ids=pred_ids,
        bio_probs=probs,
        ocr_confs=enc.ocr_confs,
        coords=enc.coords,
        attention_mask=enc.attention_mask,
        doc_type_probs=doc_probs,
        cashflow_probs=cf_probs,
        category_probs=cat_probs,
        merchant_rules=[MerchantRule("kopi kenangan", "Kopi Kenangan", "MAKAN_JAJAN")],
        existing_fingerprints=["2026-12-30|36000|kopikenangan"],
        reference_date=ref,
    )
    assert draft["doc_type"] == "USER_TEXT"
    assert draft["merchant"]["normalized"] == "Kopi Kenangan"
    assert draft["merchant"]["matched_from_memory"] is True
    assert draft["tanggal"]["value"] == "2026-12-30"
    assert draft["summary_amounts"]["total_akhir"]["value"] == 36000
    assert any(w["code"] == "POSSIBLE_DUPLICATE" for w in draft["validation_warnings"])

    tx_row, item_rows = format_draft_for_google_sheets(draft, recorded_by="Suami", notes="Ngopi sore")
    assert len(tx_row) == 18
    assert tx_row[11] == 36000
    assert tx_row[13] == "TEXT_INPUT"
