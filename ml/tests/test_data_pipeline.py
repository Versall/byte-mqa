"""Automated tests for Fase 1: UTF-8 Byte-Level schema, CORD mapper, OCR noise, & Synthetic Generator."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from keuangan_ml.data.cord_mapper import map_cord_record
from keuangan_ml.data.synthetic_generator import (
    ReceiptByteDataset,
    collate_byte_batch,
    generate_digital_screenshot,
    generate_multimodal_dataset,
    generate_physical_receipt,
    generate_user_text_sample,
)
from keuangan_ml.schema import (
    BIO_ID2LABEL,
    BIO_LABELS,
    BYTE_OFFSET,
    CASHFLOW_TYPES,
    COUPLE_CATEGORIES,
    DOC_TYPES,
    NO_LAYOUT_COORD,
    NUM_BIO_LABELS,
    PAD_MULTIPLE,
    VOCAB_SIZE,
    ByteSpanToken,
    decode_byte_ids,
    encode_lines_to_bytes,
    encode_pure_user_text,
)


def test_schema_dimensions_and_utf8_roundtrip() -> None:
    assert VOCAB_SIZE == 264
    assert NUM_BIO_LABELS == 25
    assert len(BIO_LABELS) == 25
    assert len(DOC_TYPES) == 3
    assert len(CASHFLOW_TYPES) == 3
    assert len(COUPLE_CATEGORIES) == 12

    # Multi-byte UTF-8 + emoji + Indonesian text round-trip without any <UNK>
    text = "beli kopi ☕ 2 cup 36rb pakai qris kemarin — Rp36.000"
    enc = encode_pure_user_text(text)
    assert len(enc.byte_ids) % PAD_MULTIPLE == 0
    assert all(c == NO_LAYOUT_COORD for c in enc.coords)
    assert decode_byte_ids(enc.byte_ids) == text


def test_glued_tokens_preserve_byte_bio_boundaries() -> None:
    line = [
        ByteSpanToken("Rp", (10, 10, 30, 30), entity="O"),
        ByteSpanToken("36rb", (31, 10, 90, 30), entity="TOTAL", no_space_before=True),
    ]
    enc = encode_lines_to_bytes([line], doc_type="USER_TEXT", include_labels=True)
    assert decode_byte_ids(enc.byte_ids) == "Rp36rb"
    assert enc.bio_labels is not None
    # Index 0 is [CLS], 1..2 are 'R','p' -> O, 3 is '3' -> B-TOTAL, 4..6 are '6','r','b' -> I-TOTAL
    labels = [BIO_ID2LABEL[i] for i in enc.bio_labels[:7]]
    assert labels == ["O", "O", "O", "B-TOTAL", "I-TOTAL", "I-TOTAL", "I-TOTAL"]


def _assert_valid_bio_sequence(bio_labels: list[int], mask: list[int]) -> None:
    prev_lbl = "O"
    for lbl_id, m in zip(bio_labels, mask):
        if m == 0:
            assert lbl_id == -100
            continue
        lbl = BIO_ID2LABEL[lbl_id]
        if lbl.startswith("I-"):
            ent = lbl[2:]
            assert prev_lbl in (f"B-{ent}", f"I-{ent}"), f"Invalid BIO transition {prev_lbl} -> {lbl}"
        prev_lbl = lbl


def test_multimodal_synthetic_generator_and_ood_split() -> None:
    records = generate_multimodal_dataset(num_samples=90, seed=123, ood=False, noisy=True)
    assert len(records) == 90

    doc_seen = set()
    for rec in records:
        enc = rec.encoded
        assert len(enc.byte_ids) % PAD_MULTIPLE == 0
        assert len(enc.byte_ids) == len(enc.coords) == len(enc.attention_mask)
        assert enc.bio_labels is not None
        _assert_valid_bio_sequence(enc.bio_labels, enc.attention_mask)
        doc_seen.add(rec.doc_type)

        if rec.doc_type == "USER_TEXT":
            assert all(c == NO_LAYOUT_COORD for c in enc.coords)
        else:
            # At least some real OCR coordinates in 1..1000
            non_zero = [c for c in enc.coords if c != NO_LAYOUT_COORD]
            assert len(non_zero) > 10
            for c in non_zero:
                assert all(1 <= v <= 1000 for v in c)

    assert doc_seen == {"PHYSICAL_RECEIPT", "DIGITAL_SCREENSHOT", "USER_TEXT"}

    # Verify OOD split uses disjoint merchants
    id_merchants = {r.expected_merchant.upper() for r in records}
    ood_records = generate_multimodal_dataset(num_samples=30, seed=999, ood=True, noisy=True)
    ood_merchants = {r.expected_merchant.upper() for r in ood_records}
    assert id_merchants.isdisjoint(ood_merchants)


def test_cord_mapper_maps_items_and_ignores_cash_change_distractors() -> None:
    sample_cord = {
        "meta": {"image_size": {"width": 1000, "height": 1000}},
        "valid_line": [
            {
                "category": "menu.nm",
                "words": [
                    {"text": "KOPI", "quad": {"x1": 50, "y1": 100, "x2": 150, "y2": 100, "x3": 150, "y3": 130, "x4": 50, "y4": 130}},
                    {"text": "SUSU", "quad": {"x1": 160, "y1": 100, "x2": 260, "y2": 100, "x3": 260, "y3": 130, "x4": 160, "y4": 130}},
                ],
            },
            {
                "category": "menu.price",
                "words": [{"text": "18.000", "quad": {"x1": 750, "y1": 100, "x2": 900, "y2": 100, "x3": 900, "y3": 130, "x4": 750, "y4": 130}}],
            },
            {
                "category": "total.total_price",
                "words": [{"text": "18.000", "quad": {"x1": 750, "y1": 250, "x2": 900, "y2": 250, "x3": 900, "y3": 280, "x4": 750, "y4": 280}}],
            },
            {
                "category": "total.cashprice",
                "words": [{"text": "50.000", "quad": {"x1": 750, "y1": 300, "x2": 900, "y2": 300, "x3": 900, "y3": 330, "x4": 750, "y4": 330}}],
            },
            {
                "category": "total.changeprice",
                "words": [{"text": "32.000", "quad": {"x1": 750, "y1": 350, "x2": 900, "y2": 350, "x3": 900, "y3": 380, "x4": 750, "y4": 380}}],
            },
        ],
    }
    enc = map_cord_record(sample_cord)
    assert enc is not None
    assert enc.bio_labels is not None
    _assert_valid_bio_sequence(enc.bio_labels, enc.attention_mask)
    decoded = decode_byte_ids(enc.byte_ids)
    assert "KOPI SUSU 18.000" in decoded
    # Ensure cash (50.000) and change (32.000) bytes are tagged O, not TOTAL!
    bio_names = [BIO_ID2LABEL[i] for i in enc.bio_labels if i != -100]
    assert bio_names.count("B-TOTAL") == 1
    assert bio_names.count("B-ITEM_NAME") == 1
    assert bio_names.count("B-ITEM_TOTAL_PRICE") == 1


def test_dataset_collation_and_layout_dropout() -> None:
    recs = [
        generate_physical_receipt(random.Random(1)),
        generate_digital_screenshot(random.Random(2)),
        generate_user_text_sample(random.Random(3)),
    ]
    ds = ReceiptByteDataset([r.encoded for r in recs], layout_dropout=0.0)
    batch = collate_byte_batch([ds[0], ds[1], ds[2]])
    assert batch["byte_ids"].shape[0] == 3
    assert batch["byte_ids"].shape[1] % PAD_MULTIPLE == 0
    assert batch["coords"].shape == (3, batch["byte_ids"].shape[1], 6)
    assert batch["bio_labels"].shape == batch["byte_ids"].shape
