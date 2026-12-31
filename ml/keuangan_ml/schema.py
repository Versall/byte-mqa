"""UTF-8 Byte-Level vocabulary, 25 BIO labels, classification schemas, and padding utilities.

Guaranteed 1-to-1 parity between Python training/export and Android Kotlin inference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# UTF-8 Raw Byte Vocabulary (VOCAB_SIZE = 264 -> 0 KB external BPE tokenizer)
# ---------------------------------------------------------------------------
PAD_ID = 0
CLS_ID = 1
SEP_ID = 2
LINE_ID = 3
MASK_ID = 4
RESERVED_5 = 5
RESERVED_6 = 6
RESERVED_7 = 7
BYTE_OFFSET = 8
VOCAB_SIZE = 264  # 8 control tokens + 256 raw UTF-8 bytes (0x00..0xFF)

MAX_BYTES = 2048
PAD_MULTIPLE = 16  # Required for exact L -> L/4 -> L/16 -> L shapes in ONNX
NO_LAYOUT_COORD = (0, 0, 0, 0, 0, 0)

# ---------------------------------------------------------------------------
# 25 BIO Labels (O + 12 Entity Types x 2)
# ---------------------------------------------------------------------------
ENTITY_TYPES: Tuple[str, ...] = (
    "MERCHANT",
    "DATE",
    "TIME",
    "ITEM_NAME",
    "ITEM_QTY",
    "ITEM_UNIT_PRICE",
    "ITEM_TOTAL_PRICE",
    "SUBTOTAL",
    "DISCOUNT",
    "TAX_ADMIN",
    "TOTAL",
    "PAYMENT_METHOD",
)

BIO_LABELS: Tuple[str, ...] = ("O",) + tuple(
    f"{prefix}-{etype}" for etype in ENTITY_TYPES for prefix in ("B", "I")
)
NUM_BIO_LABELS = len(BIO_LABELS)  # 25
BIO_LABEL2ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(BIO_LABELS)}
BIO_ID2LABEL: Dict[int, str] = {idx: lbl for idx, lbl in enumerate(BIO_LABELS)}

# ---------------------------------------------------------------------------
# Classification Heads
# ---------------------------------------------------------------------------
DOC_TYPES: Tuple[str, ...] = (
    "PHYSICAL_RECEIPT",
    "DIGITAL_SCREENSHOT",
    "USER_TEXT",
)
DOC_TYPE2ID: Dict[str, int] = {v: i for i, v in enumerate(DOC_TYPES)}

CASHFLOW_TYPES: Tuple[str, ...] = (
    "EXPENSE",
    "INCOME",
    "TRANSFER_TOPUP",
)
CASHFLOW_TYPE2ID: Dict[str, int] = {v: i for i, v in enumerate(CASHFLOW_TYPES)}

COUPLE_CATEGORIES: Tuple[str, ...] = (
    "MAKAN_JAJAN",
    "BELANJA_DAPUR",
    "RUMAH_TAGIHAN",
    "TRANSPORTASI",
    "KESEHATAN_PERAWATAN",
    "HIBURAN_KENCAN",
    "BELANJA_PRIBADI",
    "KELUARGA_SOSIAL",
    "BIAYA_ADMIN",
    "PEMASUKAN_GAJI",
    "PEMASUKAN_LAIN",
    "TRANSFER_INTERNAL",
)
CATEGORY2ID: Dict[str, int] = {v: i for i, v in enumerate(COUPLE_CATEGORIES)}


@dataclass
class ByteSpanToken:
    """Single word/span with text, normalized 2D layout box, OCR confidence, and entity type."""

    text: str
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1) in 0..1000; all 0 = [NO_LAYOUT]
    entity: str = "O"  # "O" or one of ENTITY_TYPES
    ocr_conf: float = 1.0
    is_continuation: bool = False  # True if same entity continues from previous token
    no_space_before: bool = False  # True to glue directly to previous span (e.g. Rp36rb / ROTI18.500)


@dataclass
class EncodedByteSample:
    """Model-ready UTF-8 byte sequence padded to a multiple of 16."""

    byte_ids: List[int]
    coords: List[Tuple[int, int, int, int, int, int]]
    ocr_confs: List[float]
    attention_mask: List[int]
    bio_labels: Optional[List[int]] = None
    doc_type_id: Optional[int] = None
    cashflow_type_id: Optional[int] = None
    category_id: Optional[int] = None
    raw_text: str = ""


def clamp_coord(val: int, allow_zero: bool = False) -> int:
    lo = 0 if allow_zero else 1
    return max(lo, min(1000, int(val)))


def box_to_6d(bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int, int, int]:
    """Convert (x0, y0, x1, y1) into (x0, y0, x1, y1, width, height) in 0..1000."""
    x0, y0, x1, y1 = bbox
    if x0 == 0 and y0 == 0 and x1 == 0 and y1 == 0:
        return NO_LAYOUT_COORD
    x0 = clamp_coord(x0, allow_zero=False)
    y0 = clamp_coord(y0, allow_zero=False)
    x1 = clamp_coord(max(x0, x1), allow_zero=False)
    y1 = clamp_coord(max(y0, y1), allow_zero=False)
    w = clamp_coord(max(1, x1 - x0), allow_zero=False)
    h = clamp_coord(max(1, y1 - y0), allow_zero=False)
    return (x0, y0, x1, y1, w, h)


def pad_length_to_multiple(length: int, multiple: int = PAD_MULTIPLE, max_len: int = MAX_BYTES) -> int:
    length = min(max(length, multiple), max_len)
    rem = length % multiple
    if rem == 0:
        return length
    padded = length + (multiple - rem)
    return min(padded, max_len)


def encode_lines_to_bytes(
    lines: Sequence[Sequence[ByteSpanToken]],
    doc_type: Optional[str] = None,
    cashflow_type: Optional[str] = None,
    category: Optional[str] = None,
    max_len: int = MAX_BYTES,
    include_labels: bool = True,
    pad_to_len: Optional[int] = None,
) -> EncodedByteSample:
    """Encode spatially ordered lines of spans into UTF-8 byte tensors matching Kotlin 1-to-1.

    Format:
      [CLS] <line 0 bytes with spaces> [LINE] <line 1 bytes ...> [SEP] [PAD...]
    """
    byte_ids: List[int] = [CLS_ID]
    coords: List[Tuple[int, int, int, int, int, int]] = [NO_LAYOUT_COORD]
    ocr_confs: List[float] = [1.0]
    bio_labels: List[int] = [BIO_LABEL2ID["O"]]
    raw_chunks: List[str] = []

    space_byte = BYTE_OFFSET + ord(" ")

    for line_idx, line in enumerate(lines):
        if line_idx > 0:
            if len(byte_ids) >= max_len - 1:
                break
            byte_ids.append(LINE_ID)
            coords.append(NO_LAYOUT_COORD)
            ocr_confs.append(1.0)
            bio_labels.append(BIO_LABEL2ID["O"])
            raw_chunks.append("\n")

        prev_entity = "O"
        for tok_idx, tok in enumerate(line):
            if not tok.text:
                continue

            # Insert single space between words on the same line unless glued intentionally
            if (
                tok_idx > 0
                and not tok.no_space_before
                and not tok.text.startswith(" ")
                and raw_chunks
                and not raw_chunks[-1].endswith((" ", "\n"))
            ):
                if len(byte_ids) >= max_len - 1:
                    break
                # If both previous and current token share an entity continuation, space inherits I-ENTITY
                if tok.entity != "O" and tok.is_continuation and prev_entity == tok.entity:
                    space_tag = BIO_LABEL2ID[f"I-{tok.entity}"]
                else:
                    space_tag = BIO_LABEL2ID["O"]
                byte_ids.append(space_byte)
                coords.append(box_to_6d(tok.bbox))
                ocr_confs.append(float(tok.ocr_conf))
                bio_labels.append(space_tag)
                raw_chunks.append(" ")

            encoded_bytes = tok.text.encode("utf-8")
            c6 = box_to_6d(tok.bbox)
            conf = float(max(0.0, min(1.0, tok.ocr_conf)))

            for b_idx, b in enumerate(encoded_bytes):
                if len(byte_ids) >= max_len - 1:
                    break
                byte_ids.append(BYTE_OFFSET + b)
                coords.append(c6)
                ocr_confs.append(conf)
                if tok.entity == "O":
                    bio_labels.append(BIO_LABEL2ID["O"])
                elif b_idx == 0 and not tok.is_continuation:
                    bio_labels.append(BIO_LABEL2ID[f"B-{tok.entity}"])
                else:
                    bio_labels.append(BIO_LABEL2ID[f"I-{tok.entity}"])

            raw_chunks.append(tok.text)
            prev_entity = tok.entity

    if len(byte_ids) < max_len:
        byte_ids.append(SEP_ID)
        coords.append(NO_LAYOUT_COORD)
        ocr_confs.append(1.0)
        bio_labels.append(BIO_LABEL2ID["O"])

    valid_len = len(byte_ids)
    target_len = pad_to_len if pad_to_len is not None else pad_length_to_multiple(valid_len, PAD_MULTIPLE, max_len)
    if target_len % PAD_MULTIPLE != 0:
        target_len = pad_length_to_multiple(target_len, PAD_MULTIPLE, max_len)
    target_len = min(target_len, max_len)

    byte_ids = byte_ids[:target_len]
    coords = coords[:target_len]
    ocr_confs = ocr_confs[:target_len]
    bio_labels = bio_labels[:target_len]
    valid_len = len(byte_ids)

    pad_needed = target_len - valid_len
    attention_mask = [1] * valid_len + [0] * pad_needed
    if pad_needed > 0:
        byte_ids.extend([PAD_ID] * pad_needed)
        coords.extend([NO_LAYOUT_COORD] * pad_needed)
        ocr_confs.extend([0.0] * pad_needed)
        bio_labels.extend([-100] * pad_needed)  # Ignore index for PyTorch CrossEntropyLoss

    return EncodedByteSample(
        byte_ids=byte_ids,
        coords=coords,
        ocr_confs=ocr_confs,
        attention_mask=attention_mask,
        bio_labels=bio_labels if include_labels else None,
        doc_type_id=DOC_TYPE2ID[doc_type] if doc_type is not None else None,
        cashflow_type_id=CASHFLOW_TYPE2ID[cashflow_type] if cashflow_type is not None else None,
        category_id=CATEGORY2ID[category] if category is not None else None,
        raw_text="".join(raw_chunks),
    )


def encode_pure_user_text(
    text: str,
    max_len: int = MAX_BYTES,
    pad_to_len: Optional[int] = None,
) -> EncodedByteSample:
    """Encode raw direct user text (bypassing OCR) with neutral [NO_LAYOUT] coords = 0."""
    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines: List[List[ByteSpanToken]] = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        lines.append([ByteSpanToken(text=stripped, bbox=(0, 0, 0, 0), entity="O", ocr_conf=1.0)])
    if not lines:
        lines = [[ByteSpanToken(text="", bbox=(0, 0, 0, 0), entity="O", ocr_conf=1.0)]]
    return encode_lines_to_bytes(
        lines,
        doc_type="USER_TEXT",
        include_labels=False,
        max_len=max_len,
        pad_to_len=pad_to_len,
    )


def decode_byte_ids(byte_ids: Sequence[int]) -> str:
    """Decode model byte_ids back into a UTF-8 string (preserving newlines for LINE_ID)."""
    out_bytes = bytearray()
    for tid in byte_ids:
        if tid == PAD_ID or tid == SEP_ID:
            break
        if tid == CLS_ID or tid == MASK_ID or (5 <= tid <= 7):
            continue
        if tid == LINE_ID:
            out_bytes.append(ord("\n"))
        elif BYTE_OFFSET <= tid < VOCAB_SIZE:
            out_bytes.append(tid - BYTE_OFFSET)
    return out_bytes.decode("utf-8", errors="replace")


def export_label_metadata(output_path: str | Path) -> Path:
    """Export canonical vocabulary & label mappings consumed identically by Python and Android."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema_version": "1.0.0",
        "vocab": {
            "vocab_size": VOCAB_SIZE,
            "pad_id": PAD_ID,
            "cls_id": CLS_ID,
            "sep_id": SEP_ID,
            "line_id": LINE_ID,
            "mask_id": MASK_ID,
            "byte_offset": BYTE_OFFSET,
            "max_bytes": MAX_BYTES,
            "pad_multiple": PAD_MULTIPLE,
        },
        "bio_labels": list(BIO_LABELS),
        "doc_types": list(DOC_TYPES),
        "cashflow_types": list(CASHFLOW_TYPES),
        "couple_categories": list(COUPLE_CATEGORIES),
    }
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
