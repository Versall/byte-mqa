"""CORD (Consolidated Receipt Dataset) mapper to Byte-Level 25 BIO labels & 12 Couple Categories.

Supports both HuggingFace `naver-clova-ix/cord-v2` JSON payloads and Kaggle CORD JSON files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from keuangan_ml.schema import ByteSpanToken, EncodedByteSample, clamp_coord, encode_lines_to_bytes

# Map CORD fine-grained categories to our canonical 12 entity types (+ O distractors)
CORD_CATEGORY_MAP: Dict[str, str] = {
    "menu.nm": "ITEM_NAME",
    "menu.sub_nm": "ITEM_NAME",
    "menu.cnt": "ITEM_QTY",
    "menu.sub_cnt": "ITEM_QTY",
    "menu.unitprice": "ITEM_UNIT_PRICE",
    "menu.sub_unitprice": "ITEM_UNIT_PRICE",
    "menu.price": "ITEM_TOTAL_PRICE",
    "menu.sub_price": "ITEM_TOTAL_PRICE",
    "menu.discountprice": "DISCOUNT",
    "sub_total.subtotal_price": "SUBTOTAL",
    "sub_total.discount_price": "DISCOUNT",
    "sub_total.tax_price": "TAX_ADMIN",
    "sub_total.service_price": "TAX_ADMIN",
    "sub_total.othersvc_price": "TAX_ADMIN",
    "total.total_price": "TOTAL",
    # Crucial distractors -> strictly O so model never mistakes cash/change for TOTAL!
    "total.cashprice": "O",
    "total.changeprice": "O",
    "total.creditcardprice": "O",
    "total.emoneyprice": "O",
    "total.menutype_cnt": "O",
    "total.menuqty_cnt": "O",
    "menu.num": "O",
    "menu.vatyn": "O",
    "sub_total.etc": "O",
    "total.total_etc": "O",
    "void_menu.nm": "O",
    "void_menu.price": "O",
}

GROCERY_KEYWORDS = (
    "indomaret",
    "alfamart",
    "superindo",
    "beras",
    "minyak",
    "telur",
    "sabun",
    "deterjen",
    "shampoo",
    "tisu",
    "galon",
    "gula",
    "garam",
)
HEALTH_KEYWORDS = ("apotek", "kimia farma", "guardian", "watson", "vitamin", "paracetamol", "obat", "masker")
TRANSPORT_KEYWORDS = ("pertamina", "shell", "bensin", "pertalite", "pertamax", "parkir", "tol")


def infer_couple_category_from_text(full_text: str) -> str:
    """Heuristically map Indonesian CORD receipts to one of our 12 couple categories."""
    low = full_text.lower()
    if any(k in low for k in HEALTH_KEYWORDS):
        return "KESEHATAN_PERAWATAN"
    if any(k in low for k in TRANSPORT_KEYWORDS):
        return "TRANSPORTASI"
    if any(k in low for k in GROCERY_KEYWORDS):
        return "BELANJA_DAPUR"
    return "MAKAN_JAJAN"


def _quad_to_norm_bbox(quad: Dict[str, Any], img_w: float, img_h: float) -> Tuple[int, int, int, int]:
    xs = [float(quad.get(f"x{i}", 0)) for i in (1, 2, 3, 4)]
    ys = [float(quad.get(f"y{i}", 0)) for i in (1, 2, 3, 4)]
    w = max(1.0, img_w)
    h = max(1.0, img_h)
    x0 = clamp_coord(int(round(min(xs) / w * 1000.0)), allow_zero=False)
    y0 = clamp_coord(int(round(min(ys) / h * 1000.0)), allow_zero=False)
    x1 = clamp_coord(int(round(max(xs) / w * 1000.0)), allow_zero=False)
    y1 = clamp_coord(int(round(max(ys) / h * 1000.0)), allow_zero=False)
    return (x0, y0, max(x0, x1), max(y0, y1))


def cluster_words_into_spatial_lines(words: Sequence[ByteSpanToken]) -> List[List[ByteSpanToken]]:
    """Sort words spatially top-to-bottom and group Y-aligned words left-to-right."""
    if not words:
        return []
    sorted_words = sorted(words, key=lambda t: ((t.bbox[1] + t.bbox[3]) / 2.0, t.bbox[0]))
    lines: List[List[ByteSpanToken]] = []
    line_y_centers: List[float] = []
    line_heights: List[float] = []

    for tok in sorted_words:
        yc = (tok.bbox[1] + tok.bbox[3]) / 2.0
        h = max(8.0, float(tok.bbox[3] - tok.bbox[1]))
        placed = False
        for i in range(len(lines) - 1, -1, -1):
            tol = max(10.0, 0.45 * max(h, line_heights[i]))
            if abs(yc - line_y_centers[i]) <= tol:
                lines[i].append(tok)
                n = len(lines[i])
                line_y_centers[i] = (line_y_centers[i] * (n - 1) + yc) / n
                line_heights[i] = (line_heights[i] * (n - 1) + h) / n
                placed = True
                break
        if not placed:
            lines.append([tok])
            line_y_centers.append(yc)
            line_heights.append(h)

    ordered: List[List[ByteSpanToken]] = []
    for line in lines:
        line.sort(key=lambda t: t.bbox[0])
        # Fix is_continuation flags inside each spatially sorted line
        fixed_line: List[ByteSpanToken] = []
        prev_ent = "O"
        for tok in line:
            is_cont = tok.entity != "O" and tok.entity == prev_ent and tok.is_continuation
            fixed_line.append(
                ByteSpanToken(
                    text=tok.text,
                    bbox=tok.bbox,
                    entity=tok.entity,
                    ocr_conf=tok.ocr_conf,
                    is_continuation=is_cont,
                )
            )
            prev_ent = tok.entity
        ordered.append(fixed_line)
    return ordered


def map_cord_record(record: Dict[str, Any], max_len: int = 2048) -> Optional[EncodedByteSample]:
    """Map a single CORD annotation dict (either raw dict or HF ground_truth JSON string)."""
    if "ground_truth" in record and isinstance(record["ground_truth"], str):
        record = json.loads(record["ground_truth"])

    valid_lines = record.get("valid_line") or []
    if not valid_lines:
        return None

    meta = record.get("meta", {})
    img_size = meta.get("image_size", {})
    img_w = float(img_size.get("width", 1000))
    img_h = float(img_size.get("height", 1000))

    # Infer image bounds if meta.image_size is absent
    if "width" not in img_size or "height" not in img_size:
        max_x, max_y = 1.0, 1.0
        for vline in valid_lines:
            for w in vline.get("words", []):
                q = w.get("quad", {})
                for idx in (1, 2, 3, 4):
                    max_x = max(max_x, float(q.get(f"x{idx}", 1.0)))
                    max_y = max(max_y, float(q.get(f"y{idx}", 1.0)))
        img_w, img_h = max_x, max_y

    tokens: List[ByteSpanToken] = []
    text_parts: List[str] = []

    for vline in valid_lines:
        cord_cat = str(vline.get("category", ""))
        mapped_ent = CORD_CATEGORY_MAP.get(cord_cat, "O")
        words = vline.get("words", [])
        for w_idx, w in enumerate(words):
            txt = str(w.get("text", "")).strip()
            if not txt:
                continue
            bbox = _quad_to_norm_bbox(w.get("quad", {}), img_w, img_h)
            tokens.append(
                ByteSpanToken(
                    text=txt,
                    bbox=bbox,
                    entity=mapped_ent,
                    ocr_conf=0.95,
                    is_continuation=(w_idx > 0 and mapped_ent != "O"),
                )
            )
            text_parts.append(txt)

    if not tokens:
        return None

    spatial_lines = cluster_words_into_spatial_lines(tokens)
    category = infer_couple_category_from_text(" ".join(text_parts))
    return encode_lines_to_bytes(
        spatial_lines,
        doc_type="PHYSICAL_RECEIPT",
        cashflow_type="EXPENSE",
        category=category,
        max_len=max_len,
        include_labels=True,
    )


def load_cord_directory(cord_dir: str | Path, max_samples: Optional[int] = None) -> List[EncodedByteSample]:
    """Load CORD JSON annotation files recursively from a local or Kaggle input directory."""
    root = Path(cord_dir)
    if not root.exists():
        return []
    samples: List[EncodedByteSample] = []
    for json_path in sorted(root.rglob("*.json")):
        if max_samples is not None and len(samples) >= max_samples:
            break
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict) and ("valid_line" in payload or "ground_truth" in payload):
            encoded = map_cord_record(payload)
            if encoded is not None:
                samples.append(encoded)
    return samples
