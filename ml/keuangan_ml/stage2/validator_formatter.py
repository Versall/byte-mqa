"""Stage 2 Reference Engine (mirrored 1-to-1 in Android Kotlin Stage2ValidatorAndFormatter.kt).

Responsibilities:
  1. UTF-8 Byte-Span Aggregator (decodes contiguous BIO byte predictions cleanly, handles glued tokens).
  2. Formal & Colloquial Indonesian Rupiah Parser (Rp 15.500,- / 36rb / 36k / 1.5jt / OCR 15.5O0).
  3. Formal & Relative Indonesian Date Resolver (31/12/26 / 31 Des 2026 / hari ini / kemarin / 2 hari lalu).
  4. Line-Item Grouper (1-line, 2-line minimarket, & chat shopping lists) + Auto Total Inference.
  5. Math Validator (MATH_TOTAL_MISMATCH, ITEM_CALC_MISMATCH, LOW_CONFIDENCE, POSSIBLE_DUPLICATE).
  6. Couple Merchant Memory Matcher + TransactionDraft JSON Builder + 4-Tab Google Sheets Row Formatter.
"""

from __future__ import annotations

import datetime
import math
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from keuangan_ml.schema import (
    BIO_ID2LABEL,
    BYTE_OFFSET,
    CASHFLOW_TYPES,
    COUPLE_CATEGORIES,
    DOC_TYPES,
    LINE_ID,
    PAD_ID,
    SEP_ID,
    VOCAB_SIZE,
)

ID_MONTH_MAP = {
    "jan": 1, "januari": 1,
    "feb": 2, "februari": 2, "peb": 2,
    "mar": 3, "maret": 3,
    "apr": 4, "april": 4,
    "mei": 5, "may": 5,
    "jun": 6, "juni": 6,
    "jul": 7, "juli": 7,
    "agu": 8, "agt": 8, "agustus": 8, "aug": 8,
    "sep": 9, "sept": 9, "september": 9,
    "okt": 10, "oktober": 10, "oct": 10,
    "nov": 11, "november": 11,
    "des": 12, "desember": 12, "dec": 12,
}


@dataclass
class ExtractedSpan:
    entity: str
    text: str
    start_idx: int
    end_idx: int
    line_idx: int
    y_center: int
    confidence: float


@dataclass
class MerchantRule:
    ocr_pattern: str
    clean_name: str
    default_category: str


@dataclass
class ValidationWarning:
    code: str
    target_field: str
    severity: str
    message: str


def _repair_ocr_digits(text: str) -> str:
    """Fix common OCR digit confusions inside numeric/date spans (O->0, l/I->1, S->5, B->8)."""
    trans = str.maketrans({"O": "0", "o": "0", "D": "0", "l": "1", "I": "1", "S": "5", "B": "8"})
    return text.translate(trans)


def parse_idr_amount(raw: str, is_ocr: bool = True) -> Optional[int]:
    """Parse Indonesian Rupiah amounts: formal (Rp 15.500,-), OCR noisy (15.5O0), or colloquial (36rb, 1.5jt)."""
    if not raw:
        return None
    s = raw.strip().lower()
    s = re.sub(r"^(rp\.?|pp\.?|idr)\s*", "", s)
    s = s.replace(",-", "").replace(".-", "").strip()
    is_neg = s.startswith("-")
    s = s.lstrip("+-").strip()

    # Check colloquial multipliers BEFORE OCR letter->digit repair (so 'rb', 'k', 'jt' stay intact!)
    m_jt = re.match(r"^(\d+(?:[.,]\d+)?)\s*(?:jt|juta)\b", s)
    if m_jt:
        val = float(m_jt.group(1).replace(",", "."))
        out = int(round(val * 1_000_000))
        return -out if is_neg else out

    m_rb = re.match(r"^(\d+(?:[.,]\d+)?)\s*(?:rb|ribu|k)\b", s)
    if m_rb:
        val = float(m_rb.group(1).replace(",", "."))
        out = int(round(val * 1_000))
        return -out if is_neg else out

    # Formal numeric amount (with optional OCR digit repair)
    cleaned = _repair_ocr_digits(raw.strip()) if is_ocr else raw.strip()
    cleaned = re.sub(r"^(?:rp\.?|pp\.?|idr)\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace(",-", "").replace(".-", "").lstrip("+-").strip()

    # Strip trailing decimal cents (.00 or ,00)
    cleaned = re.sub(r"[.,]00$", "", cleaned)
    digits = re.sub(r"[^\d]", "", cleaned)
    if not digits:
        return None
    out = int(digits)
    return -out if is_neg else out


def parse_qty(raw: str) -> float:
    """Parse quantity or weight like '2', '2x', '2 cup', '1.25kg', '1,5L'."""
    if not raw:
        return 1.0
    m = re.search(r"(\d+(?:[.,]\d+)?)", _repair_ocr_digits(raw))
    if not m:
        return 1.0
    try:
        val = float(m.group(1).replace(",", "."))
        return val if val > 0 else 1.0
    except ValueError:
        return 1.0


def resolve_indonesian_date(
    raw: Optional[str],
    reference_date: Optional[datetime.date] = None,
) -> Tuple[str, bool]:
    """Resolve formal or relative Indonesian date strings into ISO YYYY-MM-DD.

    Returns (iso_date, was_inferred_default).
    """
    today = reference_date or datetime.date.today()
    if not raw or not raw.strip():
        return today.strftime("%Y-%m-%d"), True

    low = raw.strip().lower()
    if any(k in low for k in ("hari ini", "barusan", "tadi")):
        return today.strftime("%Y-%m-%d"), False
    if "kemarin lusa" in low or "lusa lalu" in low:
        return (today - datetime.timedelta(days=2)).strftime("%Y-%m-%d"), False
    if "kemarin" in low:
        return (today - datetime.timedelta(days=1)).strftime("%Y-%m-%d"), False
    m_ago = re.search(r"(\d+)\s*hari\s*(?:yang\s*)?lalu", low)
    if m_ago:
        return (today - datetime.timedelta(days=int(m_ago.group(1)))).strftime("%Y-%m-%d"), False

    # ISO YYYY-MM-DD
    repaired = _repair_ocr_digits(raw.strip())
    m_iso = re.search(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b", repaired)
    if m_iso:
        try:
            d = datetime.date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
            return d.strftime("%Y-%m-%d"), False
        except ValueError:
            pass

    # DD/MM/YYYY or DD-MM-YY
    m_dmy = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b", repaired)
    if m_dmy:
        day, month, yr = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        if yr < 100:
            yr += 2000
        try:
            return datetime.date(yr, month, day).strftime("%Y-%m-%d"), False
        except ValueError:
            pass

    # DD Mon YYYY (Indonesian months, e.g. "31 Des 2026")
    m_indo = re.search(r"\b(\d{1,2})\s+([a-zA-Z]+)\s+(\d{2,4})\b", raw.strip())
    if m_indo:
        day = int(m_indo.group(1))
        mon_key = m_indo.group(2).lower()
        yr = int(m_indo.group(3))
        if yr < 100:
            yr += 2000
        if mon_key in ID_MONTH_MAP:
            try:
                return datetime.date(yr, ID_MONTH_MAP[mon_key], day).strftime("%Y-%m-%d"), False
            except ValueError:
                pass

    return today.strftime("%Y-%m-%d"), True


def normalize_time(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    m = re.search(r"\b(\d{1,2})[:.](\d{2})\b", _repair_ocr_digits(raw))
    if not m:
        return None
    hh, mm = int(m.group(1)), int(m.group(2))
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return f"{hh:02d}:{mm:02d}"
    return None


def aggregate_byte_spans(
    byte_ids: Sequence[int],
    bio_pred_ids: Sequence[int],
    bio_probs: Sequence[float],
    ocr_confs: Sequence[float],
    coords: Sequence[Tuple[int, int, int, int, int, int]],
    attention_mask: Sequence[int],
) -> List[ExtractedSpan]:
    """Decode contiguous byte-level BIO predictions back to clean UTF-8 spans with combined confidence."""
    spans: List[ExtractedSpan] = []
    cur_ent: Optional[str] = None
    cur_bytes = bytearray()
    cur_confs: List[float] = []
    cur_ys: List[int] = []
    cur_start = 0
    cur_line = 0
    line_idx = 0

    def flush(end_pos: int) -> None:
        nonlocal cur_ent, cur_bytes, cur_confs, cur_ys
        if cur_ent is not None and cur_bytes:
            txt = cur_bytes.decode("utf-8", errors="replace").strip()
            if txt:
                avg_conf = sum(cur_confs) / max(1, len(cur_confs))
                avg_y = int(round(sum(cur_ys) / max(1, len(cur_ys)))) if cur_ys else 0
                spans.append(
                    ExtractedSpan(
                        entity=cur_ent,
                        text=txt,
                        start_idx=cur_start,
                        end_idx=end_pos,
                        line_idx=cur_line,
                        y_center=avg_y,
                        confidence=round(avg_conf, 4),
                    )
                )
        cur_ent = None
        cur_bytes = bytearray()
        cur_confs = []
        cur_ys = []

    for idx, (bid, pid, mprob, oconf, c6, mask) in enumerate(
        zip(byte_ids, bio_pred_ids, bio_probs, ocr_confs, coords, attention_mask)
    ):
        if mask == 0 or bid == PAD_ID or bid == SEP_ID:
            flush(idx)
            break
        if bid == LINE_ID:
            flush(idx)
            line_idx += 1
            continue
        if bid < BYTE_OFFSET or bid >= VOCAB_SIZE:
            flush(idx)
            continue

        lbl = BIO_ID2LABEL.get(int(pid), "O")
        combined_conf = math.sqrt(max(0.0, float(oconf)) * max(0.0, float(mprob)))
        y_mid = (c6[1] + c6[3]) // 2 if c6[1] > 0 else 0

        if lbl == "O":
            flush(idx)
        elif lbl.startswith("B-"):
            flush(idx)
            cur_ent = lbl[2:]
            cur_start = idx
            cur_line = line_idx
            cur_bytes.append(bid - BYTE_OFFSET)
            cur_confs.append(combined_conf)
            cur_ys.append(y_mid)
        elif lbl.startswith("I-"):
            ent = lbl[2:]
            if cur_ent != ent:
                # Graceful recovery if model predicts I-X directly
                flush(idx)
                cur_ent = ent
                cur_start = idx
                cur_line = line_idx
            cur_bytes.append(bid - BYTE_OFFSET)
            cur_confs.append(combined_conf)
            cur_ys.append(y_mid)

    flush(len(byte_ids))
    return spans


def _build_line_items(spans: Sequence[ExtractedSpan], is_ocr: bool) -> List[Dict[str, Any]]:
    """Group ITEM_NAME, ITEM_QTY, ITEM_UNIT_PRICE, and ITEM_TOTAL_PRICE across 1-line & 2-line receipts."""
    item_ents = {"ITEM_NAME", "ITEM_QTY", "ITEM_UNIT_PRICE", "ITEM_TOTAL_PRICE"}
    relevant = [s for s in spans if s.entity in item_ents]
    if not relevant:
        return []

    items: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None

    def finalize_cur() -> None:
        nonlocal cur
        if not cur:
            return
        qty = cur["qty"]
        unit_p = cur["harga_satuan"]
        tot_p = cur["total_harga"]
        if tot_p is None and unit_p is not None:
            tot_p = int(round(qty * unit_p))
        elif unit_p is None and tot_p is not None and qty > 0:
            unit_p = int(round(tot_p / qty))
        tot_p = tot_p or 0
        unit_p = unit_p or 0
        confs = cur["confs"]
        avg_conf = round(sum(confs) / max(1, len(confs)), 4)
        items.append(
            {
                "nama_item": cur["nama_item"].strip() or "Item",
                "qty": qty,
                "harga_satuan": unit_p,
                "diskon_item": 0,
                "total_harga": tot_p,
                "confidence": avg_conf,
                "needs_review": avg_conf < 0.80,
            }
        )
        cur = None

    for sp in relevant:
        if sp.entity == "ITEM_NAME":
            if cur is not None:
                finalize_cur()
            cur = {
                "nama_item": sp.text,
                "qty": 1.0,
                "harga_satuan": None,
                "total_harga": None,
                "line_idx": sp.line_idx,
                "confs": [sp.confidence],
            }
        else:
            if cur is None:
                cur = {
                    "nama_item": "Item",
                    "qty": 1.0,
                    "harga_satuan": None,
                    "total_harga": None,
                    "line_idx": sp.line_idx,
                    "confs": [],
                }
            # Attach to current item if on same line or immediately next line (2-line minimarket format)
            if sp.line_idx - cur["line_idx"] > 1 and cur["total_harga"] is not None:
                finalize_cur()
                cur = {
                    "nama_item": "Item",
                    "qty": 1.0,
                    "harga_satuan": None,
                    "total_harga": None,
                    "line_idx": sp.line_idx,
                    "confs": [],
                }
            cur["confs"].append(sp.confidence)
            if sp.entity == "ITEM_QTY":
                cur["qty"] = parse_qty(sp.text)
            elif sp.entity == "ITEM_UNIT_PRICE":
                cur["harga_satuan"] = parse_idr_amount(sp.text, is_ocr=is_ocr)
            elif sp.entity == "ITEM_TOTAL_PRICE":
                cur["total_harga"] = parse_idr_amount(sp.text, is_ocr=is_ocr)

    finalize_cur()
    return items


def build_transaction_draft(
    byte_ids: Sequence[int],
    bio_pred_ids: Sequence[int],
    bio_probs: Sequence[float],
    ocr_confs: Sequence[float],
    coords: Sequence[Tuple[int, int, int, int, int, int]],
    attention_mask: Sequence[int],
    doc_type_probs: Sequence[float],
    cashflow_probs: Sequence[float],
    category_probs: Sequence[float],
    merchant_rules: Sequence[MerchantRule] = (),
    existing_fingerprints: Sequence[str] = (),
    reference_date: Optional[datetime.date] = None,
) -> Dict[str, Any]:
    """Run full Stage 2 validation, Couple Merchant Memory matching, and build TransactionDraft JSON."""
    doc_idx = int(max(range(len(doc_type_probs)), key=lambda i: doc_type_probs[i]))
    cf_idx = int(max(range(len(cashflow_probs)), key=lambda i: cashflow_probs[i]))
    cat_idx = int(max(range(len(category_probs)), key=lambda i: category_probs[i]))

    doc_type = DOC_TYPES[doc_idx]
    cashflow_type = CASHFLOW_TYPES[cf_idx]
    model_category = COUPLE_CATEGORIES[cat_idx]
    is_ocr = doc_type != "USER_TEXT"

    spans = aggregate_byte_spans(byte_ids, bio_pred_ids, bio_probs, ocr_confs, coords, attention_mask)

    def first_span(ent: str) -> Optional[ExtractedSpan]:
        for s in spans:
            if s.entity == ent:
                return s
        return None

    def last_span(ent: str) -> Optional[ExtractedSpan]:
        for s in reversed(spans):
            if s.entity == ent:
                return s
        return None

    # 1. Merchant + Couple Merchant Memory lookup
    m_span = first_span("MERCHANT")
    raw_merchant = m_span.text if m_span else ""
    norm_merchant = raw_merchant.title() if raw_merchant.islower() else raw_merchant
    merchant_conf = m_span.confidence if m_span else 0.0
    matched_memory = False
    final_category = model_category
    category_source = "MODEL"
    category_conf = round(float(category_probs[cat_idx]), 4)

    low_m = raw_merchant.lower()
    for rule in merchant_rules:
        if rule.ocr_pattern and rule.ocr_pattern.lower() in low_m:
            norm_merchant = rule.clean_name
            final_category = rule.default_category
            category_source = "COUPLE_MEMORY"
            matched_memory = True
            merchant_conf = max(merchant_conf, 0.95)
            category_conf = max(category_conf, 0.95)
            break

    # 2. Date & Time
    d_span = first_span("DATE")
    date_iso, date_inferred = resolve_indonesian_date(d_span.text if d_span else None, reference_date=reference_date)
    date_conf = 0.75 if date_inferred else (d_span.confidence if d_span else 0.75)

    t_span = first_span("TIME")
    time_norm = normalize_time(t_span.text) if t_span else None
    time_conf = t_span.confidence if t_span else 1.0

    # 3. Payment Method
    pm_span = first_span("PAYMENT_METHOD")
    payment_method = pm_span.text.upper() if pm_span else "LAINNYA"
    pm_conf = pm_span.confidence if pm_span else 0.75

    # 4. Items & Summary Amounts
    items = _build_line_items(spans, is_ocr=is_ocr)

    sub_span = last_span("SUBTOTAL")
    disc_span = last_span("DISCOUNT")
    tax_span = last_span("TAX_ADMIN")
    tot_span = last_span("TOTAL")

    subtotal_val = parse_idr_amount(sub_span.text, is_ocr=is_ocr) if sub_span else None
    discount_val = abs(parse_idr_amount(disc_span.text, is_ocr=is_ocr) or 0) if disc_span else 0
    tax_val = abs(parse_idr_amount(tax_span.text, is_ocr=is_ocr) or 0) if tax_span else 0
    total_val = parse_idr_amount(tot_span.text, is_ocr=is_ocr) if tot_span else None

    items_sum = sum(it["total_harga"] for it in items)

    # Auto-infer total for multi-line WhatsApp shopping lists or single-item casual texts without explicit TOTAL
    if total_val is None and items:
        total_val = max(0, items_sum - discount_val + tax_val)
    if subtotal_val is None:
        subtotal_val = items_sum if items else (max(0, (total_val or 0) + discount_val - tax_val))

    total_val = total_val or 0
    total_conf = tot_span.confidence if tot_span else (0.85 if items else 0.0)

    # 5. Duplicate Fingerprint
    m_prefix = re.sub(r"[^a-z0-9]", "", norm_merchant.lower())[:12] or "unknown"
    fingerprint = f"{date_iso}|{total_val}|{m_prefix}"

    # 6. Validation Warnings for Preview Confirmation UI
    warnings: List[ValidationWarning] = []

    if not norm_merchant or merchant_conf < 0.80:
        warnings.append(
            ValidationWarning(
                code="LOW_CONFIDENCE",
                target_field="merchant",
                severity="WARNING",
                message="Nama merchant kurang jelas atau belum terbaca, mohon periksa.",
            )
        )
    if total_val <= 0 or total_conf < 0.80:
        warnings.append(
            ValidationWarning(
                code="LOW_CONFIDENCE",
                target_field="summary_amounts.total_akhir",
                severity="WARNING",
                message="Nominal total transaksi perlu dicek kembali.",
            )
        )
    if date_inferred or date_conf < 0.80:
        warnings.append(
            ValidationWarning(
                code="LOW_CONFIDENCE",
                target_field="tanggal",
                severity="INFO" if date_inferred else "WARNING",
                message=(
                    f"Tanggal otomatis diisi hari ini ({date_iso}); ubah jika berbeda."
                    if date_inferred
                    else "Tanggal kurang jelas, mohon periksa."
                ),
            )
        )

    # Check item-level math & overall math consistency (Rp 100 rounding tolerance)
    for idx, it in enumerate(items):
        if it["needs_review"]:
            warnings.append(
                ValidationWarning(
                    code="LOW_CONFIDENCE",
                    target_field=f"items[{idx}].nama_item",
                    severity="WARNING",
                    message=f"Tulisan '{it['nama_item']}' kurang jelas ({int(it['confidence'] * 100)}%), mohon cek.",
                )
            )
        expected_row = int(round(it["qty"] * it["harga_satuan"])) - it["diskon_item"]
        if it["harga_satuan"] > 0 and abs(expected_row - it["total_harga"]) > 100:
            it["needs_review"] = True
            warnings.append(
                ValidationWarning(
                    code="ITEM_CALC_MISMATCH",
                    target_field=f"items[{idx}].total_harga",
                    severity="WARNING",
                    message=f"Hitungan item '{it['nama_item']}' ({it['qty']} x {it['harga_satuan']} != {it['total_harga']}).",
                )
            )

    if items:
        expected_total = items_sum - discount_val + tax_val
        if abs(expected_total - total_val) > 100:
            warnings.append(
                ValidationWarning(
                    code="MATH_TOTAL_MISMATCH",
                    target_field="summary_amounts.total_akhir",
                    severity="WARNING",
                    message=f"Selisih hitung: total item - diskon + pajak = Rp {expected_total:,}, terbaca Rp {total_val:,}.",
                )
            )

    if fingerprint in set(existing_fingerprints):
        warnings.append(
            ValidationWarning(
                code="POSSIBLE_DUPLICATE",
                target_field="fingerprint_duplikat",
                severity="WARNING",
                message="Transaksi serupa (tanggal, nominal, merchant) sudah pernah dicatat pasangan.",
            )
        )

    return {
        "draft_id": str(uuid.uuid4()),
        "doc_type": doc_type,
        "cashflow_type": {"value": cashflow_type, "confidence": round(float(cashflow_probs[cf_idx]), 4)},
        "merchant": {
            "raw_ocr": raw_merchant,
            "normalized": norm_merchant,
            "matched_from_memory": matched_memory,
            "confidence": round(merchant_conf, 4),
        },
        "tanggal": {"value": date_iso, "confidence": round(date_conf, 4)},
        "waktu": {"value": time_norm, "confidence": round(time_conf, 4)},
        "kategori": {"value": final_category, "source": category_source, "confidence": category_conf},
        "metode_bayar": {"value": payment_method, "confidence": round(pm_conf, 4)},
        "summary_amounts": {
            "subtotal": {"value": subtotal_val, "confidence": round(sub_span.confidence if sub_span else 0.9, 4)},
            "diskon": {"value": discount_val, "confidence": round(disc_span.confidence if disc_span else 1.0, 4)},
            "pajak_admin": {"value": tax_val, "confidence": round(tax_span.confidence if tax_span else 1.0, 4)},
            "total_akhir": {"value": total_val, "confidence": round(total_conf, 4)},
        },
        "items": items,
        "fingerprint_duplikat": fingerprint,
        "validation_warnings": [
            {"code": w.code, "target_field": w.target_field, "severity": w.severity, "message": w.message}
            for w in warnings
        ],
    }


def format_draft_for_google_sheets(
    draft: Dict[str, Any],
    recorded_by: str = "Pasangan A",
    notes: str = "",
) -> Tuple[List[Any], List[List[Any]]]:
    """Format a confirmed TransactionDraft into flat rows for Tab 1 (Transaksi) & Tab 2 (Detail_Item)."""
    tx_id = draft.get("draft_id") or str(uuid.uuid4())
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    source_map = {
        "PHYSICAL_RECEIPT": "PHYSICAL_RECEIPT",
        "DIGITAL_SCREENSHOT": "DIGITAL_SCREENSHOT",
        "USER_TEXT": "TEXT_INPUT",
    }
    sumber_input = source_map.get(draft["doc_type"], "MANUAL")

    tx_row = [
        tx_id,
        draft["tanggal"]["value"],
        draft["waktu"]["value"] or "",
        recorded_by,
        draft["cashflow_type"]["value"],
        draft["kategori"]["value"],
        draft["merchant"]["normalized"],
        draft["metode_bayar"]["value"],
        int(draft["summary_amounts"]["subtotal"]["value"]),
        int(draft["summary_amounts"]["diskon"]["value"]),
        int(draft["summary_amounts"]["pajak_admin"]["value"]),
        int(draft["summary_amounts"]["total_akhir"]["value"]),
        len(draft["items"]),
        sumber_input,
        notes,
        draft["fingerprint_duplikat"],
        now_utc,
        False,
    ]

    item_rows: List[List[Any]] = []
    for it in draft["items"]:
        item_rows.append(
            [
                str(uuid.uuid4()),
                tx_id,
                draft["tanggal"]["value"],
                draft["merchant"]["normalized"],
                it["nama_item"],
                float(it["qty"]),
                int(it["harga_satuan"]),
                int(it.get("diskon_item", 0)),
                int(it["total_harga"]),
            ]
        )

    return tx_row, item_rows
