"""Evaluation metrics: Entity Span F1, Exact Match TOTAL & DATE, Category Top-1, per domain & OOD."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Set, Tuple

import torch

from keuangan_ml.data.synthetic_generator import SyntheticReceiptRecord
from keuangan_ml.model.byte_mqa_encoder import KeuanganByteMQAEncoder
from keuangan_ml.schema import BIO_ID2LABEL, CASHFLOW_TYPES, COUPLE_CATEGORIES, DOC_TYPES
from keuangan_ml.stage2.validator_formatter import build_transaction_draft


def _extract_bio_span_tuples(bio_ids: Sequence[int], mask: Sequence[int]) -> Set[Tuple[str, int, int]]:
    """Extract (entity_type, start_byte_idx, end_byte_idx) tuples for exact span F1."""
    spans: Set[Tuple[str, int, int]] = set()
    cur_ent = None
    cur_start = 0

    for idx, (lid, m) in enumerate(zip(bio_ids, mask)):
        if m == 0 or lid == -100:
            if cur_ent is not None:
                spans.add((cur_ent, cur_start, idx))
                cur_ent = None
            continue
        lbl = BIO_ID2LABEL.get(int(lid), "O")
        if lbl == "O":
            if cur_ent is not None:
                spans.add((cur_ent, cur_start, idx))
                cur_ent = None
        elif lbl.startswith("B-"):
            if cur_ent is not None:
                spans.add((cur_ent, cur_start, idx))
            cur_ent = lbl[2:]
            cur_start = idx
        elif lbl.startswith("I-"):
            ent = lbl[2:]
            if cur_ent != ent:
                if cur_ent is not None:
                    spans.add((cur_ent, cur_start, idx))
                cur_ent = ent
                cur_start = idx
    if cur_ent is not None:
        spans.add((cur_ent, cur_start, len(bio_ids)))
    return spans


@torch.no_grad()
def evaluate_records(
    model: KeuanganByteMQAEncoder,
    records: Sequence[SyntheticReceiptRecord],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate PyTorch model across all 3 domains + OOD with Stage 2 normalized TOTAL/DATE exact match."""
    model.eval()

    buckets: Dict[str, Dict[str, float]] = {}

    def _get_bucket(name: str) -> Dict[str, float]:
        if name not in buckets:
            buckets[name] = {
                "count": 0.0,
                "tp": 0.0,
                "fp": 0.0,
                "fn": 0.0,
                "total_em": 0.0,
                "doc_acc": 0.0,
                "cf_acc": 0.0,
                "cat_acc": 0.0,
            }
        return buckets[name]

    for rec in records:
        enc = rec.encoded
        byte_ids = torch.tensor([enc.byte_ids], dtype=torch.long, device=device)
        coords = torch.tensor([enc.coords], dtype=torch.long, device=device)
        mask = torch.tensor([enc.attention_mask], dtype=torch.long, device=device)

        bio_l, doc_l, cf_l, cat_l = model(byte_ids, coords, mask)
        bio_probs_t = torch.softmax(bio_l[0], dim=-1)
        bio_conf, bio_pred = bio_probs_t.max(dim=-1)

        doc_probs = torch.softmax(doc_l[0], dim=-1).cpu().tolist()
        cf_probs = torch.softmax(cf_l[0], dim=-1).cpu().tolist()
        cat_probs = torch.softmax(cat_l[0], dim=-1).cpu().tolist()

        pred_ids = bio_pred.cpu().tolist()
        pred_confs = bio_conf.cpu().tolist()

        gold_spans = _extract_bio_span_tuples(enc.bio_labels or [], enc.attention_mask)
        pred_spans = _extract_bio_span_tuples(pred_ids, enc.attention_mask)
        tp = len(gold_spans & pred_spans)
        fp = len(pred_spans - gold_spans)
        fn = len(gold_spans - pred_spans)

        draft = build_transaction_draft(
            byte_ids=enc.byte_ids,
            bio_pred_ids=pred_ids,
            bio_probs=pred_confs,
            ocr_confs=enc.ocr_confs,
            coords=enc.coords,
            attention_mask=enc.attention_mask,
            doc_type_probs=doc_probs,
            cashflow_probs=cf_probs,
            category_probs=cat_probs,
        )
        total_match = 1.0 if draft["summary_amounts"]["total_akhir"]["value"] == rec.expected_total else 0.0
        doc_match = 1.0 if DOC_TYPES[int(torch.argmax(doc_l[0]).item())] == rec.doc_type else 0.0
        cf_match = 1.0 if CASHFLOW_TYPES[int(torch.argmax(cf_l[0]).item())] == rec.cashflow_type else 0.0
        cat_match = 1.0 if COUPLE_CATEGORIES[int(torch.argmax(cat_l[0]).item())] == rec.category else 0.0

        keys = ["OVERALL", rec.doc_type]
        if rec.is_ood:
            keys.append("OOD_UNSEEN")
        for k in keys:
            b = _get_bucket(k)
            b["count"] += 1.0
            b["tp"] += tp
            b["fp"] += fp
            b["fn"] += fn
            b["total_em"] += total_match
            b["doc_acc"] += doc_match
            b["cf_acc"] += cf_match
            b["cat_acc"] += cat_match

    report: Dict[str, Any] = {}
    for name, b in buckets.items():
        n = max(1.0, b["count"])
        prec = b["tp"] / max(1.0, b["tp"] + b["fp"])
        rec_score = b["tp"] / max(1.0, b["tp"] + b["fn"])
        f1 = 2 * prec * rec_score / max(1e-9, prec + rec_score)
        report[name] = {
            "count": int(b["count"]),
            "entity_f1": round(f1, 4),
            "precision": round(prec, 4),
            "recall": round(rec_score, 4),
            "total_exact_match": round(b["total_em"] / n, 4),
            "doc_type_acc": round(b["doc_acc"] / n, 4),
            "cashflow_acc": round(b["cf_acc"] / n, 4),
            "category_top1_acc": round(b["cat_acc"] / n, 4),
        }
    return report
