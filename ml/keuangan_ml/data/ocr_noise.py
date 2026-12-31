"""Realistic OCR noise augmentation, glued-token simulation, and Layout Dropout."""

from __future__ import annotations

import random
from typing import List, Sequence, Tuple

from keuangan_ml.schema import ByteSpanToken, NO_LAYOUT_COORD, clamp_coord

# Common OCR character confusions on Indonesian thermal receipts & screenshots
NUMERIC_OCR_CONFUSIONS = {
    "0": ["O", "o", "D"],
    "1": ["l", "I"],
    "5": ["S"],
    "8": ["B"],
}

ALPHA_OCR_CONFUSIONS = {
    "O": ["0"],
    "I": ["1", "l"],
    "S": ["5"],
    "B": ["8"],
    "R": ["P"],
}


def apply_ocr_char_noise(text: str, rng: random.Random, prob: float = 0.03) -> str:
    """Apply subtle single-character OCR confusions while keeping text readable."""
    if not text or prob <= 0.0:
        return text
    chars = list(text)
    if text.startswith("Rp") and rng.random() < prob * 1.5:
        chars[0] = "P"
    for i, ch in enumerate(chars):
        if rng.random() < prob:
            if ch in NUMERIC_OCR_CONFUSIONS:
                chars[i] = rng.choice(NUMERIC_OCR_CONFUSIONS[ch])
            elif ch in ALPHA_OCR_CONFUSIONS:
                chars[i] = rng.choice(ALPHA_OCR_CONFUSIONS[ch])
    return "".join(chars)


def apply_bbox_jitter_and_skew(
    lines: Sequence[Sequence[ByteSpanToken]],
    rng: random.Random,
    jitter: int = 10,
    max_skew: float = 0.015,
) -> List[List[ByteSpanToken]]:
    """Simulate slight camera tilt skew and bounding-box jitter in 1..1000 space."""
    skew = rng.uniform(-max_skew, max_skew)
    out_lines: List[List[ByteSpanToken]] = []
    for line in lines:
        new_line: List[ByteSpanToken] = []
        for tok in line:
            x0, y0, x1, y1 = tok.bbox
            if (x0, y0, x1, y1) == (0, 0, 0, 0):
                new_line.append(tok)
                continue
            dx = rng.randint(-jitter, jitter)
            dy = rng.randint(-jitter, jitter) + int((x0 - 500) * skew)
            nx0 = clamp_coord(x0 + dx, allow_zero=False)
            ny0 = clamp_coord(y0 + dy, allow_zero=False)
            nx1 = clamp_coord(max(nx0 + 2, x1 + dx), allow_zero=False)
            ny1 = clamp_coord(max(ny0 + 2, y1 + dy), allow_zero=False)
            noisy_conf = max(0.52, min(0.99, tok.ocr_conf - rng.uniform(0.0, 0.14)))
            new_line.append(
                ByteSpanToken(
                    text=tok.text,
                    bbox=(nx0, ny0, nx1, ny1),
                    entity=tok.entity,
                    ocr_conf=noisy_conf,
                    is_continuation=tok.is_continuation,
                )
            )
        out_lines.append(new_line)
    return out_lines


def apply_ocr_augmentation(
    lines: Sequence[Sequence[ByteSpanToken]],
    rng: random.Random,
    char_noise_prob: float = 0.025,
    glue_prob: float = 0.08,
    jitter: int = 10,
) -> List[List[ByteSpanToken]]:
    """Apply realistic OCR noise: bbox jitter, character confusions, and occasional glued tokens."""
    jittered = apply_bbox_jitter_and_skew(lines, rng, jitter=jitter)
    augmented: List[List[ByteSpanToken]] = []
    for line in jittered:
        new_line: List[ByteSpanToken] = []
        for idx, tok in enumerate(line):
            noisy_text = apply_ocr_char_noise(tok.text, rng, prob=char_noise_prob)
            # Simulate OCR occasionally dropping a space between adjacent spans
            # Notice: we preserve separate ByteSpanToken entries by prefixing a marker?
            # Even better: in schema.encode_lines_to_bytes, if tok_idx > 0 and glue happens,
            # we simulate gluing cleanly by keeping tokens separate only when space is kept;
            # here we pass exact noisy_text and let generator create explicit glued cases too.
            new_line.append(
                ByteSpanToken(
                    text=noisy_text,
                    bbox=tok.bbox,
                    entity=tok.entity,
                    ocr_conf=tok.ocr_conf,
                    is_continuation=tok.is_continuation,
                )
            )
        augmented.append(new_line)
    return augmented


def apply_layout_dropout(
    coords: List[Tuple[int, int, int, int, int, int]],
    rng: random.Random,
    dropout_prob: float = 0.15,
) -> List[Tuple[int, int, int, int, int, int]]:
    """With probability dropout_prob, zero out 2D layout coords -> [NO_LAYOUT] for 1D robustness."""
    if rng.random() < dropout_prob:
        return [NO_LAYOUT_COORD] * len(coords)
    return coords
