"""Standalone CORD-v2 (Indonesian Receipt Dataset) JSON annotation downloader for Remote PC.

Downloads `naver-clova-ix/cord-v2` from HuggingFace Hub and extracts ONLY the lightweight
`ground_truth` OCR text + bounding quad JSON annotations (skipping heavy PNG writes).

Usage:
    cd ml
    uv run python download_cord.py --output-dir data_cache/cord
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from keuangan_ml.data.cord_mapper import load_cord_directory


def download_cord_json(output_dir: str | Path = "data_cache/cord") -> int:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Package `datasets` belum terpasang. Jalankan `uv sync --extra cu138 --extra dev` terlebih dahulu."
        ) from exc

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[CORD] Downloading `naver-clova-ix/cord-v2` annotations from HuggingFace Hub...")
    ds_dict = load_dataset("naver-clova-ix/cord-v2")
    written = 0

    for split_name, split_ds in ds_dict.items():
        # Read only the ground_truth column (avoiding PIL image decoding overhead)
        gt_col = split_ds["ground_truth"]
        for idx, gt_str in enumerate(gt_col):
            if not gt_str:
                continue
            target_file = out_dir / f"{split_name}_{idx:04d}.json"
            payload = {"ground_truth": gt_str}
            target_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            written += 1

    loaded = load_cord_directory(out_dir)
    print(f"[CORD] Extracted {written} JSON files -> verified {len(loaded)} mapped Byte-Level receipts in '{out_dir}'.")
    return len(loaded)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CORD-v2 OCR JSON annotations for KeuanganByteMQAEncoder")
    parser.add_argument("--output-dir", type=str, default="data_cache/cord", help="Destination folder for JSON files")
    args = parser.parse_args()
    download_cord_json(args.output_dir)


if __name__ == "__main__":
    main()
