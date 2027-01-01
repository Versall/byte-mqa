"""Append-only success logger for every completed ML pipeline milestone.

Records each successful step with local ISO timestamp into:
  1. `<output_dir>/process_history.jsonl` (structured machine-readable log)
  2. `<output_dir>/PROCESS_LOG.md`        (human-readable Markdown summary)

Also callable from shell/PowerShell runners:
    python -m keuangan_ml.process_logger --step pytest_passed --summary "12/12 passed" --output-dir artifacts
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"


def log_process_success(
    step: str,
    summary: str,
    details: Optional[Dict[str, Any]] = None,
    output_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
) -> Path:
    """Append a timestamped SUCCESS record to process_history.jsonl and PROCESS_LOG.md."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.datetime.now()
    ts_iso = now.strftime("%Y-%m-%dT%H:%M:%S")
    ts_pretty = now.strftime("%Y-%m-%d %H:%M:%S")

    record: Dict[str, Any] = {
        "timestamp": ts_iso,
        "step": step,
        "status": "SUCCESS",
        "summary": summary,
    }
    if details:
        record["details"] = details

    jsonl_path = out_dir / "process_history.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    md_path = out_dir / "PROCESS_LOG.md"
    if not md_path.exists():
        md_path.write_text(
            "# Catatan Otomatis Proses Berhasil (Pipeline ML)\n\n"
            "| Waktu | Tahap | Status | Ringkasan |\n"
            "| :--- | :--- | :---: | :--- |\n",
            encoding="utf-8",
        )
    safe_summary = summary.replace("|", "\\|").replace("\n", " ")
    with md_path.open("a", encoding="utf-8") as f:
        f.write(f"| {ts_pretty} | `{step}` | **BERHASIL** | {safe_summary} |\n")

    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Append a successful pipeline step to PROCESS_LOG.md & process_history.jsonl")
    parser.add_argument("--step", required=True, help="Short step identifier (e.g. pytest_passed)")
    parser.add_argument("--summary", required=True, help="Human-readable summary of what succeeded")
    parser.add_argument("--details-json", default="", help="Optional JSON object with extra metrics")
    parser.add_argument("--output-dir", default=str(DEFAULT_ARTIFACTS_DIR), help="Artifacts directory")
    args = parser.parse_args()

    extra = json.loads(args.details_json) if args.details_json else None
    log_process_success(step=args.step, summary=args.summary, details=extra, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
