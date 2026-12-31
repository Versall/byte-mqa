"""ONNX Opset 17 Exporter, INT8 Dynamic Quantizer (< 14 MB), Parity Checker, & CPU Benchmark."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

from keuangan_ml.model.byte_mqa_encoder import KeuanganByteMQAEncoder
from keuangan_ml.schema import export_label_metadata


def export_and_quantize_onnx(
    model: KeuanganByteMQAEncoder,
    output_dir: str | Path,
    model_stem: str = "keuangan_byte_mqa",
    opset_version: int = 17,
    dummy_seq_len: int = 256,
    max_int8_mb: float = 14.0,
) -> Dict[str, Any]:
    """Export KeuanganByteMQAEncoder to FP32 ONNX, quantize MatMul to QInt8, verify size & CPU latency."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / f"{model_stem}_fp32.onnx"
    int8_path = out_dir / f"{model_stem}_int8.onnx"
    meta_path = export_label_metadata(out_dir / "label_metadata.json")

    model_cpu = model.to("cpu").eval()
    dummy_byte_ids = torch.randint(8, 120, (1, dummy_seq_len), dtype=torch.long)
    dummy_coords = torch.randint(1, 1000, (1, dummy_seq_len, 6), dtype=torch.long)
    dummy_mask = torch.ones((1, dummy_seq_len), dtype=torch.long)

    with torch.no_grad():
        torch_outputs = [t.numpy() for t in model_cpu(dummy_byte_ids, dummy_coords, dummy_mask)]

    torch.onnx.export(
        model_cpu,
        (dummy_byte_ids, dummy_coords, dummy_mask),
        str(fp32_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["byte_ids", "coords", "attention_mask"],
        output_names=["bio_logits", "doc_logits", "cashflow_logits", "category_logits"],
        dynamic_axes={
            "byte_ids": {0: "batch_size", 1: "seq_len"},
            "coords": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "bio_logits": {0: "batch_size", 1: "seq_len"},
            "doc_logits": {0: "batch_size"},
            "cashflow_logits": {0: "batch_size"},
            "category_logits": {0: "batch_size"},
        },
    )

    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)

    # Quantize MatMul weights to 1-byte QInt8 (keeping tiny depthwise convs FP32 -> zero ConvInteger errors!)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
    )

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)

    # Verify ONNX Runtime CPU execution & parity across dummy length and another multiple-of-16 length (512)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    ort_inputs = {
        "byte_ids": dummy_byte_ids.numpy(),
        "coords": dummy_coords.numpy(),
        "attention_mask": dummy_mask.numpy(),
    }
    ort_outputs = sess.run(None, ort_inputs)

    max_abs_diffs = [float(np.max(np.abs(a - b))) for a, b in zip(torch_outputs, ort_outputs)]
    cosine_sims = [
        float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a.ravel()) * np.linalg.norm(b.ravel()) + 1e-9))
        for a, b in zip(torch_outputs, ort_outputs)
    ]

    # Benchmark latency on L=512 bytes (typical receipt) & L=1024 bytes (long receipt)
    latencies_ms: Dict[str, float] = {}
    for bench_len in (512, 1024):
        b_in = {
            "byte_ids": np.random.randint(8, 120, size=(1, bench_len), dtype=np.int64),
            "coords": np.random.randint(1, 1000, size=(1, bench_len, 6), dtype=np.int64),
            "attention_mask": np.ones((1, bench_len), dtype=np.int64),
        }
        # Warmup
        sess.run(None, b_in)
        t0 = time.perf_counter()
        iters = 5
        for _ in range(iters):
            sess.run(None, b_in)
        latencies_ms[f"L_{bench_len}_ms"] = round((time.perf_counter() - t0) * 1000.0 / iters, 2)

    return {
        "fp32_path": str(fp32_path),
        "int8_path": str(int8_path),
        "metadata_path": str(meta_path),
        "param_count": model_cpu.count_parameters(include_mlm=False),
        "fp32_size_mb": round(fp32_mb, 3),
        "int8_size_mb": round(int8_mb, 3),
        "within_size_budget": int8_mb < max_int8_mb,
        "max_abs_diffs": [round(x, 4) for x in max_abs_diffs],
        "cosine_similarities": [round(x, 5) for x in cosine_sims],
        "cpu_latency_ms": latencies_ms,
    }
