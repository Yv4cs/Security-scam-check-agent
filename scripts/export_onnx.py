"""M4 step 4: export a fine-tuned classifier to ONNX, quantise it to int8, and measure it on the CPU.

    uv run --group train python scripts/export_onnx.py --model models/xlm-roberta-base

ONNX is a portable file format for a model's computation graph. ONNX Runtime runs it on a CPU, in a server or
in a browser (onnxruntime-web, transformers.js), without PyTorch.

Dynamic int8 quantisation stores each weight matrix as 8-bit integers plus a scale, a quarter of the size of
32-bit floats, and multiplies in integers on the CPU. It needs no calibration data, but it changes the numbers
slightly, so the scores are checked again on dev: the gate must still keep every scam it kept before.

Writes models/<name>-onnx/{model.onnx, model.int8.onnx, tokenizer files} and runs/clf_<name>-onnx{,-int8}_dev.jsonl
for scripts/gate.py. Latency is measured one message at a time, the way a browser extension would score them.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scamcheck.dataset import load_split, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def export(model_dir: Path, out_dir: Path) -> Path:
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    sample = tokenizer(["Your parcel is on hold, pay the fee"], return_tensors="pt")
    path = out_dir / "model.onnx"
    torch.onnx.export(
        model,
        (sample["input_ids"], sample["attention_mask"]),
        str(path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        # Batch size and message length vary at run time.
        dynamic_axes={"input_ids": {0: "batch", 1: "tokens"}, "attention_mask": {0: "batch", 1: "tokens"}},
        opset_version=18,
        dynamo=False,
    )
    tokenizer.save_pretrained(out_dir)
    return path


def score(
    session: ort.InferenceSession, tokenizer, texts: list[str]
) -> tuple[list[list[float]], list[float]]:
    """Scores and per-message latency in milliseconds, one message per call."""
    probs, ms = [], []
    for text in texts:
        enc = tokenizer([text], truncation=True, max_length=128, return_tensors="np")
        start = time.perf_counter()
        (logits,) = session.run(
            None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"]}
        )
        ms.append(1000 * (time.perf_counter() - start))
        e = np.exp(logits[0] - logits[0].max())
        probs.append((e / e.sum()).tolist())
    return probs, ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "xlm-roberta-base")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads per session; a browser tab gets few")
    args = ap.parse_args()
    name = args.model.name + "-onnx"
    out_dir = ROOT / "models" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    fp32 = export(args.model, out_dir)
    int8 = out_dir / "model.int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)

    examples = read_jsonl(ROOT / "data" / "processed" / "examples.jsonl")
    splits = load_split(ROOT / "data" / "split.json")
    dev = [ex for ex in examples if splits.get(ex.id) == "dev"]
    tokenizer = AutoTokenizer.from_pretrained(out_dir)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads

    print(f"{'variant':<12}{'size MB':>9}{'p50 ms':>8}{'p95 ms':>8}  dev ranking")
    for tag, path in (("fp32", fp32), ("int8", int8)):
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        probs, ms = score(session, tokenizer, [ex.text for ex in dev])
        p95 = statistics.quantiles(ms, n=20)[18]
        scam = sorted(p[2] for ex, p in zip(dev, probs, strict=True) if ex.label == "scam")
        legit = [p[2] for ex, p in zip(dev, probs, strict=True) if ex.label == "legit"]
        above = sum(x >= scam[0] for x in legit) / len(legit)
        print(
            f"{tag:<12}{path.stat().st_size / 2**20:>9.0f}{statistics.median(ms):>8.1f}{p95:>8.1f}  "
            f"legit above the lowest scam {above:.3f}"
        )
        suffix = "" if tag == "fp32" else "-int8"
        rows = [
            {"id": ex.id, "label": ex.label, "source": ex.source, "probs": [round(x, 5) for x in p]}
            for ex, p in zip(dev, probs, strict=True)
        ]
        (ROOT / "runs" / f"clf_{name}{suffix}_dev.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
