"""Score one split with an exported classifier, as the app runs it (onnxruntime, CPU), for scripts/gate.py.

    uv run --group api python scripts/score_classifier.py --model models/<name>-onnx --split test

Writes runs/clf_<name>-onnx-int8_<split>.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scamcheck.classifier import LABELS, Classifier
from scamcheck.dataset import load_split, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    clf = Classifier(args.model, threads=4)
    splits = load_split(ROOT / "data" / "split.json")
    rows = []
    for ex in read_jsonl(ROOT / "data" / "processed" / "examples.jsonl"):
        if splits.get(ex.id) != args.split:
            continue
        probs = clf.probs(ex.text)
        rows.append(
            {
                "id": ex.id,
                "label": ex.label,
                "source": ex.source,
                "probs": [round(probs[k], 5) for k in LABELS],
            }
        )
    out = ROOT / "runs" / f"clf_{args.model.name}-int8_{args.split}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} messages -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
