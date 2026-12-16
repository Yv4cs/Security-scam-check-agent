"""The fast first look: a fine-tuned encoder, exported to ONNX int8, scoring how much a message reads like a scam.

Runs on a CPU with onnxruntime and the standalone tokenizers library, without PyTorch or transformers, so the
same files can later run in a browser (onnxruntime-web). Built by scripts/train_classifier.py or
scripts/distill.py, then scripts/export_onnx.py.

The score is internal: it decides whether a message needs the LLM agent (see pipeline.py) and is never shown
to the person, so it cannot be used to tune a scam message until it passes.
"""

from __future__ import annotations

from pathlib import Path

LABELS = ["legit", "spam", "scam"]  # the order the classifier was trained with
MAX_TOKENS = 128


class Classifier:
    def __init__(self, model_dir: Path, file: str = "model.int8.onnx", threads: int = 1):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._tokenizer.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self._session = ort.InferenceSession(str(model_dir / file), opts, providers=["CPUExecutionProvider"])

    def probs(self, text: str) -> dict[str, float]:
        import numpy as np

        enc = self._tokenizer.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        (logits,) = self._session.run(None, {"input_ids": ids, "attention_mask": mask})
        e = np.exp(logits[0] - logits[0].max())
        p = e / e.sum()
        return {label: float(x) for label, x in zip(LABELS, p, strict=True)}

    def scam_score(self, text: str) -> float:
        return self.probs(text)["scam"]
