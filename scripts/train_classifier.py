"""M4: fine-tune a model to score how likely a message is a scam, fully or with (Q)LoRA.

    uv run --group train python scripts/train_classifier.py                       # full fine-tune, xlm-roberta-base
    uv run --group train python scripts/train_classifier.py --model Qwen/Qwen3-4B --lora 16 --4bit --lr 1e-4

The classifier is the cheap first look that runs on every message. It does not give the final verdict: the
gate (scripts/gate.py) lets a message skip the LLM agent only when every check is clean AND this score is low.

How it works, in short:
- The pretrained encoder already turns text into vectors that capture meaning, in about 100 languages.
- A small classification head (one linear layer) is added on top, mapping the vector to 3 labels.
- Full fine-tuning: every weight, the encoder's and the head's, is updated by gradient descent on our labels.
- LoRA (--lora R): the pretrained weights are frozen. Next to each chosen weight matrix W (d x k) the model
  learns two thin matrices B (d x R) and A (R x k), and uses W + (alpha / R) * B @ A. B starts at zero, so
  training starts from the pretrained model exactly. With R = 16 and d = k = 2560 that is 82k numbers to learn
  instead of 6.6M for that matrix. Only the adapters and the new classification head are trained and saved.
- QLoRA (--4bit): the frozen weights are also stored in 4 bits (NF4) instead of 16, a quarter of the memory,
  and turned back into bf16 on the fly for each multiplication. The adapters stay in full precision.
- Scams are rare in the data (about 1 in 7), so the loss weighs each class by how rare it is. Without this the
  model learns that "legit" is almost always right.

Writes the model to models/<name>/ and the dev scores to runs/clf_<name>_dev.jsonl. The test split is not
touched.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

# Optimised "hub kernels" need Triton, which has no Windows build: use the plain PyTorch layers.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from scamcheck.dataset import load_split, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["legit", "spam", "scam"]  # index 2 is the score the gate reads


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(rows: list, tokenizer, max_len: int, batch_size: int, shuffle: bool) -> DataLoader:
    """Tokenise on the fly: text -> token ids, padded to the longest message in the batch, cut at max_len."""

    def collate(chunk):
        enc = tokenizer(
            [ex.text for ex in chunk], truncation=True, max_length=max_len, padding=True, return_tensors="pt"
        )
        enc["labels"] = torch.tensor([LABELS.index(ex.label) for ex in chunk])
        return enc

    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, loader, device) -> list[list[float]]:
    model.eval()  # turns off dropout, so the same input always gives the same output
    probs = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch).logits
        probs += torch.softmax(logits.float(), dim=-1).tolist()  # logits -> probabilities that sum to 1
    return probs


def dev_report(rows: list, probs: list[list[float]]) -> dict[str, float]:
    """Ranking quality of the scam score: if every scam must score above the threshold, how many legit do too?"""
    scam = sorted(p[2] for ex, p in zip(rows, probs, strict=True) if ex.label == "scam")
    legit = [p[2] for ex, p in zip(rows, probs, strict=True) if ex.label == "legit"]
    out = {}
    for keep in (1.0, 0.99, 0.95):  # share of scams the threshold must keep above it
        t = scam[math.floor((1 - keep) * len(scam))]
        out[f"legit_above_t@{keep:.0%}scams"] = sum(x >= t for x in legit) / len(legit)
    acc = sum(LABELS[max(range(3), key=p.__getitem__)] == ex.label for ex, p in zip(rows, probs, strict=True))
    out["accuracy"] = acc / len(rows)
    return out


def load_model(args, tokenizer):
    kwargs = {"num_labels": len(LABELS), "dtype": torch.bfloat16 if args.lora else torch.float32}
    if args.four_bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",  # 4-bit levels spaced for normally distributed weights
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,  # also compress the per-block scales
        )
        kwargs["device_map"] = {"": 0}
    model = AutoModelForSequenceClassification.from_pretrained(args.model, **kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id  # decoders read the last real token, so they must know
    if not args.four_bit:
        model.to("cuda")
    if not args.lora:
        return model

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if args.four_bit:
        # Gradient checkpointing: recompute activations in the backward pass instead of storing them all.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    config = LoraConfig(
        task_type="SEQ_CLS",
        r=args.lora,
        lora_alpha=2 * args.lora,  # scale alpha / r = 2: a common default
        lora_dropout=0.05,
        # Adapters on every projection in attention and in the feed-forward blocks.
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )  # task_type SEQ_CLS also trains and saves the new classification head ("score") in full
    return get_peft_model(model, config)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument(
        "--lr", type=float, default=2e-5, help="small: the pretrained weights should move only a little"
    )
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128, help="tokens; SMS rarely need more")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--lora", type=int, metavar="R", help="train LoRA adapters of rank R instead of every weight"
    )
    ap.add_argument(
        "--4bit", dest="four_bit", action="store_true", help="QLoRA: keep the frozen weights in 4 bits"
    )
    args = ap.parse_args()
    set_seed(args.seed)
    device = "cuda"

    examples = read_jsonl(ROOT / "data" / "processed" / "examples.jsonl")
    splits = load_split(ROOT / "data" / "split.json")
    train = [ex for ex in examples if splits.get(ex.id) == "train"]
    dev = [ex for ex in examples if splits.get(ex.id) == "dev"]
    counts = Counter(ex.label for ex in train)
    print(f"train {dict(counts)}, dev {len(dev)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:  # decoder models often have none; padding is masked out anyway
        tokenizer.pad_token = tokenizer.eos_token
    model = load_model(args, tokenizer)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"{args.model}: {total / 1e6:.0f}M parameters, {trainable / 1e6:.2f}M trainable ({trainable / total:.2%})"
    )

    # Class weights: inverse frequency, so each class contributes about equally to the loss.
    weights = torch.tensor([len(train) / (len(LABELS) * counts[name]) for name in LABELS], device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    train_loader = batches(train, tokenizer, args.max_len, args.batch_size, shuffle=True)
    dev_loader = batches(dev, tokenizer, args.max_len, 64, shuffle=False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )
    steps = len(train_loader) * args.epochs
    # Warm-up: start with a tiny learning rate so the random new head does not wreck the pretrained weights,
    # then decay linearly to zero.
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

    name = args.model.rsplit("/", 1)[-1] + (f"-lora{args.lora}" if args.lora else "")
    out_dir = ROOT / "models" / name
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()  # dropout on: randomly silences some units so the model cannot memorise the data
        start, loss_sum = time.perf_counter(), 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):  # half-precision maths: faster, less memory
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            loss.backward()  # gradients: how each weight should change to lower the loss
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )  # cap rare huge steps
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            loss_sum += loss.item()
        probs = predict(model, dev_loader, device)
        report = dev_report(dev, probs)
        print(
            f"epoch {epoch}: train loss {loss_sum / len(train_loader):.4f}, {time.perf_counter() - start:.0f}s, "
            + ", ".join(f"{k} {v:.3f}" for k, v in report.items())
        )
        # Keep the epoch whose score lets the fewest legit messages through when 99% of scams must be caught.
        key = report["legit_above_t@99%scams"]
        if best is None or key < best:
            best = key
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            rows = [
                {"id": ex.id, "label": ex.label, "source": ex.source, "probs": [round(x, 5) for x in p]}
                for ex, p in zip(dev, probs, strict=True)
            ]
            (ROOT / "runs" / f"clf_{name}_dev.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )
            print(f"  saved to models/{name}")
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
