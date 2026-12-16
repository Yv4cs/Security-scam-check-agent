"""M4 step 3: distil the QLoRA teacher into the small student that can run on a CPU.

    uv run --group train python scripts/distill.py --mode teacher   # pool labelled by the teacher's soft scores
    uv run --group train python scripts/distill.py --mode hard      # control: same pool, its construction labels

Knowledge distillation: a big, slow, accurate model (the teacher, Qwen3-4B + LoRA) scores messages the student
has never seen, and the small, fast model (the student, xlm-roberta-base) learns to reproduce those scores.
The teacher's scores are softened with a temperature T: instead of "scam 0.999", the student sees how much a
message also looks like spam or like a genuine alert. Those near-misses carry more information than a hard
label, which is the point of distilling.

The pool must be data the teacher was not trained on, or its scores only repeat the training labels: here, a
fresh batch of synthetic messages (scripts/generate_synthetic.py --out data/interim/distill_pool.jsonl).
The student also trains on the labelled train split, with hard labels, exactly as in train_classifier.py.

--mode hard is the control: same student, same pool, but with the labels the pool was built with. If the
teacher-labelled student is not better than this one, the gain came from more data, not from the teacher.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # see train_classifier.py

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from train_classifier import LABELS, dev_report, predict, set_seed
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from scamcheck.dataset import load_split, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def teacher_logits(pool: list[dict], teacher_dir: Path, base: str, cache: Path) -> list[list[float]]:
    """Score the pool with the teacher once; the scores are cached because the teacher is slow to load."""
    if cache.exists():
        rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()]
        if [r["text"] for r in rows] == [p["text"] for p in pool]:
            return [r["logits"] for r in rows]
    from peft import PeftModel
    from transformers import BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(teacher_dir)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(LABELS), quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(model, teacher_dir)  # the frozen base plus the trained adapters
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(pool), 32):
            enc = tokenizer(
                [p["text"] for p in pool[i : i + 32]],
                truncation=True,
                max_length=128,
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            out += model(**enc).logits.float().tolist()
    cache.write_text(
        "".join(
            json.dumps({"text": p["text"], "logits": lg}) + "\n" for p, lg in zip(pool, out, strict=True)
        ),
        encoding="utf-8",
    )
    del model
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["teacher", "hard"], default="teacher")
    ap.add_argument("--teacher", type=Path, default=ROOT / "models" / "Qwen3-4B-lora16")
    ap.add_argument("--teacher-base", default="Qwen/Qwen3-4B")
    ap.add_argument("--pool", type=Path, default=ROOT / "data" / "interim" / "distill_pool.jsonl")
    ap.add_argument("--student", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--temperature", type=float, default=2.0, help="softens the teacher's scores")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", help="output name under models/ (default: <student>-distill-<mode>)")
    args = ap.parse_args()
    set_seed(args.seed)
    T = args.temperature

    examples = read_jsonl(ROOT / "data" / "processed" / "examples.jsonl")
    splits = load_split(ROOT / "data" / "split.json")
    train = [ex for ex in examples if splits.get(ex.id) == "train"]
    dev = [ex for ex in examples if splits.get(ex.id) == "dev"]
    pool = [json.loads(line) for line in args.pool.read_text(encoding="utf-8").splitlines() if line.strip()]
    # A pool message identical to one in the dataset would leak dev or test text into training.
    known = {ex.text for ex in examples}
    dropped = sum(p["text"] in known for p in pool)
    pool = [p for p in pool if p["text"] not in known]
    print(f"dropped {dropped} pool messages already in the dataset")
    print(f"train {len(train)}, pool {len(pool)} {dict(Counter(p['label'] for p in pool))}, dev {len(dev)}")

    # Every item gets a target distribution over the labels: one-hot for a hard label, softened teacher scores
    # for a soft one. The loss below handles both the same way.
    items = [
        (ex.text, F.one_hot(torch.tensor(LABELS.index(ex.label)), len(LABELS)).float(), False) for ex in train
    ]
    if args.mode == "teacher":
        logits = teacher_logits(pool, args.teacher, args.teacher_base, ROOT / "runs" / "teacher_pool.jsonl")
        agree = sum(
            LABELS[max(range(3), key=lg.__getitem__)] == p["label"]
            for p, lg in zip(pool, logits, strict=True)
        )
        print(f"teacher agrees with the pool's construction labels on {agree}/{len(pool)}")
        items += [
            (p["text"], torch.softmax(torch.tensor(lg) / T, dim=-1), True)
            for p, lg in zip(pool, logits, strict=True)
        ]
    else:
        items += [
            (p["text"], F.one_hot(torch.tensor(LABELS.index(p["label"])), 3).float(), False) for p in pool
        ]

    counts = Counter(int(t.argmax()) for _, t, _ in items)
    weights = torch.tensor([len(items) / (3 * counts[c]) for c in range(3)], device="cuda")

    tokenizer = AutoTokenizer.from_pretrained(args.student)
    model = AutoModelForSequenceClassification.from_pretrained(args.student, num_labels=3).to("cuda")

    def collate(chunk):
        enc = tokenizer(
            [c[0] for c in chunk], truncation=True, max_length=128, padding=True, return_tensors="pt"
        )
        enc["targets"] = torch.stack([c[1] for c in chunk])
        enc["soft"] = torch.tensor([c[2] for c in chunk])
        return enc

    loader = DataLoader(items, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(
        dev,
        batch_size=64,
        collate_fn=lambda ch: tokenizer(
            [ex.text for ex in ch], truncation=True, max_length=128, padding=True, return_tensors="pt"
        ),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

    name = args.name or args.student.rsplit("/", 1)[-1] + f"-distill-{args.mode}"
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, loss_sum = time.perf_counter(), 0.0
        for batch in loader:
            batch = {k: v.to("cuda") for k, v in batch.items()}
            targets, soft = batch.pop("targets"), batch.pop("soft")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**batch).logits.float()
            # Soft items: the student is also softened by T, and the loss is scaled by T^2 so its gradients
            # keep the same size as the hard items' (Hinton et al., 2015). Hard items: plain cross-entropy.
            scale = torch.where(soft, T, 1.0).unsqueeze(1)
            per_item = -(targets * F.log_softmax(logits / scale, dim=-1)).sum(-1) * scale.squeeze(1) ** 2
            loss = (per_item * weights[targets.argmax(-1)]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            loss_sum += loss.item()
        probs = predict(model, dev_loader, "cuda")
        report = dev_report(dev, probs)
        print(
            f"epoch {epoch}: train loss {loss_sum / len(loader):.4f}, {time.perf_counter() - start:.0f}s, "
            + ", ".join(f"{k} {v:.3f}" for k, v in report.items())
        )
        key = report["legit_above_t@99%scams"]
        if best is None or key < best:
            best = key
            model.save_pretrained(ROOT / "models" / name)
            tokenizer.save_pretrained(ROOT / "models" / name)
            rows = [
                {"id": ex.id, "label": ex.label, "source": ex.source, "probs": [round(x, 5) for x in p]}
                for ex, p in zip(dev, probs, strict=True)
            ]
            (ROOT / "runs" / f"clf_{name}_dev.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )
            print(f"  saved to models/{name}")


if __name__ == "__main__":
    main()
