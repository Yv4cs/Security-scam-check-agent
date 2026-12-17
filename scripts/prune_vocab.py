"""Shrink the classifier by cutting its vocabulary to what English and Vietnamese messages use.

    uv run --group train python scripts/prune_vocab.py --model models/<name> --keep 40000
    uv run --group train python scripts/export_onnx.py --model models/<name>-vocab40k

XLM-R carries 250,002 sentencepiece pieces for about 100 languages, and its embedding table (250,002 x 768) is
192M of its 278M parameters. This app reads English and Vietnamese, so most rows are never used.

Kept:
- the special tokens and every single-character piece, so any text still tokenizes (into shorter pieces at
  worst) and never falls to <unk> more often than before;
- every piece used by the train split and the synthetic distillation pool;
- the --keep pieces most used in English and Vietnamese Wikipedia (half each), counted over one shard of each
  language in data/raw/wikipedia/ (wikimedia/wikipedia on Hugging Face, CC BY-SA). Only counts are used: no
  text from it goes into the model or the repository.

The sentencepiece scores are the original model's, so a message whose pieces were all kept is tokenized exactly
as before. The transformer is unchanged and nothing is retrained. Dev text is only measured, never used to
choose; test text is not read.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scamcheck.dataset import load_split, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
WIKI = ROOT / "data" / "raw" / "wikipedia"
POOL = ROOT / "data" / "interim" / "distill_pool.jsonl"
WIKI_CHARS = 40_000_000  # per language: enough for stable counts of the pieces that matter


def wiki_counts(tok: Tokenizer, lang: str) -> Counter[int]:
    # Streamed in small batches: one encode_batch over 40M characters holds every piece string and offset at
    # once and runs out of memory.
    counts: Counter[int] = Counter()
    total = 0
    for batch in pq.ParquetFile(WIKI / f"{lang}.parquet").iter_batches(batch_size=256, columns=["text"]):
        texts = batch.column("text").to_pylist()
        for enc in tok.encode_batch(texts):
            counts.update(enc.ids)
        total += sum(len(t) for t in texts)
        if total >= WIKI_CHARS:
            break
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True, help="a fine-tuned model directory (PyTorch)")
    ap.add_argument(
        "--keep", type=int, default=40000, help="Latin-script pieces to keep, most probable first"
    )
    args = ap.parse_args()
    out = args.model.with_name(f"{args.model.name}-vocab{args.keep // 1000}k")

    spec = json.loads((args.model / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = spec["model"]["vocab"]  # [piece, log probability], indexed by token id
    specials = {t["id"] for t in spec["added_tokens"]}
    singles = {i for i, (p, _) in enumerate(vocab) if len(p.replace("▁", "")) <= 1}
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tok.no_truncation()
    splits = load_split(ROOT / "data" / "split.json")
    examples = read_jsonl(ROOT / "data" / "processed" / "examples.jsonl")
    train = [ex.text for ex in examples if splits.get(ex.id) == "train"]
    pool = [
        json.loads(line)["text"] for line in POOL.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    task = {i for enc in tok.encode_batch(train + pool) for i in enc.ids}
    wiki = set()
    for lang in ("en", "vi"):
        wiki |= {i for i, _ in wiki_counts(tok, lang).most_common(args.keep // 2)}
    kept = sorted(specials | singles | task | wiki)
    new_id = {old: new for new, old in enumerate(kept)}
    print(
        f"keeping {len(kept)} of {len(vocab)} pieces: {len(singles)} single characters, {len(task)} from train "
        f"and the pool, {len(wiki)} from Wikipedia"
    )

    spec["model"]["vocab"] = [vocab[i] for i in kept]
    spec["model"]["unk_id"] = new_id[spec["model"]["unk_id"]]
    for t in spec["added_tokens"]:
        t["id"] = new_id[t["id"]]
    for special in spec["post_processor"].get("special_tokens", {}).values():
        special["ids"] = [new_id[i] for i in special["ids"]]

    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    old = model.get_input_embeddings().weight.data
    emb = torch.nn.Embedding(len(kept), old.shape[1], padding_idx=new_id[model.config.pad_token_id])
    emb.weight.data = old[torch.tensor(kept)].clone()
    model.set_input_embeddings(emb)
    model.config.vocab_size = len(kept)
    for key in ("pad_token_id", "bos_token_id", "eos_token_id"):
        if getattr(model.config, key, None) is not None:
            setattr(model.config, key, new_id[getattr(model.config, key)])
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    (out / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    AutoTokenizer.from_pretrained(out)  # fails here if the tokenizer files do not load together
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        if (args.model / name).exists():
            (out / name).write_text((args.model / name).read_text(encoding="utf-8"), encoding="utf-8")

    # How many dev messages tokenize exactly as before (same pieces, mapped to the new ids)?
    after = Tokenizer.from_file(str(out / "tokenizer.json"))
    dev = [ex.text for ex in examples if splits.get(ex.id) == "dev"]
    same = sum([new_id.get(i, -1) for i in tok.encode(t).ids] == after.encode(t).ids for t in dev)
    params = sum(p.numel() for p in model.parameters())
    print(f"dev messages tokenized as before: {same}/{len(dev)}; parameters {params / 1e6:.0f}M; wrote {out}")


if __name__ == "__main__":
    main()
