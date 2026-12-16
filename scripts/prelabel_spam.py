"""Split the UCI "spam" class into scam and non-deceptive spam with a local model, for human review.

The UCI corpus labels prize scams ("you have won £2000, call 0906...") and ordinary marketing alike as spam.
This script asks a local model for a first label and writes:

- data/labels/uci_spam_model.jsonl: one model label per message (used for train).
- data/review/uci_spam_review.csv: dev and test messages to check by hand. Fill the human_label column
  (scam / spam / legit), then run scripts/import_review.py. Human labels always win over model labels.

    uv run python scripts/prelabel_spam.py            # needs llama-server on SCAMCHECK_LLM_URL
"""

from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scamcheck.dataset import load_split, read_jsonl
from scamcheck.llm import LLM

ROOT = Path(__file__).resolve().parents[1]

SYSTEM = """You label SMS messages for a scam-detection dataset. Choose one label:

scam: the message deceives the reader to get money, credentials, personal data, or a call or reply to a
premium-rate number. Examples: a prize or award the reader never entered that must be claimed by calling or
texting, impersonating a bank, delivery company or government agency, fake refunds, fake invoices.

spam: unsolicited but not deceptive marketing. The sender and the offer are what they appear to be,
including subscription services that state their price.

legit: not marketing at all (a personal or transactional message that was mislabelled).

Judge the message as written. Answer in JSON with a short reason."""

SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["scam", "spam", "legit"]},
        "reason": {"type": "string", "maxLength": 200},
    },
    "required": ["label", "reason"],
}


def has_human_labels(sheet: Path) -> bool:
    with sheet.open(encoding="utf-8-sig", errors="replace", newline="") as f:
        return any((row.get("human_label") or "").strip() for row in csv.DictReader(f))


def main() -> None:
    review = ROOT / "data" / "review" / "uci_spam_review.csv"
    if review.exists() and has_human_labels(review):
        sys.exit(
            f"{review.relative_to(ROOT)} already has human labels and would be overwritten. "
            "Run scripts/import_review.py, then move the sheet out of data/review/."
        )

    examples = [ex for ex in read_jsonl(ROOT / "data" / "processed" / "examples.jsonl") if ex.source == "uci"]
    # The UCI spam class, including messages a model or a person has relabelled since.
    examples = [ex for ex in examples if ex.label == "spam" or ex.label_by != "source"]
    splits = load_split(ROOT / "data" / "split.json")
    llm = LLM()
    model = llm.model_name()
    print(f"labelling {len(examples)} messages with {model}")

    def label(ex):
        return ex, llm.json(SYSTEM, ex.text, SCHEMA)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(label, examples))

    out = ROOT / "data" / "labels" / "uci_spam_model.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for ex, r in results:
            row = {"id": ex.id, "label": r["label"], "by": model, "reason": r["reason"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    review.parent.mkdir(parents=True, exist_ok=True)
    with review.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "text", "model_label", "model_reason", "human_label"])
        for ex, r in sorted(results, key=lambda p: (splits[p[0].id], p[1]["label"])):
            if splits[ex.id] in ("dev", "test"):
                w.writerow([ex.id, splits[ex.id], ex.text, r["label"], r["reason"], ""])

    counts: dict[str, int] = {}
    for _, r in results:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    print(f"model labels: {counts}")
    print(f"wrote {out.relative_to(ROOT)} and {review.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
