"""Build data/processed/examples.jsonl and the fixed split in data/split.json.

Sources (all optional except UCI; a missing source is reported, not fatal):

- UCI SMS Spam Collection (Almeida & Hidalgo 2011), CC BY 4.0, downloaded automatically.
- SMS Phishing Dataset (Mishra & Soni 2022), CC BY 4.0. Its host blocks scripted downloads: download
  Dataset_5971.zip by hand from https://data.mendeley.com/datasets/f45bkkt8pr/1 into data/raw/mishra/.
- Hand-written cases in data/handwritten/*.jsonl (one Example per line, without "id").
- Synthetic cases in data/synthetic/*.jsonl (scripts/generate_synthetic.py), tagged synthetic=True so
  results can be reported with and without them.

Mishra & Soni is largely built on UCI and relabels part of its spam class as smishing. A text that two
sources label differently keeps the more trusted label (see source_rank); one the most trusted source
labels both ways is dropped.

Every archive is checked against a SHA-256 before it is opened. The split is written once; re-running
with an existing data/split.json keeps every assignment it already holds and only places new examples.

Labels are then corrected, after the split is fixed so that relabelling never moves a message:

- data/human_labels.jsonl (from scripts/import_review.py) wins everywhere.
- data/labels/*.jsonl (from a local model, e.g. scripts/prelabel_spam.py) is used in train only.

    uv run python scripts/build_dataset.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from scamcheck.dataset import (
    Example,
    apply_labels,
    assign_splits,
    dedupe,
    example_id,
    read_labels,
    template_key,
    write_jsonl,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
HANDWRITTEN = ROOT / "data" / "handwritten"
SYNTHETIC = ROOT / "data" / "synthetic"
OUT = ROOT / "data" / "processed" / "examples.jsonl"
SPLIT = ROOT / "data" / "split.json"
HUMAN_LABELS = ROOT / "data" / "human_labels.jsonl"
MODEL_LABELS = ROOT / "data" / "labels"

UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
UCI_SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
MISHRA_SHA256 = "9bbf3188fdad81495d8e82825648b9b63b53fc86841a3d26c02629990b233cc3"


def source_rank(source: str) -> int:
    """Which copy wins when sources label the same text differently. Mishra & Soni relabelled part of the
    UCI spam class as smishing by hand; hand-written cases are ours and checked."""
    if source.startswith("handwritten:"):
        return 2
    return {"mishra": 1}.get(source, 0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path: Path, expected: str) -> Path:
    actual = sha256(path)
    if actual != expected:
        sys.exit(f"{path}: SHA-256 {actual} does not match the expected {expected}. Delete it and retry.")
    return path


def load_uci() -> list[Example]:
    path = RAW / "uci" / "smsspam.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {UCI_URL}")
        urllib.request.urlretrieve(UCI_URL, path)
    with zipfile.ZipFile(checked(path, UCI_SHA256)) as z:
        raw = z.read("SMSSpamCollection").decode("utf-8", errors="replace")
    out = []
    for line in raw.splitlines():
        label, _, text = line.partition("\t")
        if not text.strip():
            continue
        mapped = "legit" if label == "ham" else "spam"
        out.append(Example(id=example_id("uci", text), text=text, label=mapped, source="uci"))
    return out


_MISHRA_LABELS = {"ham": "legit", "spam": "spam", "smishing": "scam"}


def load_mishra() -> list[Example]:
    path = RAW / "mishra" / "Dataset_5971.zip"
    if not path.exists():
        print(f"skipped Mishra & Soni: {path.relative_to(ROOT)} not found (see the docstring)")
        return []
    out = []
    with zipfile.ZipFile(checked(path, MISHRA_SHA256)) as z:
        for name in z.namelist():
            if not name.lower().endswith(".csv"):
                continue
            data = z.read(name)
            try:
                text_io = io.StringIO(data.decode("utf-8-sig"))
            except UnicodeDecodeError:
                text_io = io.StringIO(data.decode("latin-1"))
            for row in csv.DictReader(text_io):
                row = {k.strip().upper(): (v or "") for k, v in row.items() if k}
                label = _MISHRA_LABELS.get(row.get("LABEL", "").strip().lower())
                text = row.get("TEXT", "").strip()
                if label and text:
                    out.append(
                        Example(id=example_id("mishra", text), text=text, label=label, source="mishra")
                    )
    return out


def load_jsonl_dir(folder: Path, kind: str, synthetic: bool) -> list[Example]:
    """One Example per line, without "id". Extra fields (e.g. a synthetic case's dimensions) are ignored."""
    out = []
    for path in sorted(folder.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                row.setdefault("source", f"{kind}:{path.stem}")
                row["synthetic"] = synthetic
                row["id"] = example_id(row["source"], row["text"])
                try:
                    out.append(Example.model_validate(row))
                except ValueError as e:
                    sys.exit(f"{path.name}:{n}: {e}")
    return out


def main() -> None:
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    loaded = (
        load_uci()
        + load_mishra()
        + load_jsonl_dir(HANDWRITTEN, "handwritten", synthetic=False)
        + load_jsonl_dir(SYNTHETIC, "synthetic", synthetic=True)
    )
    examples, dropped = dedupe(loaded, rank=source_rank)
    print(f"loaded {len(loaded)}, removed {dropped} duplicates or conflicting labels, kept {len(examples)}")

    existing: dict[str, str] = {}
    if SPLIT.exists():
        existing = json.loads(SPLIT.read_text(encoding="utf-8"))["splits"]
    fresh = assign_splits(examples)
    # A new message whose template already sits in a split joins that split, so templates never cross. This
    # also covers a copy that replaced an older one during dedupe: it takes the old copy's place.
    known = {template_key(ex.text): existing[ex.id] for ex in loaded if ex.id in existing}
    splits = {
        ex.id: existing.get(ex.id) or known.get(template_key(ex.text)) or fresh[ex.id] for ex in examples
    }

    human = read_labels(HUMAN_LABELS)
    model = {}
    for path in sorted(MODEL_LABELS.glob("*.jsonl")):
        model.update(read_labels(path))
    ids = {ex.id for ex in examples}
    for name, labels in (("human", human), ("model", model)):
        unused = len(labels.keys() - ids)
        if unused:
            print(
                f"{unused} {name} labels unused: their message left the dataset or a trusted source labels it"
            )
    examples = apply_labels(examples, splits, human, model)
    by = Counter(ex.label_by for ex in examples)
    print(
        f"labels: {by['human']} by a person, {by['model']} by a model (train only), {by['source']} as published"
    )

    write_jsonl(OUT, examples)
    SPLIT.write_text(
        json.dumps({"version": 1, "splits": dict(sorted(splits.items()))}, indent=0) + "\n", encoding="utf-8"
    )

    table = Counter((ex.source, ex.label, splits[ex.id]) for ex in examples)
    print(f"\n{'source':<28}{'label':<8}{'train':>7}{'dev':>7}{'test':>7}")
    for source, label in sorted({(s, lab) for s, lab, _ in table}):
        counts = [table[(source, label, sp)] for sp in ("train", "dev", "test")]
        print(f"{source:<28}{label:<8}" + "".join(f"{c:>7}" for c in counts))
    print(f"\nwrote {OUT.relative_to(ROOT)} and {SPLIT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
