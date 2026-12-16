"""Import hand-checked labels from review sheets into data/human_labels.jsonl.

Fill the human_label column of a sheet in data/review/ with scam, spam or legit (leave it blank to skip a
row), save it as CSV UTF-8, then:

    uv run python scripts/import_review.py
    uv run python scripts/build_dataset.py

data/human_labels.jsonl holds only ids and labels, so it is safe to commit. Labels already in it are kept;
a sheet that gives a row a different label replaces it, and the change is listed. Nothing is written if any
sheet has a problem.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from scamcheck.dataset import (
    LABELS,
    load_split,
    parse_review,
    read_jsonl,
    read_labels,
    write_labels,
)

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "data" / "review"
HUMAN = ROOT / "data" / "human_labels.jsonl"
MODEL_LABELS = ROOT / "data" / "labels"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheets", nargs="*", type=Path, help="review sheets (default: every CSV in data/review/)")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args()

    sheets = args.sheets or sorted(REVIEW.glob("*.csv"))
    if not sheets:
        sys.exit(f"no review sheets found in {REVIEW.relative_to(ROOT)}")
    examples = read_jsonl(ROOT / "data" / "processed" / "examples.jsonl")
    splits = load_split(ROOT / "data" / "split.json")

    imported: dict[str, str] = {}
    failed = False
    for sheet in sheets:
        try:
            content = sheet.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            print(f"{sheet.name}: not UTF-8. Save it again as 'CSV UTF-8 (comma delimited)'.")
            failed = True
            continue
        review = parse_review(content, examples)
        for problem in review.problems:
            print(f"{sheet.name}: {problem}")
        for id_, label in review.labels.items():
            if imported.get(id_, label) != label:
                print(f"{sheet.name}: {id_} is '{label}' here but '{imported[id_]}' in another sheet")
                failed = True
            imported[id_] = label
        failed |= bool(review.problems)
        note = f", {review.recovered} matched by text" if review.recovered else ""
        print(f"{sheet.name}: {len(review.labels)} labelled, {review.blank} still blank{note}")
    if failed:
        sys.exit("\nnothing written: fix the rows above and run again")

    human = read_labels(HUMAN)
    changed = {
        id_: (human[id_], label) for id_, label in imported.items() if id_ in human and human[id_] != label
    }
    added = sum(id_ not in human for id_ in imported)
    for id_, (old, new) in sorted(changed.items()):
        print(f"changed {id_}: {old} -> {new}")
    human.update(imported)  # type: ignore[arg-type]

    # How far the model labels used for train can be trusted, measured on rows a person has checked.
    model: dict[str, str] = {}
    for path in sorted(MODEL_LABELS.glob("*.jsonl")):
        model.update(read_labels(path))
    pairs = Counter((model[id_], label) for id_, label in human.items() if id_ in model)
    if pairs:
        total = sum(pairs.values())
        agree = sum(n for (m, h), n in pairs.items() if m == h)
        print(f"\nmodel vs human on {total} checked messages: {100 * agree / total:.1f}% agree")
        print("model \\ human".ljust(15) + "".join(f"{lab:>7}" for lab in LABELS))
        for m in LABELS:
            print(f"{m:<15}" + "".join(f"{pairs[(m, h)]:>7}" for h in LABELS))

    by_split = Counter((splits.get(id_, "unknown"), label) for id_, label in human.items())
    print(f"\n{'split':<8}" + "".join(f"{lab:>7}" for lab in LABELS))
    for split in ("train", "dev", "test"):
        print(f"{split:<8}" + "".join(f"{by_split[(split, lab)]:>7}" for lab in LABELS))

    if args.dry_run:
        print(f"\ndry run: {added} new and {len(changed)} changed labels not written")
        return
    write_labels(HUMAN, human)  # type: ignore[arg-type]
    print(f"\nwrote {HUMAN.relative_to(ROOT)}: {len(human)} labels ({added} new, {len(changed)} changed)")
    print("next: uv run python scripts/build_dataset.py")


if __name__ == "__main__":
    main()
