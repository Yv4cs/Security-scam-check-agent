"""Labelled messages for training and evaluation, and a fixed, leak-free split.

Labels:
- ``scam``:  tries to take money, credentials or personal data by deception (smishing, phishing, fake
  prizes, impersonation).
- ``spam``:  unsolicited marketing that is not deceptive.
- ``legit``: everything else.

Public SMS corpora repeat the same template with different numbers ("you have won £2000 ... call 0906...").
If one copy lands in train and another in test, the test score is inflated. Messages are therefore grouped
by a template key (lowercase, digit runs collapsed, punctuation removed) and a whole group always goes to
the same split.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

Label = Literal["scam", "spam", "legit"]
Split = Literal["train", "dev", "test"]
LABELS: tuple[Label, ...] = ("scam", "spam", "legit")

SPLIT_SHARES: dict[Split, float] = {"train": 0.6, "dev": 0.2, "test": 0.2}


class Example(BaseModel):
    id: str
    text: str
    label: Label
    source: str
    lang: str = "en"
    channel: Literal["sms", "email", "chat"] = "sms"
    synthetic: bool = False
    # Who set the label: the original corpus, a local model (train only) or a person.
    label_by: Literal["source", "model", "human"] = "source"


_DIGITS = re.compile(r"\d+")
_NON_WORD = re.compile(r"[^\w\s]")
_SPACE = re.compile(r"\s+")


def text_key(text: str) -> str:
    """Key under which two messages count as the same text: case and spacing are ignored."""
    return _SPACE.sub(" ", unicodedata.normalize("NFKC", text)).strip().lower()


def template_key(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = _DIGITS.sub("0", t)
    t = _NON_WORD.sub(" ", t)
    return _SPACE.sub(" ", t).strip()


def example_id(source: str, text: str) -> str:
    return hashlib.sha1(f"{source}\n{text}".encode()).hexdigest()[:12]


def dedupe(
    examples: Iterable[Example], rank: Callable[[str], int] = lambda source: 0
) -> tuple[list[Example], int]:
    """Drop exact duplicates (same normalised text); returns (kept, dropped).

    When every copy has the same label, the first copy is kept, so ids stay stable. When copies disagree,
    the copy from the most trusted source (highest ``rank``) wins: a corpus that relabelled another one by
    hand beats the original. If the most trusted copies disagree among themselves, the message is dropped
    entirely: its label is unreliable.
    """
    by_text: dict[str, list[Example]] = defaultdict(list)
    order: list[str] = []
    for ex in examples:
        key = text_key(ex.text)
        if key not in by_text:
            order.append(key)
        by_text[key].append(ex)
    kept: list[Example] = []
    dropped = 0
    for key in order:
        group = by_text[key]
        if len({e.label for e in group}) > 1:
            top = max(rank(e.source) for e in group)
            trusted = [e for e in group if rank(e.source) == top]
            if len({e.label for e in trusted}) > 1:
                dropped += len(group)
                continue
            group = trusted + [e for e in group if e not in trusted]
        kept.append(group[0])
        dropped += len(group) - 1
    return kept, dropped


def _bucket(key: str) -> float:
    """Deterministic number in [0, 1) for a group key, independent of Python's hash seed."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0x1_0000_0000


def assign_splits(examples: list[Example]) -> dict[str, Split]:
    """Stratified by (source, label), grouped by template: no template crosses splits."""
    group_of: dict[str, str] = {}
    strata: dict[tuple[str, str], set[str]] = defaultdict(set)
    group_labels: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for ex in examples:
        g = template_key(ex.text)
        group_of[ex.id] = g
        group_labels[g].add((ex.source, ex.label))
    for g, strats in group_labels.items():
        strata[min(strats)].add(g)  # a group spanning strata is placed once, by its first stratum

    split_of_group: dict[str, Split] = {}
    cut_dev = SPLIT_SHARES["train"]
    cut_test = cut_dev + SPLIT_SHARES["dev"]
    for groups in strata.values():
        ordered = sorted(groups, key=_bucket)
        n = len(ordered)
        for i, g in enumerate(ordered):
            pos = i / n
            split_of_group[g] = "train" if pos < cut_dev else "dev" if pos < cut_test else "test"
    return {ex.id: split_of_group[group_of[ex.id]] for ex in examples}


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(row.model_dump_json() + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[Example]:
    with path.open(encoding="utf-8") as f:
        return [Example.model_validate_json(line) for line in f if line.strip()]


def load_split(path: Path) -> dict[str, Split]:
    return json.loads(path.read_text(encoding="utf-8"))["splits"]


def read_labels(path: Path) -> dict[str, Label]:
    """id -> label from a JSONL file of {"id": ..., "label": ...} rows. A missing file gives no labels."""
    if not path.exists():
        return {}
    out: dict[str, Label] = {}
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("label") not in LABELS:
                raise ValueError(f"{path.name}:{n}: label must be one of {', '.join(LABELS)}")
            out[row["id"]] = row["label"]
    return out


def write_labels(path: Path, labels: dict[str, Label]) -> None:
    """Only ids and labels, sorted by id: no message text, and diffs stay small."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for id_, label in sorted(labels.items()):
            f.write(json.dumps({"id": id_, "label": label}) + "\n")


def apply_labels(
    examples: Iterable[Example],
    splits: dict[str, Split],
    human: dict[str, Label],
    model: dict[str, Label],
) -> list[Example]:
    """Relabel examples. A human label always wins. A model label is used only in train: dev and test
    scores must rest on labels a person has checked."""
    out = []
    for ex in examples:
        if ex.id in human:
            ex = ex.model_copy(update={"label": human[ex.id], "label_by": "human"})
        elif ex.id in model and splits.get(ex.id) == "train":
            ex = ex.model_copy(update={"label": model[ex.id], "label_by": "model"})
        out.append(ex)
    return out


@dataclass
class Review:
    labels: dict[str, Label] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    recovered: int = 0  # rows whose id was damaged (e.g. by a spreadsheet) and were matched by their text
    blank: int = 0


def parse_review(sheet: str, examples: Iterable[Example]) -> Review:
    """Read a review sheet with columns id, text and human_label. A blank human_label is not reviewed yet.

    Spreadsheet programs turn ids such as 087881356340 or 55e556587590 into numbers, so a row whose id is
    unknown is matched by its text instead.
    """
    review = Review()
    first_line = sheet.split("\n", 1)[0]
    # Some spreadsheet locales save CSV with semicolons.
    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    reader = csv.DictReader(io.StringIO(sheet), delimiter=delimiter)
    missing = {"id", "text", "human_label"} - set(reader.fieldnames or [])
    if missing:
        review.problems.append(f"missing column(s): {', '.join(sorted(missing))}")
        return review

    by_id = {ex.id: ex for ex in examples}
    by_text = {text_key(ex.text): ex.id for ex in by_id.values()}
    for row in reader:
        line = reader.line_num
        value = (row["human_label"] or "").strip().lower()
        if not value:
            review.blank += 1
            continue
        if value not in LABELS:
            review.problems.append(f"line {line}: '{value}' is not one of {', '.join(LABELS)}")
            continue
        id_ = (row["id"] or "").strip()
        if id_ not in by_id:
            id_ = by_text.get(text_key(row["text"] or ""), "")
            if not id_:
                review.problems.append(f"line {line}: neither the id nor the text matches a known message")
                continue
            review.recovered += 1
        if review.labels.get(id_, value) != value:
            review.problems.append(f"line {line}: {id_} already has the label '{review.labels[id_]}'")
            continue
        review.labels[id_] = value  # type: ignore[assignment]
    return review
