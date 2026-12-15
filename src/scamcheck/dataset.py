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

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

Label = Literal["scam", "spam", "legit"]
Split = Literal["train", "dev", "test"]

SPLIT_SHARES: dict[Split, float] = {"train": 0.6, "dev": 0.2, "test": 0.2}


class Example(BaseModel):
    id: str
    text: str
    label: Label
    source: str
    lang: str = "en"
    channel: Literal["sms", "email", "chat"] = "sms"
    synthetic: bool = False


_DIGITS = re.compile(r"\d+")
_NON_WORD = re.compile(r"[^\w\s]")
_SPACE = re.compile(r"\s+")


def template_key(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = _DIGITS.sub("0", t)
    t = _NON_WORD.sub(" ", t)
    return _SPACE.sub(" ", t).strip()


def example_id(source: str, text: str) -> str:
    return hashlib.sha1(f"{source}\n{text}".encode()).hexdigest()[:12]


def dedupe(examples: Iterable[Example]) -> tuple[list[Example], int]:
    """Drop exact duplicates (same normalised text). Keeps the first; returns (kept, dropped).

    A message that appears with two different labels is dropped entirely: its label is unreliable.
    """
    by_text: dict[str, list[Example]] = defaultdict(list)
    order: list[str] = []
    for ex in examples:
        key = _SPACE.sub(" ", unicodedata.normalize("NFKC", ex.text)).strip().lower()
        if key not in by_text:
            order.append(key)
        by_text[key].append(ex)
    kept: list[Example] = []
    dropped = 0
    for key in order:
        group = by_text[key]
        if len({e.label for e in group}) > 1:
            dropped += len(group)
            continue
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
