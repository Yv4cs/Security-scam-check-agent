"""Scores for a set of verdicts against labels.

The headline number is the miss rate: the share of scams answered NO_RED_FLAGS_FOUND. A missed scam can cost
someone their savings; a false alarm costs them a phone call to their bank.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from scamcheck.models import Verdict


@dataclass
class Scores:
    n_scam: int = 0
    scam_missed: int = 0  # scam -> NO_RED_FLAGS_FOUND
    scam_flagged_scam: int = 0  # scam -> SCAM
    n_legit: int = 0
    legit_false_scam: int = 0  # legit -> SCAM
    legit_suspicious: int = 0  # legit -> SUSPICIOUS
    n_spam: int = 0
    spam_flagged: int = 0  # spam -> SCAM or SUSPICIOUS

    @staticmethod
    def _rate(a: int, b: int) -> float | None:
        return a / b if b else None

    @property
    def miss_rate(self) -> float | None:
        return self._rate(self.scam_missed, self.n_scam)

    @property
    def scam_recall_strict(self) -> float | None:
        return self._rate(self.scam_flagged_scam, self.n_scam)

    @property
    def false_alarm_rate(self) -> float | None:
        return self._rate(self.legit_false_scam, self.n_legit)

    @property
    def legit_suspicious_rate(self) -> float | None:
        return self._rate(self.legit_suspicious, self.n_legit)

    def add(self, label: str, verdict: Verdict) -> None:
        if label == "scam":
            self.n_scam += 1
            self.scam_missed += verdict == Verdict.NO_RED_FLAGS_FOUND
            self.scam_flagged_scam += verdict == Verdict.SCAM
        elif label == "legit":
            self.n_legit += 1
            self.legit_false_scam += verdict == Verdict.SCAM
            self.legit_suspicious += verdict == Verdict.SUSPICIOUS
        else:
            self.n_spam += 1
            self.spam_flagged += verdict != Verdict.NO_RED_FLAGS_FOUND


def score(rows: Iterable[tuple[str, str, Verdict]]) -> dict[str, Scores]:
    """rows: (group, label, verdict). Returns scores per group plus "all"."""
    out: dict[str, Scores] = defaultdict(Scores)
    for group, label, verdict in rows:
        out["all"].add(label, verdict)
        out[group].add(label, verdict)
    return dict(out)


def fmt(x: float | None) -> str:
    return "  n/a" if x is None else f"{100 * x:5.1f}%"
