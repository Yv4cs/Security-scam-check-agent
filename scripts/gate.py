"""Simulate the full pipeline on one split from saved runs, without calling any model again.

    uv run python scripts/gate.py --clf xlm-roberta-base --split dev

A message skips the LLM agent only when the offline checks found nothing (NO_RED_FLAGS_FOUND) AND the
classifier's scam score is below the threshold. Every other message gets the agent's saved verdict. The
threshold must add no scam miss over sending every message to the agent: the gate exists to save cost, never
to trade safety for it. Among those safe thresholds the highest one sits right at the edge of what this split
happens to contain, so the lowest one that sends at most MARGIN more messages to the LLM is chosen instead.

On the test split the threshold is never chosen: pass the one chosen on dev, and the split is only reported.

    uv run python scripts/gate.py --clf <name> --split test --threshold 0.02

Needs runs/offline_<split>.jsonl, runs/agent_<split>.jsonl (scripts/evaluate.py) and
runs/clf_<name>_<split>.jsonl (scripts/train_classifier.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scamcheck.metrics import fmt, score
from scamcheck.models import Verdict

ROOT = Path(__file__).resolve().parents[1]
CLEAN = Verdict.NO_RED_FLAGS_FOUND.value
MARGIN = 0.03  # share of messages we accept to send to the LLM in exchange for a safer threshold


def load(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def simulate(ids, offline, agent, clf, t: float) -> tuple[list, int]:
    rows, to_llm = [], 0
    for i in ids:
        skip = offline[i]["verdict"] == CLEAN and clf[i]["probs"][2] < t
        to_llm += not skip
        verdict = CLEAN if skip else agent[i]["verdict"]
        rows.append((offline[i]["source"], offline[i]["label"], Verdict(verdict)))
    return rows, to_llm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clf", default="xlm-roberta-base")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--threshold", type=float, help="report at this threshold instead of choosing one")
    args = ap.parse_args()
    runs = ROOT / "runs"
    offline = load(runs / f"offline_{args.split}.jsonl")
    agent = load(runs / f"agent_{args.split}.jsonl")
    clf = load(runs / f"clf_{args.clf}_{args.split}.jsonl")
    ids = sorted(set(offline) & set(agent) & set(clf))
    print(f"{len(ids)} messages in all three runs")

    baseline = score(simulate(ids, offline, agent, clf, t=0.0)[0])["all"]  # t = 0: nothing skips
    print(
        f"agent on every message: miss {fmt(baseline.miss_rate)}, legit false SCAM "
        f"{fmt(baseline.false_alarm_rate)}, legit SUSP {fmt(baseline.legit_suspicious_rate)}\n"
    )
    # The scams the gate could let through: the checks found nothing, so only the classifier stands in the way.
    at_risk = sorted(
        clf[i]["probs"][2] for i in ids if offline[i]["label"] == "scam" and offline[i]["verdict"] == CLEAN
    )
    print(
        f"{len(at_risk)} scams pass the checks clean; lowest scam scores: {[round(x, 4) for x in at_risk[:5]]}"
    )
    if args.threshold is not None:
        report(ids, offline, agent, clf, args.threshold)
        return
    print(f"{'threshold':>10}{'to LLM':>8}{'missed':>8}{'false SCAM':>11}{'legit SUSP':>11}")
    safe = []
    for t in [0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]:
        rows, to_llm = simulate(ids, offline, agent, clf, t)
        s = score(rows)["all"]
        print(
            f"{t:>10}{to_llm / len(ids):>8.1%}{fmt(s.miss_rate):>8}{fmt(s.false_alarm_rate):>11}"
            f"{fmt(s.legit_suspicious_rate):>11}"
        )
        if s.miss_rate <= baseline.miss_rate:
            safe.append((t, to_llm, s))
    if safe:
        fewest = min(to_llm for _, to_llm, _ in safe)
        t, to_llm, s = next(x for x in safe if x[1] <= fewest + MARGIN * len(ids))
        print("\nchosen", end=" ")
        report(ids, offline, agent, clf, t)


def report(ids, offline, agent, clf, t: float) -> None:
    rows, to_llm = simulate(ids, offline, agent, clf, t)
    s = score(rows)["all"]
    print(
        f"threshold {t}: {to_llm / len(ids):.1%} of messages reach the LLM, "
        f"{1 - to_llm / len(ids):.1%} skip it, miss {fmt(s.miss_rate)}"
    )
    for g, gs in score(rows).items():
        print(
            f"  {g:<24} scams {gs.n_scam:>4} missed {fmt(gs.miss_rate):>6}  legit {gs.n_legit:>5} "
            f"false SCAM {fmt(gs.false_alarm_rate):>6} SUSP {fmt(gs.legit_suspicious_rate):>6}"
        )


if __name__ == "__main__":
    main()
