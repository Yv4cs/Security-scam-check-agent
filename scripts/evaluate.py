"""Score a system on one split and save its predictions to runs/.

    uv run python scripts/evaluate.py --system rules --split dev

Never point this at --split test while choosing between designs: the test split is run once, at the end.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scamcheck import rules, verdict
from scamcheck.dataset import load_split, read_jsonl
from scamcheck.metrics import fmt, score

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {
    "rules": rules.check,  # M1 baseline
    "offline": verdict.check_offline,  # rules + checks that need no network (M2)
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=sorted(SYSTEMS), default="rules")
    ap.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    args = ap.parse_args()

    examples = read_jsonl(ROOT / "data" / "processed" / "examples.jsonl")
    splits = load_split(ROOT / "data" / "split.json")
    rows = [ex for ex in examples if splits.get(ex.id) == args.split]

    run = SYSTEMS[args.system]
    preds = []
    start = time.perf_counter()
    for ex in rows:
        result = run(ex.text)
        preds.append(
            {
                "id": ex.id,
                "label": ex.label,
                "source": ex.source,
                "lang": ex.lang,
                "verdict": result.verdict.value,
                "flags": result.flags,
            }
        )
    elapsed = time.perf_counter() - start

    out = ROOT / "runs" / f"{args.system}_{args.split}.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds), encoding="utf-8")

    from scamcheck.models import Verdict

    by_source = score((p["source"], p["label"], Verdict(p["verdict"])) for p in preds)
    print(
        f"{args.system} on {args.split}: {len(rows)} messages, {1000 * elapsed / max(len(rows), 1):.2f} ms each\n"
    )
    print(
        f"{'group':<26}{'scams':>6}{'missed':>8}{'as SCAM':>9}{'legit':>7}{'false SCAM':>11}"
        f"{'legit SUSP':>11}{'spam':>6}"
    )
    for group, s in sorted(by_source.items(), key=lambda kv: kv[0] != "all"):
        print(
            f"{group:<26}{s.n_scam:>6}{fmt(s.miss_rate):>8}{fmt(s.scam_recall_strict):>9}{s.n_legit:>7}"
            f"{fmt(s.false_alarm_rate):>11}{fmt(s.legit_suspicious_rate):>11}{s.n_spam:>6}"
        )
    print(f"\npredictions: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
