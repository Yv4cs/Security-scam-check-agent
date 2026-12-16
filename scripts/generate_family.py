"""Generate the synthetic family-impersonation set (see src/scamcheck/synthetic_family.py).

    uv run python scripts/generate_family.py --show-cases     # review the cases, no model needed
    uv run python scripts/generate_family.py --pairs 150      # local llama-server ($0)

Scam texts are written by the local model only. Output is appended to data/synthetic/family.jsonl as it is
produced, so an interrupted run resumes where it stopped. scripts/build_dataset.py then places the new
messages in train, dev and test without moving any existing message.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from scamcheck.llm import LLM, LLMError
from scamcheck.synthetic_family import SYSTEM, FamilyCase, make_phone, prompt, sample_cases, validate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic" / "family.jsonl"
SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string", "maxLength": 400}},
    "required": ["text"],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show-cases", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--attempts", type=int, default=4)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

    cases = sample_cases(args.pairs, args.seed)
    if args.show_cases:
        for c in cases:
            print(
                f"{c.pair:>3} {c.label:<6} {c.lang} {c.relative:<8} {'phone' if c.phone else '':<5} {c.topic}"
            )
        print(f"\n{len(cases)} cases: {dict(Counter(c.lang for c in cases))}")
        return

    done = set()
    if OUT.exists():
        done = {json.loads(line)["key"] for line in OUT.open(encoding="utf-8") if line.strip()}
    todo = [c for c in cases if c.key not in done]
    if not todo:
        print(f"all {len(cases)} cases already in {OUT.relative_to(ROOT)}")
        return
    llm = LLM.for_provider("local")
    generator = f"local:{llm.model_name()}"
    print(f"generating {len(todo)} messages with {generator} ({len(done)} already done)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    rejected: Counter[str] = Counter()

    def run(case: FamilyCase) -> bool:
        phone = make_phone(case, random.Random(case.key))
        for _ in range(args.attempts):
            try:
                draft = llm.json(SYSTEM, prompt(case), SCHEMA, max_tokens=250, temperature=0.9)[
                    "text"
                ].strip()
            except (LLMError, KeyError) as e:
                with lock:
                    rejected[str(e)[:60]] += 1
                continue
            problems = validate(case, draft, phone)
            if problems:
                with lock:
                    rejected.update(p.split(":")[0] for p in problems)
                continue
            row = {
                "text": draft.replace("{PHONE}", phone),
                "label": case.label,
                "lang": case.lang,
                "channel": "sms",
                "source": "synthetic:family",
                "synthetic": True,
                "key": case.key,
                "case": asdict(case),
                "generator": generator,
            }
            with lock, OUT.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return True
        return False

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        ok = sum(pool.map(run, todo))
    print(f"kept {ok}/{len(todo)}; gave up on {len(todo) - ok}")
    if rejected:
        print("rejections:", dict(rejected.most_common()))


if __name__ == "__main__":
    main()
