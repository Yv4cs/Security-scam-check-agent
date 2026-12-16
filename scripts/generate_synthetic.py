"""Generate the synthetic Australian SMS set (see src/scamcheck/synthetic.py for how labels are guaranteed).

    uv run python scripts/generate_synthetic.py --show-cases          # review the cases, no model needed
    uv run python scripts/generate_synthetic.py --pairs 60            # local llama-server (default, $0)

The first batch used the defaults (--pairs 60 --seed 0). The second leans English and adds pairs built
around a number to call, with pair numbers of its own:

    uv run python scripts/generate_synthetic.py --pairs 60 --seed 1 --english-share 0.85 --phone-share 0.5 \
        --first-pair 100

A hosted provider with a free tier can add variety in wording. Only synthetic prompts are sent; the key is
read from the environment (e.g. GEMINI_API_KEY) and never printed:

    uv run python scripts/generate_synthetic.py --provider gemini --model <model> --rpm 10

Hosted providers' usage policies may restrict writing scam texts, even for a detector. Read the terms first
and prefer the local model for scam cases (--labels legit generates only the genuine side).

Output is appended to data/synthetic/au_sms.jsonl as it is produced, so an interrupted run resumes where it
stopped and no request is spent twice.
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

from scamcheck.llm import LLM, PROVIDERS, LLMError
from scamcheck.synthetic import SYSTEM, Case, fill, make_link, make_phone, prompt, sample_cases, validate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic" / "au_sms.jsonl"
SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string", "maxLength": 400}},
    "required": ["text"],
}


def done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["key"] for line in f if line.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=int, default=60, help="scam cases, each with a genuine counterpart")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show-cases", action="store_true", help="print the cases and exit")
    ap.add_argument("--english-share", type=float, help="share of English cases (default: first batch, 70%%)")
    ap.add_argument(
        "--phone-share", type=float, default=0.0, help="share of pairs built around a number to call"
    )
    ap.add_argument(
        "--first-pair", type=int, default=0, help="pair number of the first case, unique per batch"
    )
    ap.add_argument("--labels", choices=["both", "scam", "legit"], default="both")
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default="local")
    ap.add_argument("--model", help="model name (required for hosted providers)")
    ap.add_argument("--rpm", type=float, help="requests per minute, to stay inside a free tier")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--attempts", type=int, default=3, help="tries per case before giving up")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out = args.out.resolve()  # printed relative to the project root below
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

    sampled = sample_cases(
        args.pairs,
        args.seed,
        english_share=args.english_share,
        phone_share=args.phone_share,
        first_pair=args.first_pair,
    )
    cases = [c for c in sampled if args.labels in ("both", c.label)]
    if args.show_cases:
        for c in cases:
            print(f"{c.pair:>3} {c.label:<6} {c.lang}  {c.brand:<27} {c.link_style:<16} {c.topic}")
        print(
            f"\n{len(cases)} cases: {dict(Counter(c.label for c in cases))}, {dict(Counter(c.lang for c in cases))}"
        )
        return

    done = done_keys(args.out)
    todo = [c for c in cases if c.key not in done]
    if not todo:
        print(f"all {len(cases)} cases already in {args.out.relative_to(ROOT)}")
        return
    try:
        llm = LLM.for_provider(args.provider, args.model, requests_per_minute=args.rpm)
        generator = f"{args.provider}:{llm.model_name()}"
    except (LLMError, OSError) as e:
        sys.exit(f"cannot reach the model: {e}")
    print(f"generating {len(todo)} messages with {generator} ({len(done)} already done)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    rejected: Counter[str] = Counter()

    def run(case: Case) -> bool:
        rng = random.Random(case.key)
        link, domain = make_link(case, rng)
        phone = make_phone(case, rng)
        for _ in range(args.attempts):
            try:
                draft = llm.json(SYSTEM, prompt(case), SCHEMA, max_tokens=250, temperature=0.9)["text"]
            except (LLMError, KeyError) as e:
                with lock:
                    rejected[str(e)[:60]] += 1
                continue
            problems = validate(case, draft.strip(), link, domain, phone)
            if problems:
                with lock:
                    rejected.update(p.split(":")[0] for p in problems)
                continue
            row = {
                "text": fill(draft.strip(), link, phone),
                "label": case.label,
                "lang": case.lang,
                "channel": "sms",
                "source": "synthetic:au_sms",
                "synthetic": True,
                "key": case.key,
                "case": asdict(case),
                "generator": generator,
            }
            with lock, args.out.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return True
        return False

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        ok = sum(pool.map(run, todo))
    print(f"kept {ok}/{len(todo)}; gave up on {len(todo) - ok} after {args.attempts} tries each")
    if rejected:
        print("rejections:", dict(rejected.most_common()))
    print(f"wrote {args.out.relative_to(ROOT)}. Re-run to retry the cases that were given up on.")


if __name__ == "__main__":
    main()
