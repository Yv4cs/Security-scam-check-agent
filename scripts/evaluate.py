"""Score a system on one split and save its predictions to runs/.

    uv run python scripts/evaluate.py --system rules --split dev
    uv run python scripts/evaluate.py --system agent --split dev      # needs llama-server on port 8090
    uv run python scripts/evaluate.py --system agent --split train --per-label 150   # a fixed sample, for tuning

Never point this at --split test while choosing between designs: the test split is run once, at the end.

The agent is slow (seconds per message), so its answers are appended to runs/agent_<split>.cache.jsonl as they
arrive: an interrupted run resumes where it stopped. The cache is keyed by message and prompt, so changing the
prompt starts a fresh run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scamcheck import agent, rules, verdict
from scamcheck.dataset import load_split, read_jsonl
from scamcheck.metrics import fmt, score
from scamcheck.models import Verdict

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {
    "rules": rules.check,  # M1 baseline
    "offline": verdict.check_offline,  # rules + checks that need no network (M2)
    "agent": None,  # offline checks + local model (M3), run below
}


def prompt_version() -> str:
    raw = agent.SYSTEM + json.dumps(agent.SCHEMA, sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:8]


def run_agent(rows: list, split: str, workers: int, limit: int | None) -> dict[str, dict]:
    from scamcheck.llm import LLM

    cache_path = ROOT / "runs" / f"agent_{split}.cache.jsonl"
    version = prompt_version()
    cached: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["prompt"] == version:
                cached[row["id"]] = row
    todo = [ex for ex in rows if ex.id not in cached][:limit]
    if todo:
        llm = LLM.for_provider("local")
        print(f"agent: {len(cached)} cached, {len(todo)} to run with {llm.model_name()}, prompt {version}")
        lock = threading.Lock()
        done = [0]
        start = time.perf_counter()

        def one(ex) -> None:
            t = time.perf_counter()
            result = agent.review(ex.text, llm)
            row = {
                "id": ex.id,
                "prompt": version,
                "seconds": round(time.perf_counter() - t, 2),
                **json.loads(agent.to_json(result)),
                "dropped_reasons": result.dropped_reasons,
            }
            with lock:
                with cache_path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                cached[ex.id] = row
                done[0] += 1
                if done[0] % 50 == 0:
                    rate = (time.perf_counter() - start) / done[0]
                    print(
                        f"  {done[0]}/{len(todo)}, {rate:.1f} s each, ~{rate * (len(todo) - done[0]) / 60:.0f} min left"
                    )
                    sys.stdout.flush()

        cache_path.parent.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, todo))
    return cached


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=sorted(SYSTEMS), default="rules")
    ap.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    ap.add_argument("--workers", type=int, default=2, help="agent only: parallel requests (llama-server -np)")
    ap.add_argument("--limit", type=int, help="agent only: run at most this many new messages")
    ap.add_argument(
        "--per-label", type=int, help="score a fixed random sample of this many messages per label"
    )
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

    examples = read_jsonl(ROOT / "data" / "processed" / "examples.jsonl")
    splits = load_split(ROOT / "data" / "split.json")
    rows = [ex for ex in examples if splits.get(ex.id) == args.split]
    if args.per_label:
        rng = random.Random(0)
        by_label: dict[str, list] = {}
        for ex in rows:
            by_label.setdefault(ex.label, []).append(ex)
        keep = {
            ex.id for group in by_label.values() for ex in rng.sample(group, min(args.per_label, len(group)))
        }
        rows = [ex for ex in rows if ex.id in keep]

    preds = []
    start = time.perf_counter()
    if args.system == "agent":
        answers = run_agent(rows, args.split, args.workers, args.limit)
        rows = [ex for ex in rows if ex.id in answers]
        for ex in rows:
            a = answers[ex.id]
            preds.append(
                {
                    "id": ex.id,
                    "label": ex.label,
                    "source": ex.source,
                    "lang": ex.lang,
                    "verdict": a["verdict"],
                    "flags": a["flags"],
                    "model_verdict": a["model_verdict"],
                    "reasons": a["reasons"],
                    "dropped_reasons": a["dropped_reasons"],
                    "seconds": a["seconds"],
                }
            )
    else:
        run = SYSTEMS[args.system]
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

    sample = f"_sample{args.per_label}" if args.per_label else ""
    out = ROOT / "runs" / f"{args.system}_{args.split}{sample}.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds), encoding="utf-8")

    by_source = score((p["source"], p["label"], Verdict(p["verdict"])) for p in preds)
    each = (
        sum(p["seconds"] for p in preds) / max(len(preds), 1)
        if args.system == "agent"
        else elapsed / max(len(rows), 1)
    )
    print(f"{args.system} on {args.split}: {len(rows)} messages, {1000 * each:.2f} ms each\n")
    print(
        f"{'group':<26}{'scams':>6}{'missed':>8}{'as SCAM':>9}{'legit':>7}{'false SCAM':>11}"
        f"{'legit SUSP':>11}{'spam':>6}"
    )
    for group, s in sorted(by_source.items(), key=lambda kv: kv[0] != "all"):
        print(
            f"{group:<26}{s.n_scam:>6}{fmt(s.miss_rate):>8}{fmt(s.scam_recall_strict):>9}{s.n_legit:>7}"
            f"{fmt(s.false_alarm_rate):>11}{fmt(s.legit_suspicious_rate):>11}{s.n_spam:>6}"
        )
    if args.system == "agent":
        failed = sum("agent_failed" in p["flags"] for p in preds)
        dropped = sum(p["dropped_reasons"] for p in preds)
        cited = sum(len(p["reasons"]) for p in preds)
        print(
            f"\nagent failed on {failed}; reasons kept {cited}, dropped for a quote not in the message {dropped}"
        )
    print(f"\npredictions: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
