"""Review a labelling sheet in the terminal, one key per message.

    uv run python scripts/review.py                  # dev rows of data/review/uci_spam_review.csv
    uv run python scripts/review.py --split test
    uv run python scripts/review.py --blind          # hide the model's label and reason

Keys: Enter accepts the model's label; s = scam, p = spam, l = legit; b = back one message; q = quit.
Every answer is saved to the sheet straight away, so quitting loses nothing and a later run resumes at the
first blank row. When done, run scripts/import_review.py as usual.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHEET = ROOT / "data" / "review" / "uci_spam_review.csv"
KEYS = {"s": "scam", "p": "spam", "l": "legit"}


def read_key() -> str:
    if os.name == "nt":
        import msvcrt

        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):  # arrow and function keys arrive as two characters
            msvcrt.getwch()
            return ""
        return key
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def save(sheet: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    tmp = sheet.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(sheet)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet", nargs="?", type=Path, default=DEFAULT_SHEET)
    ap.add_argument(
        "--split", default="dev", help="only rows of this split (default: dev; 'all' for every row)"
    )
    ap.add_argument("--blind", action="store_true", help="hide the model's label and reason")
    args = ap.parse_args()
    if not sys.stdin.isatty():
        sys.exit("run this in an interactive terminal")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    if os.name == "nt":
        os.system("")  # turns on ANSI escape handling in older Windows consoles

    with args.sheet.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    todo = [i for i, r in enumerate(rows) if args.split in ("all", r.get("split"))]
    if not todo:
        sys.exit(f"no rows with split '{args.split}' in {args.sheet.name}")

    pos = next((n for n, i in enumerate(todo) if not rows[i]["human_label"].strip()), len(todo))
    width = min(os.get_terminal_size().columns, 100) - 4 if sys.stdout.isatty() else 96
    while pos < len(todo):
        row = rows[todo[pos]]
        done = sum(bool(rows[i]["human_label"].strip()) for i in todo)
        print("\033[2J\033[H", end="")  # clear the screen
        print(f"[{pos + 1}/{len(todo)}]  {done} labelled  ({row['split']})\n")
        print(textwrap.indent(textwrap.fill(row["text"], width), "    "), "\n")
        if not args.blind:
            print(f"  model: {row['model_label'].upper()}  ({row['model_reason']})")
        if row["human_label"].strip():
            print(f"  yours: {row['human_label'].upper()}")
        accept = "" if args.blind else f"Enter = {row['model_label']}   "
        print(f"\n  {accept}s = scam   p = spam   l = legit   b = back   q = quit")

        key = read_key().lower()
        if key in ("q", "\x03", "\x1b"):
            break
        if key == "b":
            pos = max(pos - 1, 0)
            continue
        if key in ("\r", "\n") and not args.blind:
            label = row["model_label"]
        elif key in KEYS:
            label = KEYS[key]
        else:
            continue
        row["human_label"] = label
        save(args.sheet, fields, rows)
        pos += 1

    done = sum(bool(rows[i]["human_label"].strip()) for i in todo)
    print(f"\n{done}/{len(todo)} labelled in {args.sheet.name}. Next: uv run python scripts/import_review.py")


if __name__ == "__main__":
    main()
