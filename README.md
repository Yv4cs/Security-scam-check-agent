# scamcheck

Paste a text message or email and find out whether it shows signs of a scam: a verdict, the evidence behind
it, and what to do next. English and Vietnamese.

> Work in progress. Results and a demo will be added once the evaluation is complete.

## Verdicts

| Verdict | Meaning |
|---|---|
| `SCAM` | Strong evidence, such as a blocklisted link or a brand contacting you from a domain it does not own |
| `SUSPICIOUS` | Some warning signs, or a check could not be completed |
| `NO_RED_FLAGS_FOUND` | Every check ran and found nothing. Still contact the organisation through its official app or number |

There is no "safe" verdict: a check can only show that it found nothing.

## Privacy

Card numbers, tax file numbers, Medicare numbers, bank details, one-time codes and email addresses are removed
before a message is sent to any external service. Links, sender IDs and phone numbers in the message are kept,
because they are what the checks examine. Messages are not stored.

## Development

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run ruff check .
```

## Layout

```
src/scamcheck/
  extract.py   links (including defanged ones), phone numbers and email addresses in a message
  redact.py    removes personal data before any external call
  models.py    shared data shapes and verdicts
tests/
```
