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

Online checks send as little as they can: a domain name to its own registry (RDAP), and links without their
query string to link-reputation services. Links to the known organisations' own sites are never sent.

## Development

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run ruff check .
```

Link reputation uses free keys, read from the environment only and used only by the services they belong to.
Put them in a `.env` file at the project root (it is git-ignored) and pass it to uv:

```bash
# .env
GOOGLE_SAFE_BROWSING_API_KEY=...   # Google Cloud console, Safe Browsing API
URLHAUS_AUTH_KEY=...               # https://auth.abuse.ch/
```

```bash
uv run --env-file .env python ...
```

Both free tiers are for non-commercial use. A paid product needs Google Web Risk and the abuse.ch
commercial API instead.

## Running the web app

The API and web page run on CPU. They need the exported classifier in
`models/xlm-roberta-base-distill-hard-family-s2-onnx` (see `scripts/export_onnx.py`).

```bash
uv run --group api uvicorn scamcheck.api:create_app --factory --port 8000
# or, in Docker:
docker compose up --build
```

Then open http://127.0.0.1:8000. Settings come from the environment (all optional):

| Variable | Effect |
|---|---|
| `SCAMCHECK_LLM_URL` | OpenAI-compatible server for the agent, e.g. `http://127.0.0.1:8090/v1` (from Docker: `http://host.docker.internal:8090/v1`). Unset: the checks and the classifier decide. |
| `SCAMCHECK_ONLINE=1` | Also check domain age and link reputation (keys from `.env`). |
| `SCAMCHECK_RATE_PER_MINUTE`, `SCAMCHECK_RATE_PER_DAY` | Checks per client, default 10 and 200. |
| `SCAMCHECK_PORT` | Host port for Docker, default 8000. |

Messages are never stored. Each request logs one JSON line with timings and the verdict, without the message text.

## Layout

```
src/scamcheck/
  extract.py   links (including defanged and space-split ones), phone numbers and email addresses in a message
  redact.py    removes personal data before any external call
  models.py    shared data shapes and verdicts
  dataset.py   labelled examples, the leak-free split and label corrections
  rules.py     rules-only baseline: the bar every later system has to beat
  checks.py    deterministic checks, e.g. a named organisation linking to a site it does not use
  official.json  organisations often impersonated in Australia and the domains they really use
  rdap.py      when a domain was registered, asked of its own registry (no third-party lookup)
  reputation.py  whether Google Safe Browsing or URLhaus lists a link as malicious; keys from the environment
  verdict.py   combines rules and checks; a failed check never yields NO_RED_FLAGS_FOUND
  synthetic.py synthetic SMS labelled by construction, with genuine counterparts for every scam
  metrics.py   miss rate first, then false alarms
  llm.py       client for a local or free-tier OpenAI-compatible model server; keys from the environment
scripts/
  build_dataset.py   download sources, split, apply corrected labels
  prelabel_spam.py   first-pass labels from a local model, plus a sheet for hand review
  review.py          review a sheet in the terminal, one key per message
  import_review.py   import hand-checked labels from the review sheets
  generate_synthetic.py  synthetic Australian SMS from a local model, checked by code
  evaluate.py        score a system on one split
tests/
```

## Data

- [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (CC BY 4.0),
  downloaded by the build script.
- [SMS Phishing Dataset](https://data.mendeley.com/datasets/f45bkkt8pr/1) by Mishra & Soni (CC BY 4.0),
  which relabels part of the UCI spam class as smishing by hand. Its host blocks scripted downloads:
  save `Dataset_5971.zip` into `data/raw/mishra/` first.

```bash
uv run python scripts/build_dataset.py
uv run python scripts/evaluate.py --system rules --split dev
```

Synthetic messages are tagged and reported as their own group: they show whether known patterns are
handled and genuine notices left alone, not how many real scams are caught.

Labels checked by hand win everywhere. Labels from a model are used for training only, so dev and test
scores rest on labels a person has checked. The test split is run once, at the end.
