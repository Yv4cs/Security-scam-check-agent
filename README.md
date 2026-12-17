# scamcheck

Paste a text message or email and find out whether it shows signs of a scam: a verdict, the evidence behind
it, and what to do next. English and Vietnamese.

Rules and a small classifier run on CPU for every message; a local LLM reads only the messages they cannot
clear. Try the demo: https://scam-check-gwff.onrender.com (free hosting: the first visit after a quiet spell
takes about a minute; the demo runs the checks and the classifier, without the LLM).

<p>
  <img src="docs/images/demo-en.png" alt="An Australia Post parcel-fee text marked as likely a scam, with the evidence and what to do next" width="62%">
  <img src="docs/images/demo-vi-mobile.png" alt="A Vietnamese family-impersonation text on a phone, marked suspicious" width="30%">
</p>

## How it works

1. **Checks** (deterministic): links that claim a known organisation but go elsewhere, lookalike and disguised
   links, pressure and payment wording, premium numbers; optionally domain age (RDAP) and link blocklists.
2. **Classifier** (xlm-roberta-base distilled for this task, vocabulary cut to English and Vietnamese, ONNX
   int8, 115 MB, about 17 ms on CPU): a scam
   score that is never shown to the person.
3. **Gate**: a message the checks found clean and the classifier scores below 0.02 is answered without the LLM.
4. **Agent** (gemma-4-12b, local): reads the rest with the checks' evidence. It can raise a verdict, never
   lower one, and every reason must quote the message.

```mermaid
flowchart LR
    M[Message] --> C["Checks<br/>links, brands, wording,<br/>RDAP, blocklists"]
    M --> K["Classifier<br/>ONNX int8, CPU"]
    C --> G{"Checks clean<br/>and score below 0.02?"}
    K --> G
    G -- yes --> N[NO_RED_FLAGS_FOUND]
    G -- no --> R["Redact personal data"] --> A["LLM agent<br/>raise only, quotes the message"]
    A --> V["Verdict + evidence<br/>+ next steps, EN/VI"]
    N --> V
```

About 80% of messages are answered at the gate, without the LLM. Without an LLM configured (as on the
demo), a message that does not pass the gate gets the checks' verdict, and at least `SUSPICIOUS`.

## Verdicts

| Verdict | Meaning |
|---|---|
| `SCAM` | Strong evidence, such as a blocklisted link or a brand contacting you from a domain it does not own |
| `SUSPICIOUS` | Some warning signs, or a check could not be completed |
| `NO_RED_FLAGS_FOUND` | Every check ran and found nothing. Still contact the organisation through its official app or number |

There is no "safe" verdict: a check can only show that it found nothing.

## Results

Run once on the held-out test split (1,306 messages), with every choice (prompt, classifier, threshold) made
on train and dev first. Dev is shown alongside for comparison.

| Split | System | Sent to the LLM | Scams missed | Real scams missed | Family scams missed | Genuine marked SCAM | Genuine marked SUSPICIOUS |
|---|---|---|---|---|---|---|---|
| dev | checks only | 0% | 43.0% | 33.6% | 100% | 0.0% | 0.2% |
| dev | agent on every message | 100% | 1.2% | 1.8% | 0% | 0.2% | 2.4% |
| dev | **full pipeline** | 21.1% | 1.2% | 1.8% | 0% | 0.0% | 0.6% |
| test | checks only | 0% | 47.1% | 39.4% | 100% | 0.0% | 0.0% |
| test | agent on every message | 100% | 1.3% | 1.9% | 0% | 0.5% | 1.6% |
| test | **full pipeline** | 19.1% | 1.3% | 1.9% | 0% | 0.1% | 0.2% |

On test the gate answers 80.9% of messages without the LLM and misses no scam the agent would have caught.
It also removes most of the agent's false alarms, since genuine messages it clears never reach the agent.

The test rows were measured with the classifier before its vocabulary was cut (266 MB). The cut model (115 MB,
`scripts/prune_vocab.py`) was chosen on dev only and the test split was not run again: on dev it gives the same
results at the 0.02 threshold (21.2% sent to the LLM instead of 21.1%, the same misses and false alarms).

Read these numbers with their limits:

- **Small counts.** Test has 155 scams, 104 of them real; 1.9% is 2 messages. Spam is excluded from the
  scam and genuine columns.
- **Real scams come from one source.** In dev and test they are all from Mishra & Soni (UK and Indian SMS,
  around 2012). Australian and Vietnamese scams of today are covered only by synthetic messages.
- **Synthetic messages are easier.** "Family scams" are synthetic "Hi Mum" texts (29 in test), written by the
  same local model the agent uses and close to the training ones: they show the pattern is handled, not how
  often real ones are caught.
- **Labels are as published** by each corpus. A model's labels are used in training only.

## Privacy

Card numbers, tax file numbers, Medicare numbers, bank details, one-time codes and email addresses are removed
before a message is sent to any external service. Links, sender IDs and phone numbers in the message are kept,
because they are what the checks examine. Messages are not stored.

Online checks send as little as they can: a domain name to its own registry (RDAP), and links without their
query string to link-reputation services. Links to the known organisations' own sites are never sent.

## Security

- **Web page:** a strict Content-Security-Policy (no inline code except the page's own script and style, allowed
  by hash; no third-party resources), plus `nosniff`, `frame-ancestors 'none'`, `no-referrer` and HSTS. Text from
  the API is added as text nodes, never parsed as HTML.
- **Abuse:** per-client rate limits, keyed on the address the edge proxy sets, so it cannot be forged.
- **Supply chain (CI):** pip-audit on the deployed dependencies, Trivy on the deployed image, CodeQL on the code
  and the workflows, Dependabot for packages, base images and actions; third-party actions pinned to a commit.
- **Container:** slim base, runs as a non-root user, the classifier pinned to a Hub commit.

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
`models/xlm-roberta-base-distill-hard-family-s2-vocab40k-onnx` (see `scripts/export_onnx.py`), or
`model.int8.onnx` and `tokenizer.json` from
[yv4cs/scam-check-xlmr-en-vi](https://huggingface.co/yv4cs/scam-check-xlmr-en-vi) on the Hugging Face Hub.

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
| `SCAMCHECK_PROXY_HOPS` | Trusted proxies in front of the app, default 0. The client address is read from that end of `X-Forwarded-For`. |
| `SCAMCHECK_CLIENT_IP_HEADER` | Header a trusted edge sets to the client address, e.g. `cf-connecting-ip`. Wins over `X-Forwarded-For` when present. |
| `SCAMCHECK_PORT` | Host port for Docker, default 8000. |

Messages are never stored. Each request logs one JSON line with timings and the verdict, without the message text.

The public demo runs on Render's free plan from `render.yaml` and `deploy/render.Dockerfile`: checks, RDAP and
the classifier, without the LLM agent or blocklist lookups.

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
  synthetic_family.py  synthetic "Hi Mum" family-impersonation texts, paired with genuine family texts
  agent.py     the LLM agent: reads the message with the checks' evidence; can raise a verdict, never lower it
  classifier.py  scam score from the exported ONNX classifier (onnxruntime, no PyTorch)
  pipeline.py  checks, classifier, gate and agent for one message; the answer in its language (EN/VI)
  api.py       HTTP API and web page (static/index.html), with rate limits and a trace without message text
  metrics.py   miss rate first, then false alarms
  llm.py       client for a local or free-tier OpenAI-compatible model server; keys from the environment
scripts/
  build_dataset.py   download sources, split, apply corrected labels
  prelabel_spam.py   first-pass labels from a local model, plus a sheet for hand review
  review.py          review a sheet in the terminal, one key per message
  import_review.py   import hand-checked labels from the review sheets
  generate_synthetic.py  synthetic Australian SMS from a local model, checked by code
  generate_family.py     synthetic family-impersonation texts from a local model, checked by code
  evaluate.py        score a system on one split
  train_classifier.py    fine-tune a classifier (full, or LoRA / QLoRA)
  distill.py         distil the QLoRA teacher into the small classifier, with a hard-label control
  prune_vocab.py     cut the classifier's vocabulary to the pieces English and Vietnamese messages use
  export_onnx.py     export a classifier to ONNX fp32 and int8, with CPU latency
  score_classifier.py    score a split with an exported classifier, as the app runs it
  gate.py            choose the gate threshold on dev; report a fixed one on test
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
