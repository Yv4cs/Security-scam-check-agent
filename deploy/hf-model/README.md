---
license: mit
language:
- en
- vi
base_model: FacebookAI/xlm-roberta-base
pipeline_tag: text-classification
library_name: onnx
tags:
- scam-detection
- smishing
- onnx
- int8
---

# scam-check classifier (XLM-R, English and Vietnamese vocabulary, ONNX int8)

The fast first look in [scam-check](https://github.com/Yv4cs/Security-scam-check-agent): it scores how much a
text message reads like a scam, so that clearly ordinary messages do not need the LLM. **It is a gate, not a
verdict.** On its own it is not a scam detector, and the score is never shown to the person using the app.

| | |
|---|---|
| Base model | `FacebookAI/xlm-roberta-base` |
| Labels | `legit`, `spam`, `scam` (softmax over the three) |
| Files | `model.int8.onnx` (dynamic int8, 115 MB), `tokenizer.json` |
| Input | up to 128 tokens; inputs `input_ids`, `attention_mask` |
| Speed | about 17 ms per message on one CPU thread |

## How it was made

1. Fine-tuned from `xlm-roberta-base` on the project's train split plus a pool of 981 synthetic messages with
   the labels they were generated with (`scripts/distill.py --mode hard`, seed 2).
2. Vocabulary cut from 250,002 to 43,682 pieces (`scripts/prune_vocab.py`): special tokens, every single
   character, every piece used in training, and the most used English and Vietnamese Wikipedia pieces.
   Nothing was retrained; 278M parameters became 120M.
3. Exported to ONNX and quantised to int8 (`scripts/export_onnx.py`).

Training data: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
(CC BY 4.0), [SMS Phishing Dataset](https://data.mendeley.com/datasets/f45bkkt8pr/1) by Mishra & Soni
(CC BY 4.0), and synthetic Australian SMS and family-impersonation ("Hi Mum") texts written by a local model and
checked by code. Wikipedia text was only counted to choose vocabulary pieces; none of it is in the model.

## Results

In the app a message skips the LLM only when the deterministic checks found nothing **and** this score is
below 0.02. On the dev split that sends 21.2% of messages to the LLM and adds no missed scam over sending all
of them (1.2% of scams missed, by the LLM). Test-split results for the full system are in the project README;
they were measured with this model before its vocabulary was cut, which gives the same dev results.

## Limits

- The real scams come from one source (UK and Indian SMS, around 2012). Australian and Vietnamese scams of
  today are covered only by synthetic messages.
- Vietnamese is in the vocabulary, but labelled Vietnamese data is small.
- Do not use the score alone to tell someone a message is safe. Nothing here says a message is safe.

## Use

```python
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer.json")
tok.enable_truncation(128)
session = ort.InferenceSession("model.int8.onnx", providers=["CPUExecutionProvider"])
enc = tok.encode("Your parcel is on hold. Pay the $2.99 fee at auspost-redelivery.com")
(logits,) = session.run(
    None, {"input_ids": np.array([enc.ids]), "attention_mask": np.array([enc.attention_mask])}
)
probs = np.exp(logits[0] - logits[0].max())
probs /= probs.sum()
print({label: round(float(p), 3) for label, p in zip(["legit", "spam", "scam"], probs)})
# {'legit': 0.593, 'spam': 0.125, 'scam': 0.282}: well above 0.02, so this one goes on to the checks and the LLM
```
