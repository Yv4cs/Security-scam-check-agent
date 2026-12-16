"""M3: a local model reads the message next to the evidence the deterministic checks found.

Every lookup the model could ask for (links, domains, named organisations, their official channels) is cheap and
deterministic, so it runs first, in code, and its results go into the prompt. The model does the part code
cannot: read the wording in context ("if this wasn't you, call ...") and explain the verdict to the person.

The policy stays in code, not in the prompt:

- The model can raise the verdict the checks reached, never lower it: a strong finding stays SCAM, and a failed
  check stays at least SUSPICIOUS.
- Every reason must quote text that is in the message. Reasons whose quote is not there are dropped, and a SCAM
  with no reason left becomes SUSPICIOUS.
- The message is redacted before the model sees it, so the same code is safe with a hosted model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from scamcheck import checks, verdict
from scamcheck.extract import extract, normalise
from scamcheck.llm import LLM, LLMError
from scamcheck.models import Verdict
from scamcheck.redact import redact

_ORDER = [Verdict.NO_RED_FLAGS_FOUND, Verdict.SUSPICIOUS, Verdict.SCAM]

SYSTEM = """You check text messages and emails that people in Australia receive, and decide whether they show
signs of a scam. You are given the message and what automatic checks found. Personal data in the message has
been replaced with placeholders such as [CARD] or [CODE].

Verdicts:
- SCAM: the message tries to get money, personal details, passwords or codes, or remote access, or to make the
  person call or click somewhere, by pretending to be someone it is not, by a prize or refund they did not
  expect, or by pressure (threats, deadlines, account suspended).
- SUSPICIOUS: some warning signs, but not enough to be sure.
- NO_RED_FLAGS_FOUND: an ordinary message from a person, a company the reader deals with, or plain marketing
  that asks for nothing risky.

Rules:
- Judge what the message asks the reader to do, and whether a genuine sender would ask it that way.
- Most messages are ordinary. A message between people (friends, family, partners, colleagues) is
  NO_RED_FLAGS_FOUND unless it asks the reader to send money, gift cards, codes, passwords or personal details,
  to click a link, call a number, or install something. Being vague, out of context, rude, flirty, misspelt or
  about odd topics is not a warning sign: the reader sees one message from a longer conversation.
- One exception: someone who says they are the reader's child, relative or friend writing from a new, temporary
  or borrowed number (a lost or broken phone) is the first step of the "Hi Mum" scam, even before any request.
  That is at least SUSPICIOUS, and SCAM once it asks for money or for a bill to be paid. Advise contacting the
  person on the number already saved for them. A family text from their usual number is not affected.
- SUSPICIOUS needs a concrete warning sign you can quote. "It could be a scam" is not one.
- A link the checks say belongs to the organisation named in the message is that organisation's own website,
  a sign the message is genuine, whatever follows the domain: short codes such as /8bsuck are normal.
- The official phone numbers given are for advice only. Organisations use many numbers, so a number that is not
  on the list is not a warning sign.
- Genuine organisations do ask people to call them, to reschedule, cancel an order or discuss a dispute. A
  number to call is a warning sign only with something else: pressure or a threat, a prize or refund, a charge
  the person did not expect, a premium-rate number (charged per minute), or a request for details, codes or
  payment.
- Genuine organisations do send one-time codes, delivery updates and alerts that say "if this wasn't you,
  contact us". A number or link that the checks did not flag is not evidence on its own.
- Each reason quotes a short phrase copied exactly from the message, and says why it matters in one sentence.
- Advice: one or two sentences on what the person should do. When an organisation is named, tell them to
  contact it through a channel they find themselves (its app, its website typed in by hand, the number on
  their card or bill), never through the link or number in the message. Use the official channels given, if any.
- Write the reasons and advice in the language of the message (English or Vietnamese)."""

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": [v.value for v in _ORDER]},
        "reasons": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {"quote": {"type": "string"}, "why": {"type": "string"}},
                "required": ["quote", "why"],
            },
        },
        "advice": {"type": "string"},
    },
    "required": ["verdict", "reasons", "advice"],
}


@dataclass
class Reason:
    quote: str
    why: str


@dataclass
class AgentResult:
    verdict: Verdict
    flags: list[str] = field(default_factory=list)
    reasons: list[Reason] = field(default_factory=list)
    advice: str = ""
    model_verdict: Verdict | None = None  # what the model said, before the policy was applied
    dropped_reasons: int = 0  # reasons whose quote was not in the message


def _at_least(a: Verdict, b: Verdict) -> Verdict:
    return max(a, b, key=_ORDER.index)


def _squash(s: str) -> str:
    return " ".join(s.lower().split())


def evidence(text: str, decision: verdict.Decision) -> str:
    """What the checks found, as plain lines for the prompt. Only facts code can vouch for."""
    clean, _ = normalise(text)
    ind = extract(text)
    lines = []
    for brand, words in checks.brand_mentions(clean):
        ch = brand.channels
        phones = ", ".join(f"{p.number} ({p.purpose})" for p in ch.phones) or "none listed"
        lines.append(
            f'Names "{brand.name}" (as "{words}"). Its website: {ch.website}. Some of its phone numbers, '
            f"for advice only (the list is not complete): {phones}."
        )
    for url in ind.urls:
        owner = next((b.name for b in checks.registry() if b.owns(url)), None)
        lines.append(
            f"Link {url.raw}: domain {url.registered_domain}"
            + (f", which is {owner}'s own website" if owner else "")
        )
    for phone in ind.phones:
        lines.append(f"Phone number {phone.raw} ({phone.kind.replace('_', ' ')})")
    for result in decision.checks:
        if result.status.value == "failed":
            lines.append(f"Check {result.check} could not complete.")
        for f in result.findings:
            lines.append(f"{'Strong' if f.strong else 'Weak'} finding ({result.check}): {f.detail}")
    hints = [f for f in decision.flags if f not in {c.code for r in decision.checks for c in r.findings}]
    if hints:
        lines.append("Keyword rules matched: " + ", ".join(hints) + " (hints only, they can be wrong)")
    lines.append(f"Verdict from the checks alone: {decision.verdict.value}")
    return "\n".join(lines)


def prompt(redacted: str, facts: str) -> str:
    return f"Message:\n<<<\n{redacted}\n>>>\n\nWhat the checks found:\n{facts}"


def review(text: str, llm: LLM, decision: verdict.Decision | None = None) -> AgentResult:
    """Checks first, then the model; the policy is applied to whatever the model says."""
    decision = decision or verdict.check_offline(text)
    redacted = redact(text).text
    flags = list(decision.flags)
    try:
        reply = llm.json(SYSTEM, prompt(redacted, evidence(text, decision)), SCHEMA, max_tokens=500)
        said = Verdict(reply["verdict"])
    except (LLMError, KeyError, ValueError):
        # The model is one more check: when it fails the result can only be SUSPICIOUS or worse.
        return AgentResult(_at_least(decision.verdict, Verdict.SUSPICIOUS), flags + ["agent_failed"])

    haystack = _squash(normalise(redacted)[0])
    reasons, dropped = [], 0
    for r in reply.get("reasons", []):
        quote, why = str(r.get("quote", "")).strip(), str(r.get("why", "")).strip()
        if quote and _squash(normalise(quote)[0]) in haystack:
            reasons.append(Reason(quote, why))
        else:
            dropped += 1
    granted = said
    if said == Verdict.SCAM and not reasons:
        granted = Verdict.SUSPICIOUS
    final = _at_least(decision.verdict, granted)
    if _ORDER.index(said) > _ORDER.index(decision.verdict):
        flags.append(f"agent_raised_to_{final.value.lower()}")
    return AgentResult(
        verdict=final,
        flags=flags,
        reasons=reasons,
        advice=str(reply.get("advice", "")).strip(),
        model_verdict=said,
        dropped_reasons=dropped,
    )


def to_json(result: AgentResult) -> str:
    return json.dumps(
        {
            "verdict": result.verdict.value,
            "model_verdict": result.model_verdict.value if result.model_verdict else None,
            "reasons": [r.__dict__ for r in result.reasons],
            "advice": result.advice,
            "flags": result.flags,
        },
        ensure_ascii=False,
    )
