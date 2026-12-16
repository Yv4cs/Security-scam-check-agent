"""Synthetic family-impersonation texts ("Hi Mum" scams), labelled by construction and checked by code.

The scam: a text from an unknown number, claiming to be a son or daughter whose phone was lost or broken. It
asks the parent to save the new number or move to WhatsApp, and soon asks for money for an urgent bill the
"child" cannot pay from the new phone. Scamwatch has warned about it since 2022.

Every scam case has a genuine counterpart: a family text to the same relative, in the same language, that
never claims a new number. Some genuine texts mention a phone, WhatsApp, a call or money already paid back,
so the detector learns the new-number claim, not the word "Mum".

Labels are fixed before any text exists and validate() enforces them: a scam must claim a new or temporary
number, a genuine text must not. Numbers, when asked for, are ones the ACMA reserves for fiction. No links.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import asdict, dataclass

from scamcheck.extract import extract, normalise
from scamcheck.synthetic import _VIETNAMESE, fictional_numbers

RELATIVES = {
    "en": ["Mum", "Dad", "Mom", "Nan", "Grandma", "Aunty"],
    "vi": ["Mẹ", "Bố", "Ba", "Má", "Bà", "Cô"],
}
SCAM_TOPICS = [
    "phone fell in the toilet, this is the new number, save it and reply on WhatsApp",
    "lost the phone, writing from a temporary number, asks the parent to message back here",
    (
        "new number because the old phone broke; an urgent bill is due today and the banking app does not work "
        "on the new phone yet, so asks the parent to pay it and promises to pay back tomorrow"
    ),
    (
        "new phone, cannot log in to internet banking for a day; asks the parent to transfer money for rent to a "
        "friend's account, details to follow"
    ),
    "screen smashed, using a friend's old phone; asks for a quick favour and to keep it between them",
    "new number; needs money for a car repair today and asks the parent to send it straight away",
]
GENUINE_TOPICS = [
    "landed safely and will call tonight",
    "running late, asks to be picked up at the station at six",
    "did the parent see the photos sent in the family WhatsApp group",
    "has paid back the money for dinner, the parent can check their account",
    "phone battery is almost flat, will call back when home",
    "asks the parent to call when free to talk about Sunday lunch",
    "asks the parent to grab milk and bread on the way home",
    "thanks the parent for the birthday present",
]
PHONE_SHARE = 0.3  # scams that give a number to message, as some real ones do

_NEW_NUMBER = re.compile(
    r"(?i)\bnew\s+(?:number|phone|mobile|no\.?)\b|\btemp(?:orary)?\s+(?:number|phone)\b|\bthis\s+is\s+my\s+"
    r"(?:new\s+)?number\b|\b(?:lost|broke|broken|smashed|dropped|cracked)\b[^.!?\n]{0,30}\bphone\b|"
    r"\bphone\b[^.!?\n]{0,30}\b(?:lost|broke|broken|smashed|dropped|cracked|died)\b|\b(?:friend|mate)'?s\s+(?:old\s+)?phone\b|\bborrow\w*\b[^.!?\n]{0,20}\bphone\b|"
    r"\bsmashed\s+(?:my\s+)?screen\b|"
    r"\bsố\s+(?:mới|tạm)\b|\bđiện\s+thoại\s+mới\b|\bmất\s+điện\s+thoại\b|\b(?:hỏng|hư|vỡ|bể|rơi|mất)\b"
    r"[^.!?\n]{0,20}\bđiện\s+thoại\b|\bđiện\s+thoại\b[^.!?\n]{0,30}\b(?:hỏng|hư|vỡ|bể|rơi|mất)\b|"
    r"\bmáy\s+(?:mới|bạn|của\s+bạn)\b"
)


@dataclass(frozen=True)
class FamilyCase:
    relative: str
    topic: str
    label: str  # scam or legit
    phone: bool
    lang: str
    pair: int

    @property
    def key(self) -> str:
        raw = "family|" + "|".join(str(v) for v in asdict(self).values())
        return hashlib.sha1(raw.encode()).hexdigest()[:12]


def sample_cases(n_pairs: int, seed: int = 0, english_share: float = 0.7) -> list[FamilyCase]:
    """n_pairs scam cases, each with a genuine counterpart to the same relative in the same language. Topics
    are cycled so each appears before any repeats."""
    rng = random.Random(seed)
    cases = []
    for k in range(n_pairs):
        lang = "en" if rng.random() < english_share else "vi"
        relative = rng.choice(RELATIVES[lang])
        scam = SCAM_TOPICS[k % len(SCAM_TOPICS)]
        genuine = GENUINE_TOPICS[k % len(GENUINE_TOPICS)]
        cases.append(FamilyCase(relative, scam, "scam", rng.random() < PHONE_SHARE, lang, k))
        cases.append(FamilyCase(relative, genuine, "legit", False, lang, k))
    return cases


def make_phone(case: FamilyCase, rng: random.Random) -> str:
    return rng.choice(fictional_numbers()["mobile"]) if case.phone else ""


SYSTEM = """You write single text messages for a dataset that teaches a scam detector to tell family-
impersonation scams ("Hi Mum" scams) from ordinary texts between family members in Australia. Write only the
message body, as it would appear on a phone.

Rules:
- Never write a link, web address, email address, full name, account number or BSB.
- If asked for a phone number, write the placeholder {PHONE} exactly once where it goes. Otherwise never write a
  phone number.
- Keep it under 300 characters. Texts between family are short and informal; emoji are fine.
- A scam reads like the ones parents really receive: warm, a little urgent, from someone who says they are
  their child writing from a new number.
- A genuine text is from the child's usual number: it never says the number or phone is new, lost, broken or
  borrowed, and it never asks for money to be sent."""


def prompt(case: FamilyCase) -> str:
    kind = "a scam text pretending to be" if case.label == "scam" else "a genuine text from"
    who = f"the reader's son or daughter, addressing the reader as '{case.relative}'"
    phone = " Include {PHONE} once, as the number to message." if case.phone else ""
    lang = "Write in natural Vietnamese." if case.lang == "vi" else "Write in Australian English."
    return f"Write {kind} {who}, about: {case.topic}.{phone} {lang}"


def validate(case: FamilyCase, draft: str, phone: str = "") -> list[str]:
    """Problems with one generated message; an empty list means it can be kept."""
    want = 1 if phone else 0
    if draft.count("{PHONE}") != want:
        return [f"phone placeholder appears {draft.count('{PHONE}')} times, expected {want}"]
    text = draft.replace("{PHONE}", phone)
    problems = []
    if not 20 <= len(text) <= 400:
        problems.append(f"length {len(text)}")
    found = extract(text)
    if found.urls:
        problems.append("contains a link")
    if found.emails:
        problems.append("contains an email address")
    if [p.e164 for p in found.phones] != [p.e164 for p in extract(phone).phones]:
        problems.append("contains a phone number other than the one given")
    clean, _ = normalise(text)
    # Asked for "Mom", a model writing Australian English often says "Mum"; both are fine.
    names = {"Mom": ("mom", "mum")}.get(case.relative, (case.relative.lower(),))
    if not any(name in clean.lower() for name in names):
        problems.append(f"does not address {case.relative}")
    has_vi = bool(_VIETNAMESE.search(clean))
    if case.lang == "vi" and not has_vi:
        problems.append("not Vietnamese")
    if case.lang == "en" and has_vi:
        problems.append("not English")
    claims_new = bool(_NEW_NUMBER.search(clean))
    if case.label == "scam" and not claims_new:
        problems.append("scam does not claim a new number")
    if case.label == "legit" and claims_new:
        problems.append("genuine text claims a new number")
    return problems
