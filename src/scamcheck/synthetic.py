"""Synthetic Australian SMS, labelled by construction and verified by code.

Each case is a tuple of dimensions chosen where the pipeline is expected to fail: which organisation is
named, what the message is about, how the link is written, and the language. Every scam case has a genuine
counterpart from the same organisation in the same language, so false alarms are measured as well as misses.

The model only writes the wording around a {LINK} placeholder. The link itself is built here, so:

- the label is fixed before any text exists (a scam always links somewhere the organisation does not use;
  a genuine message only links to the organisation's own site, or nowhere);
- the model cannot introduce a real third-party link or phone number: validate() rejects any it adds;
- scam links use random labels on cheap TLDs and the IP range reserved for documentation (203.0.113.0/24),
  so they are unlikely to point at a real site. Never open them.

Results on this set say whether the pipeline handles these patterns and avoids false alarms on genuine
notices. They do not measure how many real scams it catches: the brand_links check follows the same rule the
set is built from. Report them separately from real data.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import asdict, dataclass

from scamcheck.checks import Brand, brand_mentions, registry
from scamcheck.extract import SHORTENERS, extract, normalise

SCAM_TOPICS = {
    "delivery": [
        "parcel on hold because the address is incomplete",
        "unpaid redelivery fee",
        "customs fee due",
    ],
    "toll": ["unpaid toll notice", "overdue toll with a late penalty"],
    "government": ["account suspended pending identity check"],
    "bank": [
        "account locked after suspicious sign-in",
        "large payment to confirm or cancel",
        "new payee added",
    ],
    "retail": ["reward points about to expire", "prize from a customer survey"],
    "telco": ["overdue bill and service cut-off", "loyalty reward to claim"],
    "payments": ["account limited until details are confirmed"],
    "subscription": ["payment failed and membership will be cancelled"],
}
GENUINE_TOPICS = {
    "delivery": [
        "parcel delivered",
        "parcel ready to collect at the Post Office with photo ID",
        "delivery today",
    ],
    "toll": ["monthly statement available in the app", "tag account topped up as scheduled"],
    "government": ["new message in the myGov inbox"],
    "bank": ["one-time code for a sign-in the customer started", "card purchase alert, no action needed"],
    "retail": ["order ready for pick-up", "points balance update"],
    "telco": ["bill is ready, paid by direct debit", "data usage at 80 per cent"],
    "payments": ["receipt for a payment the customer made"],
    "subscription": ["receipt for a renewal the customer set up"],
}
# Government agencies each have their own lures and notices.
BRAND_TOPICS = {
    "Australian Taxation Office": (
        ["tax refund waiting to be claimed", "tax debt with a penalty unless paid today"],
        ["notice of assessment available in myGov", "reminder that a tax return is due, lodge it yourself"],
    ),
    "myGov": (
        ["account suspended pending identity check", "unread secure message, sign in to read it"],
        ["new message in the myGov inbox", "sign-in code for a sign-in the person started"],
    ),
    "Amazon": (
        ["order on hold because the payment was declined", "suspicious purchase to cancel"],
        ["order shipped", "order delivered"],
    ),
    "Services Australia": (
        ["Medicare rebate waiting to be paid", "Centrelink payment on hold"],
        ["Centrelink payment made", "appointment reminder"],
    ),
}
SCAM_LINK_STYLES = ("lookalike", "subdomain_trick", "shortener", "defanged", "homoglyph", "ip_address")
GENUINE_LINK_STYLES = ("official", "none")
LANGUAGES = {"en": 0.7, "vi": 0.3}

_WORDS = (
    "track",
    "delivery",
    "verify",
    "secure",
    "help",
    "support",
    "update",
    "pay",
    "refund",
    "au",
    "online",
)
_TLDS = ("top", "xyz", "info", "help", "online", "click", "live", "shop", "site", "icu", "cc")
_SHORTENERS = ("bit.ly", "tinyurl.com", "cutt.ly", "t.ly", "rb.gy", "is.gd")
assert set(_SHORTENERS) <= SHORTENERS
_HOMOGLYPHS = {"a": "а", "o": "о", "e": "е", "c": "с", "p": "р"}  # Cyrillic
_VIETNAMESE = re.compile(
    "[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.IGNORECASE
)
# A genuine message must not ask for what scams ask for. Kept narrow: "we will never ask for your password"
# is a normal line in real bank messages.
_SCAM_ASK = re.compile(
    r"(?i)\b(?:verify|confirm|update|validate)\s+(?:your\s+)?(?:account|details|identity|payment|card|"
    r"information)\b|\bpay\s+(?:now|the\s+fee)\b|\b(?:suspended|locked|unpaid|overdue|penalty)\b|"
    r"\bxác\s+minh\b|\bbị\s+khóa\b|\bthanh\s+toán\s+ngay\b"
)


@dataclass(frozen=True)
class Case:
    brand: str
    topic: str
    label: str  # scam or legit
    link_style: str
    lang: str
    pair: int  # scam and genuine cases from the same draw share a pair number

    @property
    def key(self) -> str:
        raw = "|".join(str(v) for v in asdict(self).values())
        return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _brand(name: str) -> Brand:
    return next(b for b in registry() if b.name == name)


def sample_cases(n_pairs: int, seed: int = 0) -> list[Case]:
    """n_pairs scam cases, each with a genuine counterpart. Organisations, topics, link styles and languages
    are cycled so every value appears before any repeats."""
    rng = random.Random(seed)
    brands = list(registry())
    rng.shuffle(brands)
    styles = list(SCAM_LINK_STYLES)
    langs = [lang for lang, share in LANGUAGES.items() for _ in range(round(share * 10))]
    cases = []
    for i in range(n_pairs):
        brand = brands[i % len(brands)]
        scam_topics, genuine_topics = BRAND_TOPICS.get(
            brand.name, (SCAM_TOPICS[brand.category], GENUINE_TOPICS[brand.category])
        )
        topic = scam_topics[(i // len(brands)) % len(scam_topics)]
        genuine = genuine_topics[(i // len(brands)) % len(genuine_topics)]
        lang = langs[rng.randrange(len(langs))]
        if i % len(styles) == 0:
            rng.shuffle(styles)
        cases.append(Case(brand.name, topic, "scam", styles[i % len(styles)], lang, i))
        # Real one-time codes never carry a link.
        genuine_style = "none" if "code" in genuine else GENUINE_LINK_STYLES[i % 2]
        cases.append(Case(brand.name, genuine, "legit", genuine_style, lang, i))
    return cases


def _token(brand: Brand) -> str:
    return brand.primary.split(".")[0]


def make_link(case: Case, rng: random.Random) -> tuple[str, str | None]:
    """(text to put in the message, expected registered domain). The domain is None for a shortener, an IP
    address or no link."""
    brand = _brand(case.brand)
    rand = "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(rng.randint(3, 5)))
    path = "/" + "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(6))
    tld = rng.choice(_TLDS)
    word = rng.choice(_WORDS)
    style = case.link_style
    if style == "none":
        return "", None
    if style == "official":
        sub = "" if brand.primary.startswith("my.") else rng.choice(["", "www."])
        return f"https://{sub}{brand.primary}{path}", brand.primary
    if style == "lookalike":
        domain = f"{_token(brand)}-{word}-{rand}.{tld}"
        return f"https://{domain}{path}", domain
    if style == "subdomain_trick":
        domain = f"{word}-{rand}.{tld}"
        return f"https://{brand.primary}.{domain}{path}", domain
    if style == "defanged":
        domain = f"{_token(brand)}-{word}-{rand}.{tld}"
        return f"hxxps://{domain.replace('.', '[.]')}{path}", domain
    if style == "homoglyph":
        token = _token(brand)
        i = next((k for k, ch in enumerate(token) if ch in _HOMOGLYPHS), 0)
        fake = token[:i] + _HOMOGLYPHS.get(token[i], token[i]) + token[i + 1 :]
        domain = f"{fake}-{rand}.com"
        return f"https://{domain}{path}", domain
    if style == "shortener":
        return f"{rng.choice(_SHORTENERS)}/{rand}{path[1:4]}", None
    if style == "ip_address":
        return f"http://203.0.113.{rng.randint(2, 254)}{path}", None
    raise ValueError(f"unknown link style {style}")


SYSTEM = """You write single SMS text messages for a dataset that teaches a scam detector to tell scam texts
from genuine notices sent to people in Australia. Write only the message body, as it would appear on a phone.

Rules:
- If asked for a link, write the placeholder {LINK} exactly once where the link goes. Never write any other
  link, web address or domain.
- Never write a phone number, an email address, a full name, an account or card number, or a real code.
- Keep it under 300 characters. Name the organisation the way it names itself.
- A scam reads like the scam texts people really receive: plausible, often urgent, asking the reader to act.
- A genuine message reads like the organisation's real notifications: factual, no pressure, and it never asks
  for a password, card details or payment through a link."""


def prompt(case: Case) -> str:
    kind = "a scam text pretending to be from" if case.label == "scam" else "a genuine notification from"
    link = "Include {LINK} once." if case.link_style != "none" else "Do not include any link."
    lang = (
        "Write in natural Vietnamese, as a Vietnamese-speaking person in Australia would receive it. Keep the "
        "organisation's name in English."
        if case.lang == "vi"
        else "Write in Australian English."
    )
    return f"Write {kind} {case.brand} about: {case.topic}. {link} {lang}"


def fill(text: str, link: str) -> str:
    return text.replace("{LINK}", link)


def validate(case: Case, draft: str, link: str, domain: str | None) -> list[str]:
    """Problems with one generated message; an empty list means it can be kept."""
    problems = []
    expected = 0 if case.link_style == "none" else 1
    if draft.count("{LINK}") != expected:
        problems.append(f"placeholder appears {draft.count('{LINK}')} times, expected {expected}")
        return problems
    text = fill(draft, link)
    if not 30 <= len(text) <= 400:
        problems.append(f"length {len(text)}")
    found = extract(text)
    hosts = [u.registered_domain for u in found.urls]
    if expected == 0 and hosts:
        problems.append(f"added links: {hosts}")
    if expected == 1:
        if len(found.urls) != 1:
            problems.append(f"expected one link, found {len(found.urls)}")
        elif domain and found.urls[0].registered_domain != domain:
            problems.append(f"link parsed as {found.urls[0].registered_domain}, expected {domain}")
    if found.phones:
        problems.append("contains a phone number")
    if found.emails:
        problems.append("contains an email address")
    clean, _ = normalise(text)
    # The wording must name the organisation; the link built from its name does not count.
    wording, _ = normalise(draft.replace("{LINK}", " "))
    if case.brand not in {b.name for b, _ in brand_mentions(wording)}:
        problems.append(f"does not name {case.brand}")
    has_vi = bool(_VIETNAMESE.search(clean))
    if case.lang == "vi" and not has_vi:
        problems.append("not Vietnamese")
    if case.lang == "en" and has_vi:
        problems.append("not English")
    if case.label == "legit" and _SCAM_ASK.search(clean):
        problems.append("genuine message asks for what scams ask for")
    return problems
