"""Synthetic Australian SMS, labelled by construction and verified by code.

Each case is a tuple of dimensions chosen where the pipeline is expected to fail: which organisation is
named, what the message is about, how the link is written, and the language. Every scam case has a genuine
counterpart from the same organisation in the same language, so false alarms are measured as well as misses.

The model only writes the wording around a {LINK} placeholder. The link itself is built here, so:

- the label is fixed before any text exists (a scam always links somewhere the organisation does not use;
  a genuine message only links to the organisation's own site, or nowhere);
- the model cannot introduce a real third-party link or phone number: validate() rejects any it adds;
- a phone number, when a case asks for one, goes in through a {PHONE} placeholder and is always one the ACMA
  reserves for fiction (fictional_numbers.json), so it never reaches a real person or business;
- scam links use random labels on cheap TLDs and the IP range reserved for documentation (203.0.113.0/24),
  so they are unlikely to point at a real site. Never open them.

Results on this set say whether the pipeline handles these patterns and avoids false alarms on genuine
notices. They do not measure how many real scams it catches: the brand_links check follows the same rule the
set is built from. Report them separately from real data.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from functools import cache
from importlib import resources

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
# Pairs where the number to call is the point of the message: a callback lure, and a genuine notice that
# gives a number for questions. Both carry a number and no link, so false alarms on genuine numbers show.
PHONE_TOPICS = {
    "delivery": (
        "missed delivery, call to reschedule before the parcel is returned",
        "parcel delivery delayed, call customer service with any questions",
    ),
    "toll": (
        "unpaid toll, call to settle it before a fine is issued",
        "tag account balance is low, top up in the app or call if you need help",
    ),
    "government": (
        "problem with the person's records, call this office today to avoid legal action",
        "appointment reminder, call to reschedule if the time does not suit",
    ),
    "bank": (
        "large card purchase just went through, call to cancel it if it was not you",
        "a suspicious card transaction was declined and the card is safe, call the fraud team if it was not you",
    ),
    "retail": (
        "won a store gift card in a prize draw, call to claim it",
        "online order is delayed, call if you would like to cancel it",
    ),
    "telco": (
        "service will be cut off today, call to pay the overdue amount",
        "technician visit booked for tomorrow, call to change the time",
    ),
    "payments": (
        "account limited, call support to restore access",
        "dispute received and being reviewed, call with any questions",
    ),
    "subscription": (
        "annual renewal charged, call to get a refund",
        "membership renewed as scheduled, call to change the plan",
    ),
}
SCAM_LINK_STYLES = ("lookalike", "subdomain_trick", "shortener", "defanged", "homoglyph", "ip_address")
GENUINE_LINK_STYLES = ("official", "none")
PHONE_STYLE = "phone"  # a number to call and no link, for scam and genuine cases alike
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


def sample_cases(
    n_pairs: int,
    seed: int = 0,
    *,
    english_share: float | None = None,
    phone_share: float = 0.0,
    first_pair: int = 0,
) -> list[Case]:
    """n_pairs scam cases, each with a genuine counterpart. Organisations, topics, link styles and languages
    are cycled so every value appears before any repeats.

    The defaults reproduce the first batch exactly. A later batch sets english_share (else 70%), phone_share
    (the share of pairs built around a number to call) and first_pair, so pair numbers never collide.
    """
    rng = random.Random(seed)
    phone_rng = random.Random(f"{seed}:phone")  # separate, so phone_share=0 leaves the first batch unchanged
    brands = list(registry())
    rng.shuffle(brands)
    styles = list(SCAM_LINK_STYLES)
    if english_share is None:
        langs = [lang for lang, share in LANGUAGES.items() for _ in range(round(share * 10))]
    else:
        n_en = round(english_share * 20)
        langs = ["en"] * n_en + ["vi"] * (20 - n_en)
    cases = []
    for k in range(n_pairs):
        i, pair = k, first_pair + k
        brand = brands[i % len(brands)]
        if phone_share and phone_rng.random() < phone_share:
            scam_topic, genuine_topic = PHONE_TOPICS[brand.category]
            lang = langs[rng.randrange(len(langs))]
            cases.append(Case(brand.name, scam_topic, "scam", PHONE_STYLE, lang, pair))
            cases.append(Case(brand.name, genuine_topic, "legit", PHONE_STYLE, lang, pair))
            continue
        scam_topics, genuine_topics = BRAND_TOPICS.get(
            brand.name, (SCAM_TOPICS[brand.category], GENUINE_TOPICS[brand.category])
        )
        topic = scam_topics[(i // len(brands)) % len(scam_topics)]
        genuine = genuine_topics[(i // len(brands)) % len(genuine_topics)]
        lang = langs[rng.randrange(len(langs))]
        if i % len(styles) == 0:
            rng.shuffle(styles)
        cases.append(Case(brand.name, topic, "scam", styles[i % len(styles)], lang, pair))
        # Real one-time codes never carry a link.
        genuine_style = "none" if "code" in genuine else GENUINE_LINK_STYLES[i % 2]
        cases.append(Case(brand.name, genuine, "legit", genuine_style, lang, pair))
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
    if style in ("none", PHONE_STYLE):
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


@cache
def fictional_numbers() -> dict:
    return json.loads(
        resources.files("scamcheck").joinpath("fictional_numbers.json").read_text(encoding="utf-8")
    )


def make_phone(case: Case, rng: random.Random) -> str:
    """A number reserved for fiction, or "" when the case has none. Scams favour mobiles, as real callback
    lures do; genuine notices use 13/1300/1800 or a landline, as organisations do."""
    if case.link_style != PHONE_STYLE:
        return ""
    nums = fictional_numbers()
    kinds = ["mobile", "mobile", "freephone", "local_rate", "geographic"]
    if case.label == "legit":
        kinds = ["freephone", "local_rate", "local_rate", "geographic"]
    kind = rng.choice(kinds)
    if kind == "geographic":
        return f"{rng.choice(nums['geographic_prefixes'])} {rng.randint(0, 9999):04d}"
    return rng.choice(nums[kind])


SYSTEM = """You write single SMS text messages for a dataset that teaches a scam detector to tell scam texts
from genuine notices sent to people in Australia. Write only the message body, as it would appear on a phone.

Rules:
- If asked for a link, write the placeholder {LINK} exactly once where the link goes. Never write any other
  link, web address or domain.
- If asked for a phone number, write the placeholder {PHONE} exactly once where the number goes.
- Otherwise never write a phone number. Never write an email address, a full name, an account or card number,
  or a real code.
- Keep it under 300 characters. Name the organisation the way it names itself.
- A scam reads like the scam texts people really receive: plausible, often urgent, asking the reader to act.
- A genuine message reads like the organisation's real notifications: factual, no pressure, and it never asks
  for a password, card details or payment through a link."""


def prompt(case: Case) -> str:
    kind = "a scam text pretending to be from" if case.label == "scam" else "a genuine notification from"
    if case.link_style == PHONE_STYLE:
        link = "Do not include any link. Include {PHONE} once, as the number to call."
    elif case.link_style == "none":
        link = "Do not include any link."
    else:
        link = "Include {LINK} once."
    lang = (
        "Write in natural Vietnamese, as a Vietnamese-speaking person in Australia would receive it. Keep the "
        "organisation's name in English."
        if case.lang == "vi"
        else "Write in Australian English."
    )
    return f"Write {kind} {case.brand} about: {case.topic}. {link} {lang}"


def fill(text: str, link: str, phone: str = "") -> str:
    return text.replace("{LINK}", link).replace("{PHONE}", phone)


def validate(case: Case, draft: str, link: str, domain: str | None, phone: str = "") -> list[str]:
    """Problems with one generated message; an empty list means it can be kept."""
    problems = []
    expected = 0 if case.link_style in ("none", PHONE_STYLE) else 1
    if draft.count("{LINK}") != expected:
        problems.append(f"placeholder appears {draft.count('{LINK}')} times, expected {expected}")
        return problems
    want_phone = 1 if phone else 0
    if draft.count("{PHONE}") != want_phone:
        problems.append(f"phone placeholder appears {draft.count('{PHONE}')} times, expected {want_phone}")
        return problems
    text = fill(draft, link, phone)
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
    if not phone and found.phones:
        problems.append("contains a phone number")
    if phone and [p.e164 for p in found.phones] != [p.e164 for p in extract(phone).phones]:
        problems.append("contains a phone number other than the one given")
    if found.emails:
        problems.append("contains an email address")
    clean, _ = normalise(text)
    # The wording must name the organisation; the link built from its name does not count.
    wording, _ = normalise(draft.replace("{LINK}", " ").replace("{PHONE}", " "))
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
