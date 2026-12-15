"""Pull links, phone numbers and email addresses out of a message.

Scam messages often hide links from filters ("hxxps://", "auspost[.]help", full-width characters), so the
text is normalised first. Extraction never makes a network call.
"""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from functools import lru_cache

import phonenumbers
import tldextract

from scamcheck.models import Indicators, Phone, Url

SHORTENERS = frozenset(
    {
        "bit.ly",
        "bit.do",
        "buff.ly",
        "cutt.ly",
        "goo.gl",
        "is.gd",
        "ow.ly",
        "rb.gy",
        "rebrand.ly",
        "shorturl.at",
        "t.co",
        "t.ly",
        "tiny.cc",
        "tinyurl.com",
        "s.id",
        "v.gd",
        "lnkd.in",
    }
)

# Defanging patterns seen in scam messages and security write-ups.
_DEFANG = [
    (re.compile(r"\bhxxp(s?)://", re.IGNORECASE), r"http\1://"),
    (re.compile(r"\s*[\[\(\{]\s*(?:\.|dot)\s*[\]\)\}]\s*", re.IGNORECASE), "."),
    (re.compile(r"\s*[\[\(\{]\s*:\s*[\]\)\}]\s*"), ":"),
]

_ZERO_WIDTH = re.compile("[\u200b‌‍⁠﻿]")

_HOST_CHARS = r"[\w\-]"  # \w is Unicode-aware, so IDN hosts are matched too
_URL_RE = re.compile(
    rf"""(?ix)
    (?<![@\w.\-])                              # not part of an email address or a longer word
    (?:(?P<scheme>https?://))?
    (?P<host>
        (?:\d{{1,3}}\.){{3}}\d{{1,3}}          # IPv4
      | (?:{_HOST_CHARS}+\.)+{_HOST_CHARS}{{2,}}
    )
    (?![\w\-@])                               # whole host only; "name.online@x.com" is an email, not a link
    (?P<port>:\d{{2,5}})?
    (?P<path>[/?\#][^\s<>"']*)?
    """
)
_EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]+@(?:[\w-]+\.)+[\w-]{2,}", re.UNICODE)
_TRAILING_PUNCT = ".,;:!?)]}'\"»”’"


@lru_cache(maxsize=1)
def _tld() -> tldextract.TLDExtract:
    # Bundled public suffix list: no download at run time, same result offline and in tests.
    # Private suffixes (github.io, vercel.app, ...) count as registries, so each site is its own domain.
    return tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)


def normalise(text: str) -> tuple[str, bool]:
    """Return text with obfuscation removed, and whether any defanging pattern was found."""
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    changed = False
    for pattern, repl in _DEFANG:
        text, n = pattern.subn(repl, text)
        changed = changed or n > 0
    return text, changed


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _make_url(raw: str, scheme: str | None, host: str, rest: str, obfuscated: bool) -> Url | None:
    host = host.lower().rstrip(".")
    is_ip = _is_ip(host)
    if is_ip:
        registered = host
    else:
        parts = _tld()(host)
        if not parts.suffix or not parts.domain:
            return None  # "file.txt", "e.g", version numbers and similar
        registered = parts.top_domain_under_public_suffix
    url = f"{(scheme or 'http://').lower()}{host}{rest}"  # old SMS spam is often all caps: HTTP://WWW...
    try:
        ascii_host = host.encode("idna").decode("ascii")
    except UnicodeError:
        ascii_host = host
    return Url(
        raw=raw,
        url=url,
        host=host,
        registered_domain=registered,
        is_ip=is_ip,
        is_shortener=host in SHORTENERS or registered in SHORTENERS,
        is_punycode=not host.isascii() or any(label.startswith("xn--") for label in ascii_host.split(".")),
        was_obfuscated=obfuscated,
    )


def extract_urls(text: str) -> list[Url]:
    clean, obfuscated = normalise(text)
    found: dict[str, Url] = {}
    for m in _URL_RE.finditer(clean):
        raw = m.group(0).rstrip(_TRAILING_PUNCT)
        path = (m.group("port") or "") + (m.group("path") or "")
        path = path.rstrip(_TRAILING_PUNCT)
        url = _make_url(raw, m.group("scheme"), m.group("host"), path, obfuscated)
        if url and url.url not in found:
            found[url.url] = url
    return list(found.values())


_PHONE_KINDS = {
    phonenumbers.PhoneNumberType.MOBILE: "mobile",
    phonenumbers.PhoneNumberType.FIXED_LINE: "fixed_line",
    phonenumbers.PhoneNumberType.TOLL_FREE: "toll_free",
    phonenumbers.PhoneNumberType.SHARED_COST: "shared_cost",
}


def extract_phones(text: str, region: str = "AU") -> list[Phone]:
    clean, _ = normalise(text)
    found: dict[str, Phone] = {}
    for m in phonenumbers.PhoneNumberMatcher(clean, region, leniency=phonenumbers.Leniency.VALID):
        e164 = phonenumbers.format_number(m.number, phonenumbers.PhoneNumberFormat.E164)
        kind = _PHONE_KINDS.get(phonenumbers.number_type(m.number), "other")
        found.setdefault(e164, Phone(raw=m.raw_string, e164=e164, kind=kind))
    return list(found.values())


def extract_emails(text: str) -> list[str]:
    clean, _ = normalise(text)
    return list(dict.fromkeys(e.lower().rstrip(_TRAILING_PUNCT) for e in _EMAIL_RE.findall(clean)))


def extract(text: str, region: str = "AU") -> Indicators:
    return Indicators(
        urls=extract_urls(text), phones=extract_phones(text, region), emails=extract_emails(text)
    )
