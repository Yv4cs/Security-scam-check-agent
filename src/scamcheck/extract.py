"""Pull links, phone numbers and email addresses out of a message.

Scam messages often hide links from filters ("hxxps://", "auspost[.]help", "auspost.c om", full-width characters), so the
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
_VI_CHARS = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.IGNORECASE)


def language(text: str) -> str:
    """'vi' when the text carries Vietnamese letters, else 'en' (the two languages supported at launch)."""
    return "vi" if len(_VI_CHARS.findall(text)) >= 2 else "en"


_DEFANG = [
    (re.compile(r"\bhxxp(s?)://", re.IGNORECASE), r"http\1://"),
    (re.compile(r"\s*[\[\(\{]\s*(?:\.|dot)\s*[\]\)\}]\s*", re.IGNORECASE), "."),
    (re.compile(r"\s*[\[\(\{]\s*:\s*[\]\)\}]\s*"), ":"),
]

_ZERO_WIDTH = re.compile("[\u200b‌‍⁠﻿]")

# "https:// x", "http:/x", "https : //x": the scheme is repaired but is not evidence on its own,
# since a line break or a careless paste can do the same.
_BROKEN_SCHEME = re.compile(r"\b(https?)[ \t]*:[ \t]*/[ \t]*/?[ \t]*(?=[\w\[])", re.IGNORECASE)

# Links split by spaces to get past filters: "https://bank.evil.c om/x", "www.evil .com", "www.evil. com".
# Only a link that starts with a scheme or "www." is repaired, so ordinary sentences are left alone.
_LINK_START = re.compile(r"\b(?:https?://|www\.)", re.IGNORECASE)
_LABEL = re.compile(r"[\w-]+")
_DOT = re.compile(r"[ \t]*\.[ \t]*")
_GAP = re.compile(r"[ \t]+")
# After "word. " only these may follow, so "see www.x.com. me too" never becomes "x.com.me".
_SPACED_TLDS = frozenset(
    {"com", "net", "org", "info", "biz", "gov", "edu", "au", "uk", "nz", "top", "xyz", "cc", "tk", "vip"}
)
_TRAILING_PUNCT = ".,;:!?)]}'\"»”’"
_LINK_END = re.compile(r"$|[\s/?#:]|[" + re.escape(_TRAILING_PUNCT) + r"]")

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


@lru_cache(maxsize=1)
def _tld() -> tldextract.TLDExtract:
    # Bundled public suffix list: no download at run time, same result offline and in tests.
    # Private suffixes (github.io, vercel.app, ...) count as registries, so each site is its own domain.
    return tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)


def _valid_host(host: str) -> bool:
    parts = _tld()(host)
    return bool(parts.suffix and parts.domain)


def _is_tld(label: str) -> bool:
    return _tld()("example." + label).suffix == label.lower()


def _rejoined_host(text: str, start: int) -> tuple[str, int] | None:
    """Read a host split by spaces from text[start:]; return it joined, and where it ends.

    Steps allowed between pieces: a dot ("a.b"), a dot with space before it ("a .b"), a dot with space
    after it when a common top-level domain follows ("a. com"), and a space inside the last label when
    the two halves make a top-level domain ("c om", "co m"). Returns None when no space was crossed,
    since the plain extractor already reads such a link.
    """
    m = _LABEL.match(text, start)
    if not m:
        return None
    labels, i, spaced, best = [m.group()], m.end(), False, None
    while True:
        dot, gap = _DOT.match(text, i), _GAP.match(text, i)
        nxt = _LABEL.match(text, (dot or gap).end()) if dot or gap else None
        if not nxt:
            break
        piece = nxt.group()
        if dot:
            before, after = dot.group().split(".")
            if after and not before and not (piece == piece.lower() and piece.lower() in _SPACED_TLDS):
                break
            labels.append(piece)
            spaced = spaced or bool(before or after)
        elif len(labels) > 1 and len(piece) <= 2 and _is_tld(labels[-1] + piece):
            labels[-1] += piece
            spaced = True
        else:
            break
        i = nxt.end()
        host = ".".join(labels)
        if spaced and _LINK_END.match(text, i) and _valid_host(host):
            best = (host, i)
    return best


def _rejoin_split_links(text: str) -> tuple[str, bool]:
    out, pos = [], 0
    for m in _LINK_START.finditer(text):
        if m.start() < pos:
            continue
        found = _rejoined_host(text, m.end())
        if found:
            host, end = found
            out += [text[pos : m.end()], host]
            pos = end
    if not out:
        return text, False
    return "".join(out) + text[pos:], True


def normalise(text: str) -> tuple[str, bool]:
    """Return text with obfuscation removed, and whether any deliberate obfuscation was found."""
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    changed = False
    for pattern, repl in _DEFANG:
        text, n = pattern.subn(repl, text)
        changed = changed or n > 0
    text = _BROKEN_SCHEME.sub(r"\1://", text)
    text, rejoined = _rejoin_split_links(text)
    return text, changed or rejoined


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


_GLUED = re.compile(r"[^\W\d_]{2,}(?=\d)")


def _www_cut(host: str) -> int:
    """Where "www." starts inside a host glued to the word before it ("details.www.x.tk"), else 0."""
    labels = host.split(".")
    for i, label in enumerate(labels[1:-1], 1):
        if label.lower() == "www":
            return len(".".join(labels[:i])) + 1
    return 0


def _trim_glued(host: str) -> str | None:
    """Drop text run on after a link's domain: "www.x.com1win150" and "www.x.com.subs16" give "www.x.com"."""
    labels = host.split(".")
    for k in range(len(labels), 1, -1):
        last = labels[k - 1]
        options = [last] if k < len(labels) else []
        if m := _GLUED.match(last):
            options.append(m.group())
        for option in options:
            candidate = ".".join([*labels[: k - 1], option])
            if _valid_host(candidate):
                return candidate
    return None


_TITLE_WORD = re.compile(r"[A-Z][a-z]+")


def _sentence_glue(host: str, scheme: str | None, path: str) -> bool:
    """Two sentences with no space between them: "over payment.Click the link", "Hello.How are you".

    Many new top-level domains are ordinary words (.click, .how, .win), so these read as links. A bare
    host whose last part is a capitalised word is taken as text, unless that word is a common domain
    ending written in title case ("Auspost.Com").
    """
    if scheme or path or host.lower().startswith("www."):
        return False
    last = host.rsplit(".", 1)[-1]
    return bool(_TITLE_WORD.fullmatch(last)) and last.lower() not in _SPACED_TLDS


def extract_urls(text: str) -> list[Url]:
    clean, obfuscated = normalise(text)
    found: dict[str, Url] = {}
    for m in _URL_RE.finditer(clean):
        raw = m.group(0).rstrip(_TRAILING_PUNCT)
        scheme, host = m.group("scheme"), m.group("host")
        path = (m.group("port") or "") + (m.group("path") or "")
        path = path.rstrip(_TRAILING_PUNCT)
        if not scheme and (cut := _www_cut(host)):
            raw, host = raw[cut:], host[cut:]
        if _sentence_glue(host, scheme, path):
            continue
        url = _make_url(raw, scheme, host, path, obfuscated)
        if url is None and (scheme or host.lower().startswith("www.")):
            trimmed = _trim_glued(host)
            if trimmed:
                url = _make_url(raw[: len(scheme or "") + len(trimmed)], scheme, trimmed, "", obfuscated)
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
