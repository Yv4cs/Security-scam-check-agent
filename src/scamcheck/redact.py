"""Remove the sender's or recipient's personal data before a message leaves the server.

What is removed: payment card numbers, tax file numbers, Medicare numbers, BSB and account numbers,
one-time codes, and the local part of email addresses. What is kept on purpose: links, sender IDs and phone
numbers, because they are the evidence the checks need.

Numbers are only redacted when their checksum is valid (Luhn, TFN, Medicare), so prices, order numbers and
tracking numbers stay readable. The TFN checksum still passes about one 8- or 9-digit number in eleven, so a
number right after "call", "text", "dial" and the like is read as a phone number and kept, unless "TFN" or
"tax file" is named closer to it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable

from scamcheck.models import Redaction

_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_MEDICARE_RE = re.compile(r"(?<!\d)[2-6]\d{3}[ ]?\d{5}[ ]?\d(?:[ /-]?\d)?(?!\d)")
_TFN_RE = re.compile(r"(?<!\d)\d{3}[ ]?\d{3}[ ]?\d{2,3}(?!\d)")
# The words just before a TFN candidate, back to the previous digit or sentence end.
_TFN_CONTEXT_RE = re.compile(r"[^\d.!?\n]{0,40}$")
_TFN_CUE_RE = re.compile(r"(?i)\b(?:tfn|tax file)")
_PHONE_CUE_RE = re.compile(
    r"(?i)(?:\b(?:call|ring|dial|phone|tel|mob(?:ile)?|contact|text|txt|sms|whatsapp|viber|zalo|gọi|liên hệ)\b"
    r"|\+\s*$)"
)
_COUNTRY_CODE_RE = re.compile(r"\+\d{1,3}[ -]?$")  # "+61 412 345 678"
# "\s*(?:[:#]\s*)?" rather than "\s*[:#]?\s*": with no colon, two \s* in a row can split a run of spaces in n ways,
# which is quadratic on a long run (CodeQL py/polynomial-redos).
_BSB_RE = re.compile(r"(?i)(\bBSB\s*(?:[:#]\s*)?)(\d{3}[- ]?\d{3})(?!\d)")
_ACCOUNT_RE = re.compile(
    r"(?i)(\b(?:acc(?:ount)?(?:\s*(?:no\.?|number|#))?|số tài khoản|stk)\s*(?:[:#]\s*)?)(\d[\d ]{4,12}\d)(?!\d)"
)
_CODE_BEFORE_RE = re.compile(
    r"(?i)(\b(?:verification code|security code|passcode|otp|code|pin|mã otp|mã xác (?:thực|nhận)|mã)\b"
    r"[^\d\n]{0,20})(\d{4,8})(?!\d)"
)
_CODE_AFTER_RE = re.compile(r"(?i)(?<!\d)(\d{4,8})(?=\s+is\s+your\s+(?:\w+\s+)?(?:code|otp|passcode|pin)\b)")
_EMAIL_RE = re.compile(r"(?<![\w.+-])([\w.+-]+)(@(?:[\w-]+\.)+[\w-]{2,})", re.UNICODE)


def _digits(s: str) -> list[int]:
    return [int(c) for c in s if c.isdigit()]


def luhn_ok(number: str) -> bool:
    d = _digits(number)
    if not 13 <= len(d) <= 19:
        return False
    total = 0
    for i, x in enumerate(reversed(d)):
        if i % 2 == 1:
            x = x * 2 - 9 if x > 4 else x * 2
        total += x
    return total % 10 == 0


def tfn_ok(number: str) -> bool:
    d = _digits(number)
    weights = {9: [1, 4, 3, 7, 5, 8, 6, 9, 10], 8: [10, 7, 8, 4, 6, 3, 5, 1]}.get(len(d))
    if weights is None or len(set(d)) == 1:
        return False
    return sum(a * b for a, b in zip(d, weights, strict=True)) % 11 == 0


def medicare_ok(number: str) -> bool:
    d = _digits(number)
    if len(d) not in (10, 11) or d[0] not in range(2, 7) or d[9] == 0:
        return False
    weights = [1, 3, 7, 9, 1, 3, 7, 9]
    return sum(a * b for a, b in zip(d[:8], weights, strict=True)) % 10 == d[8]


def _phone_context(before: str) -> bool:
    """True when the words before a number say it is a phone number and nothing names a TFN after that."""
    if _COUNTRY_CODE_RE.search(before):
        return True
    window = _TFN_CONTEXT_RE.search(before)
    words = window.group(0) if window else ""
    phone = [m.end() for m in _PHONE_CUE_RE.finditer(words)]
    tfn = [m.end() for m in _TFN_CUE_RE.finditer(words)]
    return bool(phone) and (not tfn or max(phone) > max(tfn))


def _replace_checked(
    text: str, pattern: re.Pattern[str], label: str, valid: Callable[[str], bool], counts: Counter[str]
) -> str:
    def repl(m: re.Match[str]) -> str:
        if not valid(m.group(0)):
            return m.group(0)
        if label == "TFN" and _phone_context(text[: m.start()]):
            return m.group(0)
        counts[label] += 1
        return f"[{label}]"

    return pattern.sub(repl, text)


def _replace_group(text: str, pattern: re.Pattern[str], label: str, group: int, counts: Counter[str]) -> str:
    def repl(m: re.Match[str]) -> str:
        counts[label] += 1
        start, end = m.span(group)
        s0 = m.start(0)
        whole = m.group(0)
        return whole[: start - s0] + f"[{label}]" + whole[end - s0 :]

    return pattern.sub(repl, text)


def redact(text: str) -> Redaction:
    counts: Counter[str] = Counter()
    text = _replace_checked(text, _CARD_RE, "CARD", luhn_ok, counts)
    text = _replace_checked(text, _MEDICARE_RE, "MEDICARE", medicare_ok, counts)
    text = _replace_checked(text, _TFN_RE, "TFN", tfn_ok, counts)
    text = _replace_group(text, _BSB_RE, "BSB", 2, counts)
    text = _replace_group(text, _ACCOUNT_RE, "ACCOUNT", 2, counts)
    text = _replace_group(text, _CODE_BEFORE_RE, "CODE", 2, counts)
    text = _replace_group(text, _CODE_AFTER_RE, "CODE", 1, counts)
    text = _replace_group(text, _EMAIL_RE, "EMAIL", 1, counts)
    return Redaction(text=text, counts=dict(counts))
