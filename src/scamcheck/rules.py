"""Rules-only baseline: red flags from the text and the extracted links and numbers.

This is the bar every later system has to beat. It uses no model and no network.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from scamcheck.extract import extract, normalise
from scamcheck.models import Verdict


def _words(*phrases: str) -> re.Pattern[str]:
    return re.compile(r"(?i)\b(?:" + "|".join(phrases) + r")\b")


URGENCY = _words(
    "urgent",
    "immediately",
    "final (?:notice|warning|attempt|try)",
    "within \\d+ ?(?:hours?|hrs?|days?)",
    "expires? (?:today|tonight|soon)",
    "last chance",
    "act now",
    "suspended",
    "locked",
    "blocked",
    "khẩn",
    "ngay lập tức",
    "bị khóa",
    "bị tạm khóa",
    "hết hạn",
    "cuối cùng",
)
CREDENTIALS = _words(
    "verify (?:your )?(?:account|identity|details)",
    "confirm (?:your )?(?:account|identity|details|payment)",
    "update (?:your )?(?:details|payment|billing|account)",
    "password",
    "pin",
    "log ?in",
    "sign ?in",
    "bank details",
    "card details",
    "xác minh",
    "xác thực tài khoản",
    "cập nhật thông tin",
    "mật khẩu",
)
PAYMENT = _words(
    "unpaid",
    "outstanding (?:toll|fee|balance|payment)",
    "overdue",
    "redelivery fee",
    "customs fee",
    "pay (?:now|the fee|a small fee)",
    "refund",
    "tax refund",
    "gift ?cards?",
    "crypto",
    "bitcoin",
    "phí",
    "nộp phạt",
    "hoàn tiền",
    "chuyển khoản",
)
PRIZE = _words(
    "you(?:'ve| have)? won",
    "winner",
    "prize",
    "claim (?:your|now)",
    "congratulations",
    "selected to receive",
    "free (?:entry|gift|voucher)",
    "reward points",
    "trúng thưởng",
    "nhận thưởng",
)
CALL_TO_ACTION = _words(
    "click", "tap", "visit", "go to", "call now", "reply", "txt", "text back", "nhấp", "bấm"
)
# UK premium-rate numbers (09...) and short codes appear throughout the public corpora.
PREMIUM_NUMBER = re.compile(r"(?<!\d)09\d{8,9}(?!\d)|\b(?:txt|text|send)\s+\w+\s+to\s+\d{5}\b", re.IGNORECASE)


@dataclass
class RulesResult:
    verdict: Verdict
    flags: list[str] = field(default_factory=list)


def check(text: str) -> RulesResult:
    clean, _ = normalise(text)
    ind = extract(text)
    flags: list[str] = []

    for url in ind.urls:
        if url.is_ip:
            flags.append("link_ip_host")
        if url.is_shortener:
            flags.append("link_shortener")
        if url.is_punycode:
            flags.append("link_lookalike_characters")
        if url.was_obfuscated:
            flags.append("link_obfuscated")
    for name, pattern in (
        ("urgency", URGENCY),
        ("asks_for_credentials", CREDENTIALS),
        ("asks_for_payment", PAYMENT),
        ("prize", PRIZE),
        ("call_to_action", CALL_TO_ACTION),
    ):
        if pattern.search(clean):
            flags.append(name)
    if PREMIUM_NUMBER.search(clean):
        flags.append("premium_number_or_shortcode")

    has_link = bool(ind.urls)
    strong = {"link_ip_host", "link_lookalike_characters", "link_obfuscated", "premium_number_or_shortcode"}
    lure = {"asks_for_credentials", "asks_for_payment", "prize"} & set(flags)

    if strong & set(flags) and (lure or "urgency" in flags):
        verdict = Verdict.SCAM
    elif lure and (has_link or "urgency" in flags or "call_to_action" in flags):
        verdict = Verdict.SCAM if "urgency" in flags else Verdict.SUSPICIOUS
    elif len(set(flags) - {"call_to_action"}) >= 2 or strong & set(flags):
        verdict = Verdict.SUSPICIOUS
    else:
        verdict = Verdict.NO_RED_FLAGS_FOUND
    return RulesResult(verdict=verdict, flags=flags)
