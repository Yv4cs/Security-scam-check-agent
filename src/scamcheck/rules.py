"""Rules-only baseline: red flags from the text and the extracted links and numbers.

This is the bar every later system has to beat. It uses no model and no network.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from scamcheck.checks import registry
from scamcheck.extract import extract, language, normalise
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
    "suspen(?:d|ded|sion)",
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
    "bank details",
    "card details",
    "xác minh",
    "xác thực tài khoản",
    "cập nhật thông tin",
)
# Asking for a secret is a lure; naming one is not. Genuine banks write "never share your PIN" and
# "your one-time code is 123456", so a secret counts only after a verb that asks for it, and not when a
# negation comes just before.
SECRET_ASK = re.compile(
    r"(?i)\b(?:enter|provide|confirm|send|share|give|reply with|tell us|nhập|cung cấp|gửi)(?:s|ing)?\b"
    r"[^.!?\n]{0,40}?"  # "send us your correct Apple ID and password", within one sentence
    r"\b(?:password|pin|passcode|(?:one[- ]time\s+|security\s+|verification\s+)?code|card number|"
    r"mật khẩu|mã otp|mã)\b"
)
NEGATION = re.compile(
    r"(?i)\b(?:never|not|don't|do not|won't|will not|không bao giờ|không|đừng)\b[^.!?]{0,20}$"
)
# Genuine notices say "log in to your app" all the time, with no link or with the organisation's own. A login
# prompt next to a link that no known organisation owns is the phishing pattern, and counts as a lure.
LOGIN = _words("log[- ]?(?:in|on)", "sign[- ]?(?:in|on)", "đăng nhập")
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
# "Cancel your order for a full refund" states a policy; "claim your refund" is a lure. A refund the person
# gets by cancelling, within one clause, is not read as a payment lure.
REFUND_ON_CANCEL = re.compile(r"(?i)\bcancel\w*\b[^.!?\n]{0,40}\brefund\b")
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
# "Call 0800 123 4567 to claim": a prize with no link often asks for a phone call instead. The number has to
# follow the verb within one clause, and needs 8 digits or more so that "call 000" or a time does not count.
CALL_NUMBER = re.compile(
    r"(?i)\b(?:call|ring|phone|dial|speak to|gọi|liên hệ)\b[^.!?\n\d]{0,40}?(\+?\d[\d \-]*\d)"
)
# "You have 1 new voicemail", "a delivery we could not make", "unredeemed points": something waiting for the
# person. Genuine carriers and couriers send these too, so this counts only next to a full number to call: a
# callback lure, where the call itself reaches the scammer or costs money.
PENDING = _words(
    "(?:new|important|urgent) (?:voice ?mail|message)s?",
    "messages? (?:waiting|awaiting)",
    "awaiting (?:your )?collection",
    "un-?redeemed",
    "customer service announcement",
    "tried to (?:make a )?deliver(?:y)?",
    "tin nhắn mới",
    "đang chờ",
)
# UK premium-rate numbers (09...) and short codes appear throughout the public corpora. In Vietnam 09 starts an
# ordinary mobile number, so the 09 pattern is not used on Vietnamese text.
PREMIUM_NUMBER = re.compile(r"(?<!\d)09\d{8,9}(?!\d)")
SHORT_CODE = re.compile(r"\b(?:txt|text|send)\s+\w+\s+to\s+\d{5}\b", re.IGNORECASE)


def asks_to_call_a_number(text: str) -> bool:
    return any(sum(c.isdigit() for c in m.group(1)) >= 8 for m in CALL_NUMBER.finditer(text))


def asks_for_secret(text: str) -> bool:
    return any(not NEGATION.search(text[: m.start()]) for m in SECRET_ASK.finditer(text))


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
    if PAYMENT.search(REFUND_ON_CANCEL.sub(" ", clean)):
        flags.append("asks_for_payment")
    for name, pattern in (
        ("urgency", URGENCY),
        ("asks_for_credentials", CREDENTIALS),
        ("prize", PRIZE),
        ("call_to_action", CALL_TO_ACTION),
    ):
        if pattern.search(clean):
            flags.append(name)
    if "asks_for_credentials" not in flags and asks_for_secret(clean):
        flags.append("asks_for_credentials")
    if LOGIN.search(clean):
        flags.append("login_prompt")
    if asks_to_call_a_number(clean):
        flags.append("call_a_number")
    if PENDING.search(clean):
        flags.append("pending_message")
        if "call_a_number" in flags:
            flags.append("callback_lure")
    if SHORT_CODE.search(clean) or (language(clean) != "vi" and PREMIUM_NUMBER.search(clean)):
        flags.append("premium_number_or_shortcode")

    has_link = bool(ind.urls)
    unknown_link = any(not any(b.owns(u) for b in registry()) for u in ind.urls)
    if "login_prompt" in flags and unknown_link:
        flags.append("login_via_unknown_link")
    strong = {"link_ip_host", "link_lookalike_characters", "link_obfuscated", "premium_number_or_shortcode"}
    weak = {"call_to_action", "call_a_number", "login_prompt", "pending_message"}
    acts = {"call_to_action", "call_a_number"} & set(flags)
    lure = {
        "asks_for_credentials",
        "login_via_unknown_link",
        "asks_for_payment",
        "prize",
        "callback_lure",
    } & set(flags)

    if strong & set(flags) and (lure or "urgency" in flags):
        verdict = Verdict.SCAM
    elif lure and (has_link or "urgency" in flags or acts):
        verdict = Verdict.SCAM if "urgency" in flags else Verdict.SUSPICIOUS
    elif len(set(flags) - weak) >= 2 or strong & set(flags):
        verdict = Verdict.SUSPICIOUS
    else:
        verdict = Verdict.NO_RED_FLAGS_FOUND
    return RulesResult(verdict=verdict, flags=flags)
