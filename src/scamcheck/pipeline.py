"""The whole check for one message: checks, classifier, gate, agent, then an answer in the message's language.

    checks (rules, brand links, optional online lookups)
      -> classifier scam score (CPU, ~15 ms)
      -> gate: checks clean AND score under the threshold -> NO_RED_FLAGS_FOUND, no LLM call
               otherwise                                  -> LLM agent (or the checks alone if none is set up)

The policy of verdict.py and agent.py holds throughout: nothing lowers what a check found, and a part that
fails (classifier, agent) can only push the answer towards SUSPICIOUS, never towards NO_RED_FLAGS_FOUND.

The answer never contains the classifier's score; the Trace does, and it is for logs only. The Trace holds no
message text.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from pydantic import BaseModel

from scamcheck import agent, checks, verdict
from scamcheck.extract import language, normalise
from scamcheck.models import Finding, Verdict

# Chosen on dev with scripts/gate.py for models/xlm-roberta-base-distill-hard-family-s2-vocab40k-onnx (int8):
# the lowest safe threshold within 3 points of the fewest LLM calls (78.8% of dev skips the LLM, no added miss;
# the same threshold as the model before vocabulary pruning). Re-run gate.py when the classifier changes.
DEFAULT_THRESHOLD = 0.02

# What to do, by language. Product text shown to the person, so it is written in both languages.
TEXT = {
    "en": {
        Verdict.SCAM: "This message shows strong signs of a scam. Do not click its link, call its number or reply.",
        Verdict.SUSPICIOUS: "This message shows warning signs. Do not use its link or number until you have checked.",
        Verdict.NO_RED_FLAGS_FOUND: "No warning signs were found. That does not prove the message is genuine.",
        "verify": "If it claims to be from an organisation, contact it through its app, its website typed in by "
        "hand, or the number on your card or bill, never through the message.",
        "official": "{name}'s website: {website}",
        "report": "Report scams to Scamwatch: scamwatch.gov.au",
        "already": "Already clicked, paid or shared details? Call your bank now, then see IDCARE (idcare.org) "
        "or ReportCyber (cyber.gov.au).",
        "classifier": "The wording is close to scam messages seen before.",
    },
    "vi": {
        Verdict.SCAM: "Tin nhắn này có dấu hiệu lừa đảo rõ ràng. Đừng bấm vào đường link, gọi số điện thoại hay "
        "trả lời tin nhắn.",
        Verdict.SUSPICIOUS: "Tin nhắn này có dấu hiệu đáng ngờ. Đừng dùng đường link hay số điện thoại trong tin "
        "cho đến khi bạn đã kiểm tra.",
        Verdict.NO_RED_FLAGS_FOUND: "Không thấy dấu hiệu cảnh báo nào. Điều đó không chứng minh tin nhắn là thật.",
        "verify": "Nếu tin nhắn tự nhận là từ một tổ chức, hãy liên hệ tổ chức đó qua ứng dụng, trang web bạn tự "
        "gõ địa chỉ, hoặc số điện thoại trên thẻ hay hóa đơn, không bao giờ qua tin nhắn.",
        "official": "Trang web của {name}: {website}",
        "report": "Báo cáo lừa đảo cho Scamwatch: scamwatch.gov.au",
        "already": "Đã bấm link, chuyển tiền hoặc cung cấp thông tin? Gọi ngay cho ngân hàng, sau đó liên hệ "
        "IDCARE (idcare.org) hoặc ReportCyber (cyber.gov.au).",
        "classifier": "Cách viết giống các tin nhắn lừa đảo đã gặp.",
    },
}


# Plain-language reasons for the keyword rules (rules.py), which raise flags but carry no explanation. Generic
# hints such as a bare "click" or "log in" are left out: alone they are not worth telling the person about.
RULE_REASONS = {
    "en": {
        "asks_for_payment": "It asks you to pay or to give card or bank details.",
        "asks_for_credentials": "It asks for a password, a code or identity details.",
        "urgency": "It pushes you to act fast, with a deadline or a threat.",
        "prize": "It offers a prize, gift or refund you did not expect.",
        "callback_lure": "It says something is waiting for you behind a number to call.",
        "call_a_number": "It asks you to call a number given in the message.",
        "premium_number_or_shortcode": "It uses a premium-rate number or a short code that can cost money.",
        "login_via_unknown_link": "It asks you to log in through a link.",
        "link_ip_host": "Its link points to a bare IP address, not a named website.",
        "link_shortener": "Its link is shortened, which hides where it goes.",
        "link_lookalike_characters": "Its link uses characters that imitate another website's name.",
        "link_obfuscated": "Its link is disguised to get past filters.",
    },
    "vi": {
        "asks_for_payment": "Tin nhắn yêu cầu bạn thanh toán hoặc cung cấp thông tin thẻ, tài khoản ngân hàng.",
        "asks_for_credentials": "Tin nhắn hỏi mật khẩu, mã xác thực hoặc thông tin cá nhân.",
        "urgency": "Tin nhắn thúc ép bạn làm ngay, kèm hạn chót hoặc lời đe dọa.",
        "prize": "Tin nhắn hứa giải thưởng, quà tặng hoặc tiền hoàn lại bạn không ngờ tới.",
        "callback_lure": "Tin nhắn nói có thứ đang chờ bạn, chỉ cần gọi một số điện thoại.",
        "call_a_number": "Tin nhắn yêu cầu bạn gọi một số điện thoại có trong tin.",
        "premium_number_or_shortcode": "Tin nhắn dùng số tính cước cao hoặc đầu số ngắn có thể mất tiền.",
        "login_via_unknown_link": "Tin nhắn yêu cầu bạn đăng nhập qua một đường link.",
        "link_ip_host": "Đường link trỏ tới một địa chỉ IP, không phải trang web có tên.",
        "link_shortener": "Đường link bị rút gọn, che giấu nơi nó dẫn tới.",
        "link_lookalike_characters": "Đường link dùng ký tự giả tên một trang web khác.",
        "link_obfuscated": "Đường link bị ngụy trang để lọt qua bộ lọc.",
    },
}


# The checks' findings (checks.py) in other languages, by finding code. English uses Finding.detail as written.
FINDING_REASONS = {
    "vi": {
        "brand_link_hidden": "Tin nhắn nhắc tới {names} nhưng dùng link rút gọn để giấu nơi link dẫn tới.",
        "brand_link_not_official": "Tin nhắn nhắc tới {names}, nhưng {domain} không phải trang web {names} dùng.",
        "domain_not_registered": "{domain} không phải trang web đã đăng ký. Link trong tin nhắn thật thì mở được.",
        "domain_registered_recently": "{domain} mới được đăng ký {when}. Trang lừa đảo thường chỉ vài ngày tuổi, "
        "còn tổ chức thật dùng trang web lâu năm.",
        "link_listed_malicious": "{service} xếp link này vào loại {threat}. Đừng mở nó.",
    },
}


def finding_reason(f: Finding, lang: str) -> str:
    """The finding in the person's language; its English detail when there is no translation."""
    template = FINDING_REASONS.get(lang, {}).get(f.code)
    if template is None:
        return f.detail
    p = dict(f.params)
    if isinstance(names := p.get("names"), list):
        p["names"] = " và ".join(names)
    if isinstance(age := p.get("age_days"), int):
        p["when"] = "hôm nay" if age == 0 else f"{age} ngày trước"
    try:
        return template.format(**p)
    except KeyError:  # a finding without the facts its template needs
        return f.detail


class Reason(BaseModel):
    quote: str = ""  # text copied from the message; empty when the reason is about the message as a whole
    why: str
    source: str  # the check that produced it, "model" for the agent, "classifier"


class Answer(BaseModel):
    verdict: Verdict
    lang: str
    summary: str
    reasons: list[Reason] = []
    advice: str = ""  # the agent's advice, when it ran
    next_steps: list[str] = []


@dataclass
class Trace:
    """What happened, for logs. No message text."""

    ms: dict[str, float] = field(default_factory=dict)
    score: float | None = None
    gate: str = ""  # "skipped_llm", "agent", "checks_only"
    flags: list[str] = field(default_factory=list)
    agent_failed: bool = False
    dropped_reasons: int = 0


@dataclass
class Pipeline:
    classifier: object | None = None  # scamcheck.classifier.Classifier
    llm: object | None = None  # scamcheck.llm.LLM
    rdap: object | None = None  # scamcheck.rdap.RdapClient; None keeps every check offline
    services: list = field(default_factory=list)  # reputation services, see reputation.services_from_env
    threshold: float = DEFAULT_THRESHOLD

    def run(self, text: str) -> tuple[Answer, Trace]:
        trace = Trace()
        lang = language(text)

        t = time.perf_counter()
        if self.rdap is not None:
            decision = verdict.check_online(text, self.rdap, self.services)
        else:
            decision = verdict.check_offline(text)
        trace.ms["checks"] = _ms(t)

        t = time.perf_counter()
        score = None
        if self.classifier is not None:
            try:
                score = self.classifier.scam_score(text)
            except Exception:  # noqa: BLE001 - any failure sends the message on; it never clears it
                trace.flags.append("classifier_failed")
        trace.ms["classifier"] = _ms(t)
        trace.score = score

        reasons = [
            Reason(quote=f.quote, why=finding_reason(f, lang), source=r.check)
            for r in decision.checks
            for f in r.findings
        ]
        clean = decision.verdict == Verdict.NO_RED_FLAGS_FOUND
        if clean and score is not None and score < self.threshold:
            trace.gate = "skipped_llm"
            final, advice = Verdict.NO_RED_FLAGS_FOUND, ""
        elif self.llm is not None:
            trace.gate = "agent"
            t = time.perf_counter()
            result = agent.review(text, self.llm, decision)
            trace.ms["agent"] = _ms(t)
            trace.agent_failed = "agent_failed" in result.flags
            trace.dropped_reasons = result.dropped_reasons
            final, advice = result.verdict, result.advice
            reasons += [Reason(quote=r.quote, why=r.why, source="model") for r in result.reasons]
            if (
                not result.reasons and final != Verdict.NO_RED_FLAGS_FOUND
            ):  # never a warning under a clear verdict
                reasons += _rule_reasons(decision.flags, lang)
        else:
            # No model to read it: the checks decide, and a high or missing score alone is a warning sign.
            trace.gate = "checks_only"
            final, advice = decision.verdict, ""
            reasons += _rule_reasons(decision.flags, lang)
            if clean:
                final = Verdict.SUSPICIOUS
                reasons.append(Reason(why=TEXT[lang]["classifier"], source="classifier"))
        trace.flags += decision.flags

        return Answer(
            verdict=final,
            lang=lang,
            summary=TEXT[lang][final],
            reasons=reasons,
            advice=advice,
            next_steps=_next_steps(text, final, lang),
        ), trace


def _rule_reasons(flags: list[str], lang: str) -> list[Reason]:
    words = RULE_REASONS[lang]
    return [Reason(why=words[f], source="rules") for f in dict.fromkeys(flags) if f in words]


def _next_steps(text: str, final: Verdict, lang: str) -> list[str]:
    words = TEXT[lang]
    steps = [words["verify"]]
    clean, _ = normalise(text)
    for brand, _ in checks.brand_mentions(clean):
        steps.append(words["official"].format(name=brand.name, website=brand.channels.website))
    if final != Verdict.NO_RED_FLAGS_FOUND:
        steps += [words["report"], words["already"]]
    return steps


def _ms(start: float) -> float:
    return round(1000 * (time.perf_counter() - start), 1)
