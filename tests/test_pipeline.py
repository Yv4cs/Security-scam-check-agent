import json

import httpx

from scamcheck.llm import LLM
from scamcheck.models import Finding, Verdict
from scamcheck.pipeline import Pipeline, finding_reason, language
from scamcheck.rdap import Registration


class FakeClassifier:
    def __init__(self, score: float | None):
        self.score = score

    def scam_score(self, text: str) -> float:
        if self.score is None:
            raise RuntimeError("model file missing")
        return self.score


def fake_llm(reply: dict | None, calls: list | None = None) -> LLM:
    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request)
        if reply is None:
            return httpx.Response(500)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    return LLM(model="m", retries=0, transport=httpx.MockTransport(handler))


PLAIN = "Running late, see you at 6"
IMPERSONATION = "Australia Post: your parcel is on hold, pay the fee at https://auspost-redelivery.top/pay"
VI = "Đơn hàng của bạn đang bị giữ, vui lòng thanh toán phí"


def test_language():
    assert language(PLAIN) == "en"
    assert language(VI) == "vi"


def test_clean_and_low_score_skips_the_llm():
    calls: list = []
    answer, trace = Pipeline(FakeClassifier(0.001), fake_llm(None, calls)).run(PLAIN)
    assert answer.verdict == Verdict.NO_RED_FLAGS_FOUND
    assert trace.gate == "skipped_llm" and calls == []
    assert "scamwatch" not in " ".join(answer.next_steps)  # report steps only when something was found


def test_high_score_goes_to_the_agent():
    llm = fake_llm({"verdict": "NO_RED_FLAGS_FOUND", "reasons": [], "advice": "Looks like a normal text."})
    answer, trace = Pipeline(FakeClassifier(0.9), llm).run(PLAIN)
    assert trace.gate == "agent"
    assert answer.verdict == Verdict.NO_RED_FLAGS_FOUND and answer.advice == "Looks like a normal text."


def test_without_a_model_a_high_score_alone_is_suspicious():
    answer, trace = Pipeline(FakeClassifier(0.9), None).run(PLAIN)
    assert trace.gate == "checks_only"
    assert answer.verdict == Verdict.SUSPICIOUS
    assert [r.source for r in answer.reasons] == ["classifier"]


def test_a_failed_classifier_never_clears_a_message():
    answer, trace = Pipeline(FakeClassifier(None), None).run(PLAIN)
    assert answer.verdict == Verdict.SUSPICIOUS and "classifier_failed" in trace.flags


def test_a_check_finding_is_never_skipped_or_lowered():
    llm = fake_llm({"verdict": "NO_RED_FLAGS_FOUND", "reasons": [], "advice": ""})
    answer, trace = Pipeline(FakeClassifier(0.0), llm).run(IMPERSONATION)
    assert trace.gate == "agent"
    assert answer.verdict != Verdict.NO_RED_FLAGS_FOUND
    assert any(r.source == "brand_links" for r in answer.reasons)
    assert any("auspost.com.au" in step for step in answer.next_steps)  # the official site, not the link


def test_a_failed_agent_gives_at_least_suspicious():
    answer, trace = Pipeline(FakeClassifier(0.9), fake_llm(None)).run(PLAIN)
    assert answer.verdict == Verdict.SUSPICIOUS and trace.agent_failed


def test_the_answer_is_in_the_message_language_and_has_no_score():
    answer, _ = Pipeline(FakeClassifier(0.9), None).run(VI)
    assert answer.lang == "vi" and "Tin nhắn" in answer.summary
    assert "0.9" not in answer.model_dump_json()


def test_keyword_rules_explain_themselves_when_no_model_runs():
    answer, _ = Pipeline(FakeClassifier(0.9), None).run("Your account is locked. Verify your password now")
    assert answer.verdict != Verdict.NO_RED_FLAGS_FOUND
    assert any(r.source == "rules" for r in answer.reasons)
    vi, _ = Pipeline(FakeClassifier(0.9), None).run("Tài khoản bị khóa, vui lòng cung cấp mật khẩu ngay")
    assert all(r.why and "the" not in r.why.split() for r in vi.reasons)  # reasons in Vietnamese


def test_a_merchant_name_in_a_bank_alert_is_not_a_link():
    alert = "CommBank: you made a purchase of $12.99 at APPLE.COM/BILL. View it in the CommBank app."
    answer, _ = Pipeline(FakeClassifier(0.001), None).run(alert)
    assert answer.verdict == Verdict.NO_RED_FLAGS_FOUND
    # a lower-case or full link to the same place is still checked
    answer, _ = Pipeline(FakeClassifier(0.001), None).run("CommBank: confirm your payment at apple.com/bill")
    assert any(r.source == "brand_links" for r in answer.reasons)


def test_a_vietnamese_mobile_number_is_not_premium_rate():
    answer, _ = Pipeline(FakeClassifier(0.001), None).run(
        "Mẹ ơi tối nay về muộn, có gì gọi con số 0912345678 nhé"
    )
    assert not any("premium" in r.why for r in answer.reasons)
    uk = Pipeline(FakeClassifier(0.9), None).run("Urgent! Please call 0906346330 to claim your prize")[0]
    assert any("premium-rate" in r.why for r in uk.reasons)


def test_no_warning_reasons_under_a_clear_verdict():
    llm = fake_llm({"verdict": "NO_RED_FLAGS_FOUND", "reasons": [], "advice": "A normal family message."})
    answer, _ = Pipeline(FakeClassifier(0.9), llm).run("Mum, call me on 0412 345 678 when you land")
    assert answer.verdict == Verdict.NO_RED_FLAGS_FOUND and answer.reasons == []


class UnregisteredRdap:
    def lookup(self, domain: str) -> Registration:
        return Registration(domain, exists=False, registered=None)


def test_check_findings_are_in_the_message_language():
    vi = "Australia Post: bưu kiện của bạn đang bị giữ, vui lòng thanh toán phí tại https://auspost-redelivery.top/pay"
    answer, _ = Pipeline(FakeClassifier(0.9), None, rdap=UnregisteredRdap()).run(vi)
    why = {r.source: r.why for r in answer.reasons}
    assert answer.lang == "vi" and answer.verdict == Verdict.SCAM
    assert why["brand_links"].startswith("Tin nhắn nhắc tới Australia Post, nhưng auspost-redelivery.top")
    assert why["domain_age"].startswith("auspost-redelivery.top không phải trang web đã đăng ký")
    en, _ = Pipeline(FakeClassifier(0.9), None, rdap=UnregisteredRdap()).run(IMPERSONATION)
    assert "is not a registered website" in {r.source: r.why for r in en.reasons}["domain_age"]


def test_finding_reason_fills_its_facts_and_falls_back_to_english():
    young = Finding(
        code="domain_registered_recently",
        strong=False,
        quote="x.top",
        detail="EN",
        params={"domain": "x.top", "age_days": 0},
    )
    assert finding_reason(young, "vi").startswith("x.top mới được đăng ký hôm nay.")
    assert finding_reason(
        young.model_copy(update={"params": {"domain": "x.top", "age_days": 3}}), "vi"
    ).startswith("x.top mới được đăng ký 3 ngày trước.")
    two = Finding(
        code="brand_link_hidden",
        strong=False,
        quote="bit.ly/x",
        detail="EN",
        params={"names": ["myGov", "ATO"]},
    )
    assert finding_reason(two, "vi").startswith("Tin nhắn nhắc tới myGov và ATO")
    assert finding_reason(young, "en") == "EN"
    assert finding_reason(Finding(code="new_code", strong=False, quote="", detail="EN"), "vi") == "EN"
    assert (
        finding_reason(Finding(code="brand_link_hidden", strong=False, quote="", detail="EN"), "vi") == "EN"
    )
