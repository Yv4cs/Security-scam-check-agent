import json

import httpx

from scamcheck import agent
from scamcheck.llm import LLM
from scamcheck.models import Verdict


def fake_llm(reply: dict | str | None, seen: list | None = None) -> LLM:
    """A model that always gives the same reply; None answers with a server error."""

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        if reply is None:
            return httpx.Response(400)
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return LLM(model="m", retries=0, transport=httpx.MockTransport(handler))


PLAIN = "Hi mum, running late, see you at 6"
LURE = "Your card was charged $499. If this wasn't you call 0491 570 006 immediately"


def test_model_can_raise_the_verdict_with_a_quoted_reason():
    llm = fake_llm(
        {
            "verdict": "SCAM",
            "reasons": [{"quote": "call 0491 570 006 immediately", "why": "Pressure to call a number."}],
            "advice": "Call your bank on the number on your card.",
        }
    )
    result = agent.review(LURE, llm)
    assert result.verdict == Verdict.SCAM
    assert result.model_verdict == Verdict.SCAM
    assert [r.quote for r in result.reasons] == ["call 0491 570 006 immediately"]
    assert any(f.startswith("agent_raised_to_") for f in result.flags)


def test_scam_without_a_quote_from_the_message_is_only_suspicious():
    llm = fake_llm({"verdict": "SCAM", "reasons": [{"quote": "click here now", "why": "x"}], "advice": ""})
    result = agent.review(LURE, llm)
    assert result.verdict == Verdict.SUSPICIOUS
    assert result.reasons == [] and result.dropped_reasons == 1


def test_quotes_match_across_case_and_spacing():
    llm = fake_llm(
        {"verdict": "SCAM", "reasons": [{"quote": "IF this  wasn't you", "why": "x"}], "advice": ""}
    )
    assert agent.review(LURE, llm).verdict == Verdict.SCAM


def test_model_cannot_lower_what_the_checks_found():
    text = "Australia Post: your parcel is on hold, pay the fee at https://auspost-redelivery.top/pay"
    llm = fake_llm({"verdict": "NO_RED_FLAGS_FOUND", "reasons": [], "advice": ""})
    checked = agent.verdict.check_offline(text)
    assert checked.verdict != Verdict.NO_RED_FLAGS_FOUND
    assert agent.review(text, llm).verdict == checked.verdict


def test_a_clean_message_stays_clean():
    llm = fake_llm({"verdict": "NO_RED_FLAGS_FOUND", "reasons": [], "advice": ""})
    result = agent.review(PLAIN, llm)
    assert result.verdict == Verdict.NO_RED_FLAGS_FOUND
    assert not any(f.startswith("agent_") for f in result.flags)


def test_a_failed_model_never_gives_no_red_flags():
    for reply in (None, "not json", {"verdict": "MAYBE", "reasons": [], "advice": ""}):
        result = agent.review(PLAIN, fake_llm(reply))
        assert result.verdict == Verdict.SUSPICIOUS
        assert "agent_failed" in result.flags


def test_the_model_sees_redacted_text_and_the_evidence():
    seen: list = []
    text = (
        "Commonwealth Bank: your code is 482913, card 4111 1111 1111 1111 locked, see http://cba-help.xyz/a"
    )
    agent.review(text, fake_llm({"verdict": "SUSPICIOUS", "reasons": [], "advice": ""}, seen))
    user = seen[0]["messages"][1]["content"]
    assert "4111 1111 1111 1111" not in user
    assert "cba-help.xyz" in user  # links are evidence and are kept
    assert "Verdict from the checks alone" in user


def test_to_json_round_trips():
    llm = fake_llm(
        {"verdict": "SUSPICIOUS", "reasons": [{"quote": "card was charged", "why": "y"}], "advice": "a"}
    )
    data = json.loads(agent.to_json(agent.review(LURE, llm)))
    assert data["verdict"] == "SUSPICIOUS" and data["reasons"][0]["quote"] == "card was charged"
