import json
from urllib.parse import parse_qs

import httpx
import pytest

from scamcheck import checks, rules, verdict
from scamcheck.models import CheckStatus, Verdict
from scamcheck.reputation import ReputationError, SafeBrowsing, URLhaus, services_from_env

SB_KEY = "sb-test-key-123"
UH_KEY = "uh-test-key-456"
EVIL = "https://auspost-redelivery.top/track"


class FakeServices:
    """Stands in for Safe Browsing and URLhaus; records every request."""

    def __init__(self, sb_listed=(), uh_listed=(), sb_status=200, uh_status="no_results"):
        self.sb_listed, self.uh_listed = set(sb_listed), set(uh_listed)
        self.sb_status, self.uh_status = sb_status, uh_status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host == "safebrowsing.googleapis.com":
            if self.sb_status != 200:
                return httpx.Response(self.sb_status, json={"error": {"message": "API key not valid"}})
            entries = json.loads(request.content)["threatInfo"]["threatEntries"]
            matches = [
                {"threatType": "SOCIAL_ENGINEERING", "threat": {"url": e["url"]}, "cacheDuration": "300s"}
                for e in entries
                if e["url"] in self.sb_listed
            ]
            return httpx.Response(200, json={"matches": matches} if matches else {})
        url = parse_qs(request.content.decode())["url"][0]
        if url in self.uh_listed:
            return httpx.Response(
                200, json={"query_status": "ok", "blacklists": {"spamhaus_dbl": "phishing_domain"}}
            )
        return httpx.Response(200, json={"query_status": self.uh_status})


@pytest.fixture
def fake():
    return FakeServices(sb_listed={EVIL}, uh_listed={"http://203.0.113.9/a.exe"})


def make(fake):
    t = httpx.MockTransport(fake)
    return [SafeBrowsing(SB_KEY, transport=t), URLhaus(UH_KEY, transport=t)]


def test_listed_link_is_a_strong_finding(fake):
    result = checks.link_reputation(f"Your parcel is held. Pay the fee at {EVIL}?id=88231 today", make(fake))
    assert result.status == CheckStatus.FOUND
    (finding,) = result.findings
    assert finding.code == "link_listed_malicious" and finding.strong
    assert "Google Safe Browsing" in finding.detail and "phishing" in finding.detail
    assert verdict.decide(rules.check("hello"), [result]).verdict == Verdict.SCAM


def test_urlhaus_listing_names_spamhaus(fake):
    result = checks.link_reputation("Install the update: http://203.0.113.9/a.exe", make(fake))
    (finding,) = result.findings
    assert "URLhaus" in finding.detail and "Spamhaus: phishing domain" in finding.detail


def test_only_the_link_is_sent_without_its_query_or_fragment(fake):
    checks.link_reputation(f"Hi Jane, pay at {EVIL}?u=jane@example.com#x before 5pm", make(fake))
    for request in fake.requests:
        body = request.content.decode()
        assert "jane" not in body.lower() and "5pm" not in body
        assert "auspost-redelivery.top/track" in body.replace("%2F", "/").replace("%3A", ":")


def test_official_links_are_never_sent(fake):
    result = checks.link_reputation("Track your parcel at https://auspost.com.au/mypost/track", make(fake))
    assert result.status == CheckStatus.CLEAR
    assert fake.requests == []


def test_keys_go_in_headers_never_in_urls(fake):
    checks.link_reputation(f"Pay at {EVIL}", make(fake))
    sb, uh = fake.requests
    assert sb.headers["X-Goog-Api-Key"] == SB_KEY and uh.headers["Auth-Key"] == UH_KEY
    for request in fake.requests:
        assert SB_KEY not in str(request.url) and UH_KEY not in str(request.url)
        assert request.url.scheme == "https"


def test_rejected_key_fails_the_check_without_revealing_it():
    fake = FakeServices(sb_status=403)
    result = checks.link_reputation(f"Pay at {EVIL}", make(fake))
    assert result.status == CheckStatus.FAILED
    assert "rejected the key" in result.error
    assert SB_KEY not in result.error and UH_KEY not in result.error
    assert verdict.decide(rules.check("hello"), [result]).verdict == Verdict.SUSPICIOUS


def test_network_error_never_carries_the_key():
    def down(request):
        raise httpx.ConnectError(f"failed to connect to {request.url} with {dict(request.headers)}")

    service = SafeBrowsing(SB_KEY, transport=httpx.MockTransport(down))
    with pytest.raises(ReputationError) as e:
        service.check([EVIL])
    assert SB_KEY not in str(e.value) and e.value.__cause__ is None


def test_unknown_urlhaus_status_is_an_error():
    fake = FakeServices(uh_status="unknown_auth_key")
    result = checks.link_reputation(f"Pay at {EVIL}", make(fake))
    assert result.status == CheckStatus.FAILED and "URLhaus" in result.error


def test_answers_are_cached(fake):
    services = make(fake)
    checks.link_reputation(f"Pay at {EVIL}", services)
    checks.link_reputation(f"Pay at {EVIL}", services)
    assert len(fake.requests) == 2  # one per service, not four


def test_oversized_reply_is_refused():
    big = httpx.MockTransport(lambda r: httpx.Response(200, content=b"{" + b" " * 300_000 + b"}"))
    with pytest.raises(ReputationError, match="too large"):
        SafeBrowsing(SB_KEY, transport=big).check([EVIL])


def test_services_come_only_from_set_keys():
    assert services_from_env({}) == []
    assert services_from_env({"GOOGLE_SAFE_BROWSING_API_KEY": "  "}) == []
    names = [
        s.name for s in services_from_env({"GOOGLE_SAFE_BROWSING_API_KEY": "a", "URLHAUS_AUTH_KEY": "b"})
    ]
    assert names == ["Google Safe Browsing", "URLhaus"]


def test_no_services_means_no_reputation_check():
    class NoRdap:
        def lookup(self, domain):
            raise AssertionError("not reached: no links")

    decision = verdict.check_online("See you at 6", NoRdap())
    assert [c.check for c in decision.checks] == ["brand_links", "domain_age"]
