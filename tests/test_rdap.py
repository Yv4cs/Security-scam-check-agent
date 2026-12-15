from datetime import UTC, datetime

import httpx
import pytest

from scamcheck.checks import domain_age
from scamcheck.models import CheckStatus, Verdict
from scamcheck.rdap import RdapClient, RdapError, ascii_domain
from scamcheck.verdict import check_online

NOW = datetime(2026, 12, 15, tzinfo=UTC)
BOOTSTRAP = {
    "services": [
        [["com", "net"], ["https://rdap.example-registry.test/com/"]],
        [["top"], ["https://rdap.top-registry.test/"]],
        [["au"], ["https://rdap.au-registry.test/rdap/"]],
        [["bad"], ["http://insecure.test/"]],
    ]
}
REGISTERED = {
    "old-shop.com": "2009-03-01T00:00:00Z",
    "auspost-help.top": "2026-12-12T08:00:00Z",
    "brand-new.top": "2026-12-15T01:00:00Z",
}
AU_EXISTING = {"smallbiz.com.au"}  # .au: exists, but no registration date published


def registry(calls: list[str]):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        domain = request.url.path.rsplit("/", 1)[-1]
        if domain == "slow.com":
            raise httpx.ReadTimeout("timeout", request=request)
        if domain in REGISTERED:
            events = [{"eventAction": "registration", "eventDate": REGISTERED[domain]}]
            return httpx.Response(200, json={"ldhName": domain, "events": events})
        if domain in AU_EXISTING:
            return httpx.Response(200, json={"ldhName": domain, "events": [{"eventAction": "last changed"}]})
        return httpx.Response(404, json={"errorCode": 404})

    return httpx.MockTransport(handler)


@pytest.fixture
def calls() -> list[str]:
    return []


@pytest.fixture
def client(calls, tmp_path) -> RdapClient:
    return RdapClient(cache_dir=tmp_path, bootstrap=BOOTSTRAP, transport=registry(calls))


def codes(result):
    return [f.code for f in result.findings]


def test_new_domain_is_a_weak_finding(client):
    result = domain_age("Your parcel is waiting: https://auspost-help.top/x", client, NOW)
    assert result.status == CheckStatus.FOUND
    (finding,) = result.findings
    assert (finding.code, finding.strong) == ("domain_registered_recently", False)
    assert "2 days ago" in finding.detail  # 2 days 16 hours
    assert "today" in domain_age("see brand-new.top", client, NOW).findings[0].detail


def test_old_domain_is_clear_and_unregistered_is_flagged(client):
    assert domain_age("Order at https://old-shop.com/sale", client, NOW).status == CheckStatus.CLEAR
    assert codes(domain_age("Claim at https://never-existed.com", client, NOW)) == ["domain_not_registered"]


def test_au_registry_without_dates_is_clear(client):
    assert domain_age("Book at https://smallbiz.com.au", client, NOW).status == CheckStatus.CLEAR


def test_shorteners_ips_and_official_sites_are_not_looked_up(client, calls):
    text = "Track at https://auspost.com.au/x or bit.ly/abc or http://203.0.113.5/x"
    assert domain_age(text, client, NOW).status == CheckStatus.CLEAR
    assert calls == []


def test_failures_make_the_check_failed_and_the_verdict_suspicious(client):
    timed_out = domain_age("Visit https://slow.com", client, NOW)
    assert timed_out.status == CheckStatus.FAILED and "in time" in timed_out.error
    no_service = domain_age("Visit https://site.vn", client, NOW)
    assert no_service.status == CheckStatus.FAILED and "no RDAP service for .vn" in no_service.error
    assert check_online("Hi, menu is at https://slow.com", client).verdict == Verdict.SUSPICIOUS


def test_insecure_registry_servers_are_never_used(client, calls):
    with pytest.raises(RdapError, match="no RDAP service for .bad"):
        client.lookup("x.bad")
    assert calls == []


def test_answers_are_cached_on_disk(calls, tmp_path):
    first = RdapClient(cache_dir=tmp_path, bootstrap=BOOTSTRAP, transport=registry(calls))
    first.lookup("old-shop.com")
    second = RdapClient(cache_dir=tmp_path, bootstrap=BOOTSTRAP, transport=registry(calls))
    assert second.lookup("old-shop.com").registered == datetime(2009, 3, 1, tzinfo=UTC)
    assert len(calls) == 1


def test_only_plain_hostnames_reach_a_url():
    assert ascii_domain("Bücher.de") == "xn--bcher-kva.de"
    for bad in ["evil.com/../admin", "a b.com", "x.com?q=1", "localhost", "-bad.com"]:
        with pytest.raises(RdapError):
            ascii_domain(bad)


def test_oversized_replies_are_refused(tmp_path):
    huge = httpx.MockTransport(lambda r: httpx.Response(200, content=b"x" * (600 * 1024)))
    client = RdapClient(cache_dir=tmp_path, bootstrap=BOOTSTRAP, transport=huge)
    with pytest.raises(RdapError, match="too large"):
        client.lookup("old-shop.com")
