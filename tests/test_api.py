import json
import logging

import pytest

pytest.importorskip("fastapi")  # in the api dependency group

from fastapi.testclient import TestClient

from scamcheck.api import RateLimiter, client_address, create_app, security_headers
from scamcheck.pipeline import Pipeline


class FakeClassifier:
    def __init__(self, score: float):
        self.score = score

    def scam_score(self, text: str) -> float:
        return self.score


def client(score: float = 0.001, per_minute: int = 10) -> TestClient:
    return TestClient(create_app(Pipeline(FakeClassifier(score)), RateLimiter(per_minute, 100)))


def test_check_returns_a_verdict_without_the_score():
    r = client(score=0.00123).post("/api/check", json={"text": "Running late, see you at 6"})
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    body = r.json()
    assert body["verdict"] == "NO_RED_FLAGS_FOUND" and body["lang"] == "en"
    assert "0.0012" not in r.text and "score" not in body


def test_the_trace_has_no_message_text():
    lines: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    c = client()
    logging.getLogger("scamcheck.trace").addHandler(handler)
    try:
        c.post("/api/check", json={"text": "Running late, see you at 6"})
    finally:
        logging.getLogger("scamcheck.trace").removeHandler(handler)
    line = lines[-1]
    trace = json.loads(line)
    assert trace["gate"] == "skipped_llm" and trace["chars"] == 26
    assert "Running late" not in line


def test_rate_limit():
    c = client(per_minute=2)
    codes = [c.post("/api/check", json={"text": "hello"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_rejects_empty_and_oversized_text():
    c = client()
    assert c.post("/api/check", json={"text": ""}).status_code == 422
    assert c.post("/api/check", json={"text": "a" * 2001}).status_code == 422


def test_rate_limiter_windows():
    rl = RateLimiter(per_minute=2, per_day=3)
    assert [rl.retry_after("a", t) for t in (0, 1)] == [0, 0]
    assert rl.retry_after("a", 2) > 0  # third within a minute
    assert rl.retry_after("a", 61) == 0  # the minute has passed
    assert rl.retry_after("a", 200) > 3000  # fourth within a day
    assert rl.retry_after("b", 200) == 0  # clients are counted apart


def test_client_address_ignores_forwarded_for_without_trusted_proxies():
    assert client_address("1.2.3.4", "10.0.0.1", hops=0) == "10.0.0.1"
    assert client_address(None, "10.0.0.1", hops=1) == "10.0.0.1"


def test_client_address_cannot_be_forged():
    # The client sends "6.6.6.6"; one trusted proxy appends the real address it saw.
    assert client_address("6.6.6.6, 203.0.113.7", "10.0.0.1", hops=1) == "203.0.113.7"
    # Two trusted proxies: the outer one wrote the client, the inner one wrote the outer proxy.
    assert client_address("6.6.6.6, 203.0.113.7, 10.0.0.2", "10.0.0.1", hops=2) == "203.0.113.7"
    assert client_address("203.0.113.7", "10.0.0.1", hops=2) == "203.0.113.7"


def test_rate_limit_keys_on_the_edge_header(monkeypatch):
    monkeypatch.setenv("SCAMCHECK_CLIENT_IP_HEADER", "CF-Connecting-IP")
    c = client(per_minute=2)

    def post(edge: str, forged: str) -> int:
        headers = {"cf-connecting-ip": edge, "x-forwarded-for": forged}
        return c.post("/api/check", json={"text": "hello"}, headers=headers).status_code

    # A new forged X-Forwarded-For each time does not reset the count; another real client is counted apart.
    assert [post("203.0.113.7", f"6.6.6.{i}") for i in range(3)] == [200, 200, 429]
    assert post("198.51.100.9", "6.6.6.6") == 200


def test_health():
    assert client().get("/api/health").json() == {"classifier": True, "agent": False, "online": False}


def test_security_headers_on_page_and_api():
    c = client()
    for r in (c.get("/"), c.post("/api/check", json={"text": "hello"}), c.get("/api/health")):
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in r.headers["content-security-policy"]


def test_csp_allows_exactly_the_page_inline_blocks():
    import base64
    import hashlib
    import re

    r = client().get("/")
    csp = dict(part.strip().split(" ", 1) for part in r.headers["content-security-policy"].split(";"))
    assert "'unsafe-inline'" not in r.headers["content-security-policy"]
    for tag, directive in (("script", "script-src"), ("style", "style-src")):
        blocks = re.findall(rf"<{tag}>(.*?)</{tag}>", r.text.replace("\r\n", "\n"), re.DOTALL)
        assert blocks
        expected = {
            "'sha256-" + base64.b64encode(hashlib.sha256(b.encode()).digest()).decode() + "'" for b in blocks
        }
        assert set(csp[directive].split()) == expected


def test_csp_hashes_ignore_line_endings():
    # The HTML parser turns CRLF into LF before the browser hashes an inline block.
    page = "<style>a{}\n</style><script>x()\n</script>"
    assert security_headers(page) == security_headers(page.replace("\n", "\r\n"))


def test_page_has_no_inline_style_attributes():
    # The CSP allows the page's <style> block by hash; style="" attributes would be blocked by the browser.
    import re

    assert not re.search(r"\sstyle=|[{,]\s*style\s*:", client().get("/").text)
