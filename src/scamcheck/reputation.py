"""Is a link on a published list of malicious URLs? Asked of Google Safe Browsing and of URLhaus (abuse.ch).

Each service needs its own free key, read from the environment only:
    GOOGLE_SAFE_BROWSING_API_KEY, URLHAUS_AUTH_KEY
A service whose key is not set is simply not used. Both free tiers are for non-commercial use: a paid
product needs Google Web Risk and the abuse.ch commercial API instead, which slot in as further services.

Safety and privacy:
- Only links are sent, never the message. The query string and fragment are cut off first, since they
  can carry the recipient's details (?u=jane@...). Links to the known organisations' own sites are not
  sent at all.
- Keys travel in request headers, never in a URL, and no error message is built from library exceptions,
  so a key cannot end up in a log or an error shown to the person.
- Only https endpoints are used, redirects are not followed, and replies are capped in size.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Protocol

import httpx

from scamcheck.models import Url

MAX_BYTES = 256 * 1024
CLEAR_TTL = 30 * 60  # a link not listed now may be listed within the hour


class ReputationError(RuntimeError):
    """The lookup could not be completed. The message never contains a key."""


@dataclass(frozen=True)
class Listing:
    service: str
    url: str
    threat: str  # plain words, e.g. "phishing", "malware"


def lookup_form(url: Url) -> str:
    """The link as sent to a reputation service: scheme, host, port and path only."""
    return url.url.split("#", 1)[0].split("?", 1)[0]


class Service(Protocol):
    name: str

    def check(self, urls: list[str]) -> dict[str, Listing]:
        """The listed ones among urls; ReputationError if the service could not answer."""
        ...


def _client_version() -> str:
    try:
        return version("scamcheck")
    except PackageNotFoundError:
        return "0"


class _Api:
    """A small https-only JSON client that never puts the key, or a library error, in a message."""

    def __init__(
        self, name: str, headers: dict[str, str], transport: httpx.BaseTransport | None, timeout: float
    ):
        self.name = name
        self._http = httpx.Client(
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
            headers={"User-Agent": "scamcheck-reputation", **headers},
        )
        self._clear: dict[str, float] = {}
        self._listed: dict[str, tuple[Listing, float]] = {}

    def _post(self, url: str, **kwargs) -> dict:
        if not url.startswith("https://"):
            raise ReputationError(f"{self.name}: refusing a non-https endpoint")
        try:
            with self._http.stream("POST", url, **kwargs) as resp:
                body = b""
                for chunk in resp.iter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        raise ReputationError(f"{self.name}: reply too large")
                status = resp.status_code
        except httpx.TimeoutException:
            raise ReputationError(f"{self.name} did not answer in time") from None
        except httpx.HTTPError as e:
            raise ReputationError(f"could not reach {self.name} ({type(e).__name__})") from None
        if status in (401, 403):
            raise ReputationError(f"{self.name} rejected the key (HTTP {status}); check it is set correctly")
        if status == 429:
            raise ReputationError(f"{self.name} quota exceeded (HTTP 429)")
        if status >= 400:
            raise ReputationError(f"{self.name} answered HTTP {status}")
        try:
            data = json.loads(body or b"{}")
        except ValueError:
            raise ReputationError(f"{self.name}: the reply was not JSON") from None
        if not isinstance(data, dict):
            raise ReputationError(f"{self.name}: unexpected reply")
        return data

    def _cached(self, urls: list[str]) -> tuple[dict[str, Listing], list[str]]:
        now, hits, todo = time.time(), {}, []
        for u in urls:
            listed = self._listed.get(u)
            if listed and listed[1] > now:
                hits[u] = listed[0]
            elif self._clear.get(u, 0) > now:
                continue
            else:
                todo.append(u)
        return hits, todo

    def _remember(
        self, asked: list[str], listed: dict[str, Listing], ttl: dict[str, float] | None = None
    ) -> None:
        now = time.time()
        for u in asked:
            if u in listed:
                self._listed[u] = (listed[u], now + (ttl or {}).get(u, CLEAR_TTL))
            else:
                self._clear[u] = now + CLEAR_TTL


_SB_THREATS = {
    "SOCIAL_ENGINEERING": "phishing or deceptive",
    "MALWARE": "malware",
    "UNWANTED_SOFTWARE": "unwanted software",
    "POTENTIALLY_HARMFUL_APPLICATION": "harmful app",
}


class SafeBrowsing(_Api):
    """Google Safe Browsing Lookup API v4 (threatMatches:find); up to 500 links per request."""

    ENDPOINT = "https://safebrowsing.googleapis.com/v4/threatMatches:find"

    def __init__(self, api_key: str, transport: httpx.BaseTransport | None = None, timeout: float = 5.0):
        super().__init__("Google Safe Browsing", {"X-Goog-Api-Key": api_key}, transport, timeout)

    def check(self, urls: list[str]) -> dict[str, Listing]:
        hits, todo = self._cached(urls)
        if not todo:
            return hits
        body = {
            "client": {"clientId": "scamcheck", "clientVersion": _client_version()},
            "threatInfo": {
                "threatTypes": list(_SB_THREATS),
                "platformTypes": ["ANY_PLATFORM"],
                "threatEntryTypes": ["URL"],
                "threatEntries": [{"url": u} for u in todo[:500]],
            },
        }
        data = self._post(self.ENDPOINT, json=body)
        listed: dict[str, Listing] = {}
        ttl: dict[str, float] = {}
        for match in data.get("matches") or []:
            url = (match.get("threat") or {}).get("url")
            if url not in todo or url in listed:
                continue
            threat = _SB_THREATS.get(match.get("threatType", ""), "unsafe")
            listed[url] = Listing(self.name, url, threat)
            try:
                ttl[url] = float(str(match.get("cacheDuration", "")).rstrip("s"))
            except ValueError:
                pass
        self._remember(todo[:500], listed, ttl)
        return hits | listed


class URLhaus(_Api):
    """URLhaus "query URL information" (abuse.ch); one request per link."""

    ENDPOINT = "https://urlhaus-api.abuse.ch/v1/url/"

    def __init__(self, auth_key: str, transport: httpx.BaseTransport | None = None, timeout: float = 5.0):
        super().__init__("URLhaus", {"Auth-Key": auth_key}, transport, timeout)

    def check(self, urls: list[str]) -> dict[str, Listing]:
        hits, todo = self._cached(urls)
        listed: dict[str, Listing] = {}
        for url in todo:
            data = self._post(self.ENDPOINT, data={"url": url})
            status = data.get("query_status")
            if status == "ok":
                dbl = ((data.get("blacklists") or {}).get("spamhaus_dbl") or "not listed").replace("_", " ")
                threat = "malware download" if dbl == "not listed" else f"malware download; Spamhaus: {dbl}"
                listed[url] = Listing(self.name, url, threat)
            elif status not in ("no_results", "invalid_url"):
                raise ReputationError(f"URLhaus answered {str(status)[:40]!r}")
        self._remember(todo, listed)
        return hits | listed


def services_from_env(environ: dict[str, str] | None = None) -> list[Service]:
    """The services whose keys are set. Keys are read here and nowhere else."""
    env = os.environ if environ is None else environ
    found: list[Service] = []
    if key := env.get("GOOGLE_SAFE_BROWSING_API_KEY", "").strip():
        found.append(SafeBrowsing(key))
    if key := env.get("URLHAUS_AUTH_KEY", "").strip():
        found.append(URLhaus(key))
    return found
