"""When was a domain registered? Asked of the registry itself over RDAP, the successor to WHOIS.

Most phishing domains are used within days of registration, so a very young domain is a useful warning sign.

Safety and privacy:
- Only the registered domain is sent (e.g. auspost-help.top), never the message or the rest of the link,
  and only to the registry that runs the domain's TLD, as listed in IANA's bootstrap file. No third-party
  lookup service sees it.
- The domain comes from an untrusted message, so it is checked to be a plain ASCII hostname before it goes
  into a URL. Only https servers are used, redirects included, and replies are capped in size.
- Answers are cached on disk so a domain is looked up at most once a month (a day for "not registered").

Not every registry says when a domain was registered: .au confirms a domain exists but withholds the date,
and some TLDs (.vn, .io) have no RDAP service at all. The caller decides what that means.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

BOOTSTRAP_URL = "https://data.iana.org/rdap/dns.json"
BOOTSTRAP_TTL = 7 * 86400
FOUND_TTL = 30 * 86400
MISSING_TTL = 86400
MAX_BYTES = 512 * 1024
_HOSTNAME = re.compile(r"^(?=.{4,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z0-9-]{2,63}$")


class RdapError(RuntimeError):
    """The lookup could not be completed: no RDAP service, a timeout, or a bad reply."""


@dataclass(frozen=True)
class Registration:
    domain: str
    exists: bool
    registered: datetime | None  # None when the registry does not publish it

    def age_days(self, now: datetime) -> int | None:
        # Never negative: a registry clock slightly ahead of ours still means "today".
        return None if self.registered is None else max(0, (now - self.registered).days)


def default_cache_dir() -> Path:
    return Path(os.environ.get("SCAMCHECK_CACHE_DIR") or Path.home() / ".cache" / "scamcheck")


def ascii_domain(domain: str) -> str:
    """The domain as a plain ASCII hostname (IDN to punycode), or RdapError if it is not one."""
    try:
        name = domain.strip().rstrip(".").lower().encode("idna").decode("ascii")
    except UnicodeError:
        raise RdapError("not a valid domain name") from None
    if not _HOSTNAME.match(name):
        raise RdapError("not a valid domain name")
    return name


def parse_registration(domain: str, data: dict) -> Registration:
    for event in data.get("events") or []:
        if event.get("eventAction") == "registration" and event.get("eventDate"):
            try:
                when = datetime.fromisoformat(event["eventDate"])
            except ValueError:
                break
            return Registration(domain, True, when if when.tzinfo else when.replace(tzinfo=UTC))
    return Registration(domain, True, None)


class RdapClient:
    def __init__(
        self,
        cache_dir: Path | None = None,
        bootstrap: dict | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 5.0,
    ):
        self._http = httpx.Client(
            timeout=timeout,
            transport=transport,
            follow_redirects=True,
            headers={"Accept": "application/rdap+json", "User-Agent": "scamcheck-rdap"},
        )
        self._cache_file = cache_dir / "rdap.json" if cache_dir else None
        self._bootstrap_file = cache_dir / "rdap-bootstrap.json" if cache_dir else None
        self._services = self._index(bootstrap) if bootstrap else None
        self._cache: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self._cache_file and self._cache_file.exists():
            try:
                self._cache = json.loads(self._cache_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._cache = {}

    @staticmethod
    def _index(bootstrap: dict) -> dict[str, str]:
        index = {}
        for tlds, urls in bootstrap.get("services", []):
            https = [u for u in urls if u.startswith("https://")]
            if https:
                for tld in tlds:
                    index[tld.lower()] = https[0].rstrip("/") + "/"
        return index

    def _get_json(self, url: str) -> tuple[int, dict]:
        try:
            with self._http.stream("GET", url) as resp:
                if resp.url.scheme != "https":
                    raise RdapError("redirected away from https")
                body = b""
                for chunk in resp.iter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        raise RdapError("reply too large")
                status = resp.status_code
        except httpx.TimeoutException:
            raise RdapError("the registry did not answer in time") from None
        except httpx.TransportError as e:
            raise RdapError(f"could not reach the registry ({type(e).__name__})") from None
        if status == 404:
            return status, {}
        if status >= 400:
            raise RdapError(f"the registry answered HTTP {status}")
        try:
            return status, json.loads(body)
        except ValueError:
            raise RdapError("the registry's reply was not JSON") from None

    def _service_for(self, domain: str) -> str:
        if self._services is None:
            self._services = self._index(self._load_bootstrap())
        labels = domain.split(".")
        for i in range(1, len(labels)):  # longest matching suffix first
            url = self._services.get(".".join(labels[i:]))
            if url:
                return url
        raise RdapError(f"no RDAP service for .{labels[-1]}")

    def _load_bootstrap(self) -> dict:
        f = self._bootstrap_file
        if f and f.exists() and time.time() - f.stat().st_mtime < BOOTSTRAP_TTL:
            try:
                return json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                pass
        _, data = self._get_json(BOOTSTRAP_URL)
        if not data.get("services"):
            raise RdapError("IANA's RDAP bootstrap file could not be read")
        if f:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(data), encoding="utf-8")
        return data

    def _remember(self, domain: str, reg: Registration) -> None:
        with self._lock:
            self._cache[domain] = {
                "exists": reg.exists,
                "registered": reg.registered.isoformat() if reg.registered else None,
                "at": time.time(),
            }
            if self._cache_file:
                self._cache_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = self._cache_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(self._cache), encoding="utf-8")
                tmp.replace(self._cache_file)

    def _cached(self, domain: str) -> Registration | None:
        hit = self._cache.get(domain)
        if not hit:
            return None
        ttl = FOUND_TTL if hit["exists"] else MISSING_TTL
        if time.time() - hit["at"] > ttl:
            return None
        when = datetime.fromisoformat(hit["registered"]) if hit["registered"] else None
        return Registration(domain, hit["exists"], when)

    def lookup(self, domain: str) -> Registration:
        name = ascii_domain(domain)
        cached = self._cached(name)
        if cached:
            return cached
        status, data = self._get_json(f"{self._service_for(name)}domain/{name}")
        reg = Registration(name, False, None) if status == 404 else parse_registration(name, data)
        self._remember(name, reg)
        return reg


def now_utc() -> datetime:
    return datetime.now(UTC)
