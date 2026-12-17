"""Deterministic checks: no model. domain_age and link_reputation use the network. Each returns a CheckResult whose findings quote the text
they come from.

brand_links: a message that names an organisation (Australia Post, myGov, a bank) but links somewhere that
organisation does not use is the most common impersonation pattern, and the hardest for a person to spot when
the domain looks plausible (auspost-delivery.top, mygov-au.help).

domain_age: asks the domain's registry when it was registered (network; see rdap.py).

link_reputation: asks published lists of malicious links about each link (network; see reputation.py).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from importlib import resources

from scamcheck.extract import extract, normalise
from scamcheck.models import CheckResult, CheckStatus, Finding, Url
from scamcheck.rdap import RdapClient, RdapError, now_utc
from scamcheck.reputation import ReputationError, Service, lookup_form


@dataclass(frozen=True)
class OfficialPhone:
    number: str  # as the organisation writes it, e.g. "13 22 65"
    purpose: str  # what the page says the number is for


@dataclass(frozen=True)
class Channels:
    """Where a person can check a message with the organisation itself, never through the message.

    status is "listed" (numbers read from the contact page), "no_general_number" (page read, help is by chat
    or form) or "unverified" (page not read yet). Organisations use many more numbers than these, so a number
    missing here is never evidence of a scam.
    """

    website: str
    status: str
    phones: tuple[OfficialPhone, ...] = ()
    contact_page: str | None = None
    checked: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class Brand:
    name: str
    category: str
    domains: frozenset[str]
    primary: str  # the main website, e.g. auspost.com.au
    any_gov_au: bool
    pattern: re.Pattern[str]
    channels: Channels

    def owns(self, url: Url) -> bool:
        domain = url.registered_domain
        return domain in self.domains or (self.any_gov_au and domain.endswith(".gov.au"))


@lru_cache(maxsize=1)
def registry() -> tuple[Brand, ...]:
    data = json.loads(resources.files("scamcheck").joinpath("official.json").read_text(encoding="utf-8"))
    brands = []
    for b in data["brands"]:
        aliases = sorted(b["aliases"], key=len, reverse=True)
        pattern = re.compile(
            r"(?i)\b(?:" + "|".join(re.escape(a).replace(r"\ ", r"\s+") for a in aliases) + r")\b"
        )
        brands.append(
            Brand(
                name=b["name"],
                category=b["category"],
                domains=frozenset(b["domains"]),
                primary=b["domains"][0],
                any_gov_au=b.get("any_gov_au", False),
                pattern=pattern,
                channels=Channels(
                    website=b["domains"][0],
                    status=b["phones"]["status"],
                    phones=tuple(
                        OfficialPhone(n["number"], n["for"]) for n in b["phones"].get("numbers", [])
                    ),
                    contact_page=b["phones"].get("contact_page"),
                    checked=b["phones"].get("checked"),
                    note=b["phones"].get("note"),
                ),
            )
        )
    return tuple(brands)


def official_channels(name: str) -> Channels | None:
    """How to reach a named organisation independently of the message, or None when it is not in the registry.

    None does not mean the message is suspicious: it means the person has to find the organisation's contact
    details themselves (its app, the back of their card, a bill, or its website typed in by hand).
    """
    return next((b.channels for b in registry() if b.name == name), None)


def brand_mentions(text: str) -> list[tuple[Brand, str]]:
    """Organisations named in already normalised text, with the words that named them, in registry order."""
    found = []
    for brand in registry():
        m = brand.pattern.search(text)
        if m:
            found.append((brand, m.group(0)))
    return found


def brand_links(text: str) -> CheckResult:
    clean, _ = normalise(text)
    mentions = brand_mentions(clean)
    urls = extract(text).urls
    findings: list[Finding] = []
    if mentions and urls:
        names = list(dict.fromkeys(b.name for b, _ in mentions))
        named = " and ".join(names)
        for url in urls:
            # A link owned by any known organisation is not an impersonation: "pay with PayPal at Coles".
            if any(brand.owns(url) for brand in registry()):
                continue
            # A bare domain in capitals is how banks print a merchant ("purchase at APPLE.COM/BILL"), not a link
            # the message asks you to open.
            if "://" not in url.raw and not url.raw.lower().startswith("www.") and url.raw == url.raw.upper():
                continue
            if url.is_shortener:
                findings.append(
                    Finding(
                        code="brand_link_hidden",
                        strong=False,
                        quote=url.raw,
                        detail=f"The message names {named} but hides where its link goes behind a link shortener.",
                        params={"names": names},
                    )
                )
            else:
                findings.append(
                    Finding(
                        code="brand_link_not_official",
                        strong=True,
                        quote=url.raw,
                        detail=f"The message names {named}, but {url.registered_domain} is not a website "
                        f"{named} uses.",
                        params={"names": names, "domain": url.registered_domain},
                    )
                )
    status = CheckStatus.FOUND if findings else CheckStatus.CLEAR
    return CheckResult(check="brand_links", status=status, findings=findings)


NEW_DOMAIN_DAYS = 30
MAX_LOOKUPS = 5


def domain_age(text: str, client: RdapClient, now: datetime | None = None) -> CheckResult:
    """A link to a domain registered in the last month, or to one that is not registered at all.

    Shorteners and IP addresses have no meaningful age, and the known organisations' own sites need no
    lookup. A registry that withholds the date (.au) leaves the domain unflagged: the check ran, and found
    nothing it can show the person. A lookup that fails makes the whole check FAILED, which keeps the verdict
    at SUSPICIOUS or above.
    """
    now = now or now_utc()
    todo: dict[str, Url] = {}
    for url in extract(text).urls:
        if url.is_ip or url.is_shortener or any(b.owns(url) for b in registry()):
            continue
        todo.setdefault(url.registered_domain, url)
    findings: list[Finding] = []
    errors: list[str] = []
    for domain, url in list(todo.items())[:MAX_LOOKUPS]:
        try:
            reg = client.lookup(domain)
        except RdapError as e:
            errors.append(f"{domain}: {e}")
            continue
        age = reg.age_days(now)
        if not reg.exists:
            findings.append(
                Finding(
                    code="domain_not_registered",
                    strong=False,
                    quote=url.raw,
                    detail=f"{domain} is not a registered website. Links in genuine messages work.",
                    params={"domain": domain},
                )
            )
        elif age is not None and age < NEW_DOMAIN_DAYS:
            when = "today" if age == 0 else f"{age} day{'s' if age != 1 else ''} ago"
            findings.append(
                Finding(
                    code="domain_registered_recently",
                    strong=False,
                    quote=url.raw,
                    detail=f"{domain} was registered {when}. Scam sites are usually days old; real "
                    "organisations use long-established websites.",
                    params={"domain": domain, "age_days": age},
                )
            )
    if len(todo) > MAX_LOOKUPS:
        errors.append(f"only the first {MAX_LOOKUPS} of {len(todo)} domains were checked")
    if errors:
        status = CheckStatus.FAILED
    else:
        status = CheckStatus.FOUND if findings else CheckStatus.CLEAR
    return CheckResult(
        check="domain_age", status=status, findings=findings, error="; ".join(errors) if errors else None
    )


MAX_REPUTATION_LINKS = 5


def link_reputation(text: str, services: list[Service]) -> CheckResult:
    """A link that a published list of malicious URLs already names: strong, since a person or a
    scanner has confirmed it.

    Links to the known organisations' own sites are not sent. Every service is asked about every
    other link; if any service cannot answer, the check is FAILED even when another one answered.
    """
    todo: dict[str, Url] = {}
    for url in extract(text).urls:
        if not any(b.owns(url) for b in registry()):
            todo.setdefault(lookup_form(url), url)
    asked = list(todo)[:MAX_REPUTATION_LINKS]
    findings: list[Finding] = []
    errors: list[str] = []
    for service in services:
        if not asked:
            break
        try:
            listed = service.check(asked)
        except ReputationError as e:
            errors.append(str(e))
            continue
        for link, listing in listed.items():
            findings.append(
                Finding(
                    code="link_listed_malicious",
                    strong=True,
                    quote=todo[link].raw,
                    detail=f"{listing.service} lists this link as {listing.threat}. Do not open it.",
                    params={"service": listing.service, "threat": listing.threat},
                )
            )
    if len(todo) > MAX_REPUTATION_LINKS:
        errors.append(f"only the first {MAX_REPUTATION_LINKS} of {len(todo)} links were checked")
    if errors:
        status = CheckStatus.FAILED
    else:
        status = CheckStatus.FOUND if findings else CheckStatus.CLEAR
    return CheckResult(
        check="link_reputation", status=status, findings=findings, error="; ".join(errors) if errors else None
    )
