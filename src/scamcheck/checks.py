"""Deterministic checks: no model and no network. Each returns a CheckResult whose findings quote the text
they come from.

brand_links: a message that names an organisation (Australia Post, myGov, a bank) but links somewhere that
organisation does not use is the most common impersonation pattern, and the hardest for a person to spot when
the domain looks plausible (auspost-delivery.top, mygov-au.help).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from scamcheck.extract import extract, normalise
from scamcheck.models import CheckResult, CheckStatus, Finding, Url


@dataclass(frozen=True)
class Brand:
    name: str
    category: str
    domains: frozenset[str]
    primary: str  # the main website, e.g. auspost.com.au
    any_gov_au: bool
    pattern: re.Pattern[str]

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
            )
        )
    return tuple(brands)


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
        named = " and ".join(dict.fromkeys(b.name for b, _ in mentions))
        for url in urls:
            # A link owned by any known organisation is not an impersonation: "pay with PayPal at Coles".
            if any(brand.owns(url) for brand in registry()):
                continue
            if url.is_shortener:
                findings.append(
                    Finding(
                        code="brand_link_hidden",
                        strong=False,
                        quote=url.raw,
                        detail=f"The message names {named} but hides where its link goes behind a link shortener.",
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
                    )
                )
    status = CheckStatus.FOUND if findings else CheckStatus.CLEAR
    return CheckResult(check="brand_links", status=status, findings=findings)
