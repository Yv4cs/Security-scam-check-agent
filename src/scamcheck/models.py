"""Data shapes shared by the pipeline, the API and the evaluation scripts."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Verdict(StrEnum):
    SCAM = "SCAM"
    SUSPICIOUS = "SUSPICIOUS"
    # Deliberately not "SAFE": a clean result only means none of the checks found anything.
    NO_RED_FLAGS_FOUND = "NO_RED_FLAGS_FOUND"


class Url(BaseModel):
    """A link found in a message, after de-obfuscation."""

    raw: str = Field(description="The text as it appeared in the message")
    url: str = Field(description="Normalised URL with a scheme")
    host: str
    registered_domain: str = Field(description="Domain under the public suffix, e.g. auspost.com.au")
    is_ip: bool = False
    is_shortener: bool = False
    is_punycode: bool = Field(
        False, description="Host contains non-ASCII or xn-- labels (possible homoglyphs)"
    )
    was_obfuscated: bool = Field(False, description="Written as hxxp, [.] or similar")


class Phone(BaseModel):
    raw: str
    e164: str
    kind: str = Field(description="mobile, fixed_line, toll_free, shared_cost, other")


class Indicators(BaseModel):
    """Everything extracted from one message that a check or the agent can look at."""

    urls: list[Url] = []
    phones: list[Phone] = []
    emails: list[str] = []


class CheckStatus(StrEnum):
    FOUND = "found"  # the check ran and produced at least one finding
    CLEAR = "clear"  # the check ran and found nothing
    FAILED = "failed"  # the check could not complete; never counts as clear


class Finding(BaseModel):
    """One reason behind a verdict, tied to the exact text it comes from."""

    code: str = Field(description="Stable machine code, e.g. brand_link_not_official")
    strong: bool = Field(description="Strong findings alone justify SCAM; weak ones SUSPICIOUS")
    quote: str = Field(description="The text in the normalised message this finding points at")
    detail: str = Field(description="One plain-English sentence for the person")
    params: dict[str, str | int | list[str]] = Field(
        default={}, description="The facts in `detail` (names, domain, ...), to say it in another language"
    )


class CheckResult(BaseModel):
    check: str
    status: CheckStatus
    findings: list[Finding] = []
    error: str | None = None


class Redaction(BaseModel):
    text: str
    counts: dict[str, int] = Field(default_factory=dict, description="Placeholders inserted, by type")
