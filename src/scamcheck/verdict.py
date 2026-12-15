"""Combine the rules baseline and the checks into one verdict, following the policy in the README.

- Any strong finding: SCAM.
- Any weak finding, or any check that could not complete: at least SUSPICIOUS. A failed check can never
  lead to NO_RED_FLAGS_FOUND.
- Otherwise the rules baseline decides.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from scamcheck import checks, rules
from scamcheck.models import CheckResult, CheckStatus, Verdict
from scamcheck.rdap import RdapClient

_ORDER = [Verdict.NO_RED_FLAGS_FOUND, Verdict.SUSPICIOUS, Verdict.SCAM]


@dataclass
class Decision:
    verdict: Verdict
    flags: list[str] = field(default_factory=list)
    checks: list[CheckResult] = field(default_factory=list)


def _at_least(a: Verdict, b: Verdict) -> Verdict:
    return max(a, b, key=_ORDER.index)


def decide(rules_result: rules.RulesResult, results: list[CheckResult]) -> Decision:
    verdict = rules_result.verdict
    flags = list(rules_result.flags)
    for result in results:
        if result.status == CheckStatus.FAILED:
            verdict = _at_least(verdict, Verdict.SUSPICIOUS)
            flags.append(f"{result.check}_failed")
        for finding in result.findings:
            verdict = _at_least(verdict, Verdict.SCAM if finding.strong else Verdict.SUSPICIOUS)
            flags.append(finding.code)
    return Decision(verdict=verdict, flags=flags, checks=results)


def check_offline(text: str) -> Decision:
    """Rules plus every check that needs no network."""
    return decide(rules.check(text), [checks.brand_links(text)])


def check_online(text: str, rdap: RdapClient) -> Decision:
    """Rules plus every check, including lookups that need the network."""
    return decide(rules.check(text), [checks.brand_links(text), checks.domain_age(text, rdap)])
