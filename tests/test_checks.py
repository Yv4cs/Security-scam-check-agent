from scamcheck.checks import brand_links, brand_mentions, official_channels, registry
from scamcheck.extract import extract_phones
from scamcheck.models import CheckResult, CheckStatus, Finding, Verdict
from scamcheck.rules import RulesResult
from scamcheck.verdict import check_offline, decide


def codes(text: str) -> list[str]:
    return [f.code for f in brand_links(text).findings]


def test_brand_named_with_a_lookalike_link_is_strong():
    result = brand_links(
        "Australia Post: your parcel is on hold. Update your address at auspost-delivery.top/au"
    )
    assert result.status == CheckStatus.FOUND
    (finding,) = result.findings
    assert finding.code == "brand_link_not_official" and finding.strong
    assert finding.quote == "auspost-delivery.top/au"
    assert "auspost-delivery.top" in finding.detail and "Australia Post" in finding.detail


def test_official_links_are_clear():
    assert codes("Australia Post: track your parcel at https://auspost.com.au/mypost/track") == []
    assert codes("Your myGov inbox has a new message. Sign in at my.gov.au") == []
    assert codes("ATO: lodge online at https://www.ato.gov.au") == []


def test_government_names_accept_any_gov_au_domain_only():
    assert codes("myGov: see servicesaustralia.gov.au") == []
    assert codes("myGov: your refund is ready at mygov-refund.com") == ["brand_link_not_official"]


def test_link_owned_by_another_known_organisation_is_not_impersonation():
    assert codes("Pay with PayPal at Coles: coles.com.au/paypal") == []


def test_shortener_with_a_brand_is_weak():
    result = brand_links("Your Linkt account has an unpaid toll. Pay now: bit.ly/3xYz")
    assert [(f.code, f.strong) for f in result.findings] == [("brand_link_hidden", False)]


def test_defanged_and_vietnamese_messages():
    assert codes("Bưu điện Úc: bưu kiện của bạn bị giữ. Cập nhật tại auspost-vn[.]top") == [
        "brand_link_not_official"
    ]


def test_no_brand_or_no_link_is_clear():
    assert brand_links("Hi mum, my phone broke, text me on this number").status == CheckStatus.CLEAR
    assert brand_links("NAB will never ask for your password by SMS").status == CheckStatus.CLEAR


def test_brand_names_match_whole_words_only():
    assert brand_mentions("the coleslaw and the ANZAC biscuits") == []
    assert [b.name for b, _ in brand_mentions("Commonwealth  Bank alert")] == ["Commonwealth Bank"]


def test_policy_strong_weak_and_failed():
    clean = RulesResult(verdict=Verdict.NO_RED_FLAGS_FOUND)

    def finding(strong: bool) -> Finding:
        return Finding(code="x", strong=strong, quote="q", detail="d")

    found = lambda strong: CheckResult(check="c", status=CheckStatus.FOUND, findings=[finding(strong)])
    assert (
        decide(clean, [CheckResult(check="c", status=CheckStatus.CLEAR)]).verdict
        == Verdict.NO_RED_FLAGS_FOUND
    )
    assert decide(clean, [found(True)]).verdict == Verdict.SCAM
    assert decide(clean, [found(False)]).verdict == Verdict.SUSPICIOUS
    failed = decide(clean, [CheckResult(check="c", status=CheckStatus.FAILED, error="timeout")])
    assert failed.verdict == Verdict.SUSPICIOUS and failed.flags == ["c_failed"]
    # A check never lowers what the rules already found.
    assert decide(RulesResult(verdict=Verdict.SCAM), [found(False)]).verdict == Verdict.SCAM


def test_offline_pipeline_end_to_end():
    decision = check_offline("NAB: unusual sign in detected. Verify your account at nab-secure-login.com")
    assert decision.verdict == Verdict.SCAM
    assert "brand_link_not_official" in decision.flags


def test_every_official_number_is_a_valid_australian_number_with_a_source():
    for brand in registry():
        ch = brand.channels
        assert ch.status in {"listed", "no_general_number", "unverified"}
        if ch.status == "unverified":
            assert not ch.phones and ch.contact_page is None
            continue
        assert ch.contact_page and ch.contact_page.startswith("https://") and ch.checked
        if ch.status == "listed":
            assert ch.phones
        for phone in ch.phones:
            (found,) = extract_phones(phone.number)
            assert found.e164.startswith("+61"), (brand.name, phone.number)


def test_official_channels_say_where_to_check():
    nab = official_channels("NAB")
    assert nab.website == "nab.com.au" and "13 22 65" in [p.number for p in nab.phones]
    assert official_channels("PayPal").status == "no_general_number"
    assert official_channels("Australia Post").status == "unverified"
    assert official_channels("Joe's Plumbing") is None
