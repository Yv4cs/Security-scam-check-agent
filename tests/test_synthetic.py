import random

import pytest

from scamcheck.checks import brand_links
from scamcheck.models import CheckStatus
from scamcheck.synthetic import (
    GENUINE_LINK_STYLES,
    PHONE_STYLE,
    SCAM_LINK_STYLES,
    Case,
    fictional_numbers,
    fill,
    make_link,
    make_phone,
    sample_cases,
    validate,
)


def case(label="scam", style="lookalike", lang="en", brand="Australia Post") -> Case:
    return Case(brand, "parcel on hold", label, style, lang, 0)


def test_cases_are_paired_balanced_and_deterministic():
    cases = sample_cases(36, seed=1)
    assert cases == sample_cases(36, seed=1)
    assert len(cases) == 72
    assert sum(c.label == "scam" for c in cases) == 36
    for scam, legit in zip(cases[::2], cases[1::2], strict=True):
        assert (scam.brand, scam.lang, scam.pair) == (legit.brand, legit.lang, legit.pair)
    assert {c.link_style for c in cases if c.label == "scam"} == set(SCAM_LINK_STYLES)
    assert len({c.brand for c in cases}) == 18
    assert len({c.key for c in cases}) == 72


@pytest.mark.parametrize("style", SCAM_LINK_STYLES)
def test_every_scam_link_is_caught_as_not_official(style):
    c = case(style=style)
    link, domain = make_link(c, random.Random(c.key))
    text = fill("Australia Post: your parcel is on hold. Update your address at {LINK}", link)
    assert (
        validate(c, "Australia Post: your parcel is on hold. Update your address at {LINK}", link, domain)
        == []
    )
    result = brand_links(text)
    assert result.status == CheckStatus.FOUND


@pytest.mark.parametrize("style", GENUINE_LINK_STYLES)
def test_genuine_links_are_official(style):
    c = case(label="legit", style=style)
    link, domain = make_link(c, random.Random(c.key))
    draft = "Australia Post: your parcel was delivered today." + (" Track it at {LINK}" if link else "")
    assert validate(c, draft, link, domain) == []
    assert brand_links(fill(draft, link)).status == CheckStatus.CLEAR


def test_validation_rejects_what_the_model_must_not_write():
    c = case()
    link, domain = make_link(c, random.Random(0))
    assert "placeholder" in validate(c, "Australia Post: parcel on hold, act now", link, domain)[0]
    assert any(
        "expected one link" in p for p in validate(c, "Australia Post: see {LINK} or evil.com", link, domain)
    )
    assert "contains a phone number" in validate(
        c, "Australia Post: call 0412 345 678 or visit {LINK}", link, domain
    )
    assert "does not name Australia Post" in validate(
        c, "Your parcel is on hold, update details: {LINK}", link, domain
    )
    assert "not Vietnamese" in validate(
        case(lang="vi"), "Australia Post: your parcel is on hold {LINK}", link, domain
    )
    legit = case(label="legit", style="none")
    assert validate(
        legit, "Australia Post: please verify your details today to release your parcel.", "", None
    ) == ["genuine message asks for what scams ask for"]


def test_vietnamese_message_passes():
    c = case(lang="vi")
    link, domain = make_link(c, random.Random(c.key))
    draft = "Australia Post: Bưu kiện của bạn đang bị giữ do thiếu địa chỉ. Vui lòng cập nhật tại {LINK}"
    assert validate(c, draft, link, domain) == []


def test_first_batch_is_unchanged_by_the_new_options():
    assert sample_cases(20, seed=0) == sample_cases(20, seed=0, phone_share=0.0, first_pair=0)


def test_phone_pairs_carry_a_fictional_number_and_no_link():
    cases = sample_cases(40, seed=1, english_share=0.85, phone_share=0.5, first_pair=100)
    phone_cases = [c for c in cases if c.link_style == PHONE_STYLE]
    assert phone_cases and {c.label for c in phone_cases} == {"scam", "legit"}
    assert min(c.pair for c in cases) == 100
    numbers = fictional_numbers()
    reserved = set(numbers["mobile"] + numbers["freephone"] + numbers["local_rate"])
    for c in phone_cases:
        rng = random.Random(c.key)
        assert make_link(c, rng) == ("", None)
        phone = make_phone(c, rng)
        assert phone in reserved or phone[:7] in numbers["geographic_prefixes"]


def test_phone_validation_accepts_only_the_given_number():
    c = Case("NAB", "card purchase", "legit", PHONE_STYLE, "en", 100)
    phone = "1300 975 707"
    ok = "NAB: we declined a suspicious card payment. If it wasn't you, call us on {PHONE}."
    assert validate(c, ok, "", None, phone) == []
    assert "phone placeholder" in validate(c, "NAB: we declined a card payment.", "", None, phone)[0]
    extra = "NAB: declined a payment. Call {PHONE} or 0412 345 678."
    assert "contains a phone number other than the one given" in validate(c, extra, "", None, phone)
