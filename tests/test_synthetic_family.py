from scamcheck.synthetic_family import FamilyCase, sample_cases, validate


def case(label: str, lang: str = "en", relative: str = "Mum") -> FamilyCase:
    return FamilyCase(relative, "t", label, False, lang, 0)


def test_pairs_share_relative_and_language():
    cases = sample_cases(12, seed=0)
    assert len(cases) == 24
    for scam, legit in zip(cases[::2], cases[1::2], strict=True):
        assert (scam.label, legit.label) == ("scam", "legit")
        assert (scam.relative, scam.lang) == (legit.relative, legit.lang)


def test_a_scam_must_claim_a_new_number():
    assert (
        validate(case("scam"), "Hi Mum, it's me, my phone fell in the toilet, this is my new number x") == []
    )
    assert "scam does not claim a new number" in validate(case("scam"), "Hi Mum, can you call me later?")
    vi = case("scam", "vi", "Mẹ")
    assert validate(vi, "Mẹ ơi, con bị rơi điện thoại, đây là số mới của con, mẹ nhắn Zalo nhé") == []


def test_a_genuine_text_must_not_claim_one():
    assert validate(case("legit"), "Hi Mum, landed safely, will call you tonight xx") == []
    assert "genuine text claims a new number" in validate(
        case("legit"), "Mum, I got a new phone! Same number"
    )


def test_no_links_or_unrequested_numbers():
    problems = validate(case("scam"), "Hi Mum new number, message me at https://wa.me/123 or 0412 345 678")
    assert "contains a link" in problems
    assert "contains a phone number other than the one given" in problems
