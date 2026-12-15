from scamcheck.extract import extract, extract_emails, extract_phones, extract_urls, normalise


def hosts(text: str) -> list[str]:
    return [u.host for u in extract_urls(text)]


def test_plain_and_schemeless_links():
    text = "Your parcel is on hold. Update details at https://auspost-redelivery.com/track?id=88 or auspost.help/x"
    urls = extract_urls(text)
    assert [u.host for u in urls] == ["auspost-redelivery.com", "auspost.help"]
    assert urls[0].url == "https://auspost-redelivery.com/track?id=88"
    assert urls[1].url == "http://auspost.help/x"


def test_registered_domain_uses_public_suffix():
    (url,) = extract_urls("Log in at https://secure.nab.com.au.verify-login.net/au")
    assert url.registered_domain == "verify-login.net"
    (url,) = extract_urls("https://my.gov.au/en")
    assert url.registered_domain == "my.gov.au"


def test_hosting_platform_subdomain_is_its_own_site():
    (url,) = extract_urls("Claim your points: https://woolies-rewards.github.io/claim")
    assert url.registered_domain == "woolies-rewards.github.io"


def test_defanged_links_are_recovered_and_flagged():
    (url,) = extract_urls("hxxps://linkt-toll[.]com/pay now")
    assert url.host == "linkt-toll.com"
    assert url.was_obfuscated
    (url,) = extract_urls("visit ato-refund(dot)info")
    assert url.host == "ato-refund.info"


def test_trailing_punctuation_is_not_part_of_the_link():
    assert hosts("Go to https://example.com.au/a). Thanks.") == ["example.com.au"]
    (url,) = extract_urls("(see https://example.com.au/path.)")
    assert url.url == "https://example.com.au/path"


def test_shortener_ip_and_punycode_flags():
    short, ip, idn = extract_urls("bit.ly/3xYz http://203.0.113.7/login https://аuspost.com.au/x")
    assert short.is_shortener
    assert ip.is_ip and ip.registered_domain == "203.0.113.7"
    assert idn.is_punycode  # the first letter is Cyrillic


def test_numbers_and_file_names_are_not_links():
    assert hosts("Total $12.99, version 3.5, see invoice.pdf, e.g. tomorrow") == []


def test_email_domains_are_not_links():
    text = "Reply to support@woolworths-help.com"
    assert hosts(text) == []
    assert extract_emails(text) == ["support@woolworths-help.com"]


def test_zero_width_characters_are_removed():
    clean, _ = normalise("aus\u200bpost.com.au")
    assert clean == "auspost.com.au"


def test_australian_phone_numbers():
    phones = extract_phones("Call 0412 345 678 or 1800 123 456, or +61 2 9876 5432 today")
    assert [(p.e164, p.kind) for p in phones] == [
        ("+61412345678", "mobile"),
        ("+611800123456", "toll_free"),
        ("+61298765432", "fixed_line"),
    ]


def test_vietnamese_message():
    text = "Quý khách có bưu kiện chưa giao. Vui lòng cập nhật địa chỉ tại auspost-vn[.]top hoặc gọi 0412 345 678."
    ind = extract(text)
    assert [u.registered_domain for u in ind.urls] == ["auspost-vn.top"]
    assert [p.e164 for p in ind.phones] == ["+61412345678"]


def test_duplicates_are_collapsed():
    assert hosts("https://a-scam.com/x https://a-scam.com/x") == ["a-scam.com"]


def test_email_inside_a_link_keeps_the_whole_link():
    (url,) = extract_urls("Redeem at https://woolworths-rewards.vip/r?u=jane.citizen@gmail.com now")
    assert url.url == "https://woolworths-rewards.vip/r?u=jane.citizen@gmail.com"


def test_email_local_part_that_looks_like_a_domain_is_not_a_link():
    assert hosts("Write to help.online@service-au.com") == []


def test_upper_case_scheme_is_normalised_and_collapsed():
    urls = extract_urls("LOG ONTO HTTP://WWW.URAWINNER.COM/Claim or http://www.urawinner.com/Claim")
    assert [u.url for u in urls] == ["http://www.urawinner.com/Claim"]  # the path keeps its case


def test_link_split_by_a_space_is_rejoined_and_flagged():
    (url,) = extract_urls("Click http://tdbankmobile.cleanbeautytalk.c om/tdmobile Internet support team.")
    assert url.url == "http://tdbankmobile.cleanbeautytalk.com/tdmobile"
    assert url.registered_domain == "cleanbeautytalk.com"
    assert url.was_obfuscated
    for text in (
        "Pay at www.linkt-toll .com.au/pay",
        "Pay at www.linkt-toll. com.au/pay",
        "https://linkt-toll.co m/pay",
    ):
        (url,) = extract_urls(text)
        assert url.registered_domain in {"linkt-toll.com.au", "linkt-toll.com"}, text
        assert url.was_obfuscated, text


def test_words_after_a_link_are_not_joined_to_it():
    for text in (
        "See https://example.com today",
        "See https://example.com is it real?",
        "Go to www.example.com. me too",
        "Go to www.example.com. It works",
        "https://example.com.au no worries",
    ):
        (url,) = extract_urls(text)
        assert url.registered_domain in {"example.com", "example.com.au"}, text
        assert not url.was_obfuscated, text


def test_spaces_in_ordinary_sentences_are_left_alone():
    _, changed = normalise("I finished early . com back later. Co-op is open")
    assert not changed
    assert hosts("I finished early . com back later") == []


def test_broken_scheme_is_repaired_without_counting_as_obfuscation():
    (url,) = extract_urls("Please go to https:// westpac-mobile.cc/2update now")
    assert url.url == "https://westpac-mobile.cc/2update"
    assert not url.was_obfuscated
    (url,) = extract_urls("Log in via http:/95.141.32.7:81/x")
    assert url.url == "http://95.141.32.7:81/x"


def test_text_glued_after_a_link_is_dropped():
    assert hosts("TnCs www.Ldew.com1win150ppmx3age16") == ["www.ldew.com"]
    assert hosts("Ts&Cs www.Ldew.com.subs16+1win150ppmx3") == ["www.ldew.com"]
    assert hosts("version3.5 and invoice.pdf2") == []  # no scheme or www, so nothing is trimmed


def test_word_glued_before_www_is_dropped():
    (url,) = extract_urls("verify your account details.www.97bmo.tk")
    assert url.host == "www.97bmo.tk"
    assert url.raw == "www.97bmo.tk"


def test_sentences_glued_without_a_space_are_not_links():
    text = "A refund is due to over payment.Click the secure link http:// 103.208.86.96 to claim"
    assert hosts(text) == ["103.208.86.96"]
    assert hosts("Hello.How u doing? Quiz.Win a prize") == []


def test_title_case_links_still_count():
    assert hosts("Visit Auspost.Com.Au today") == ["auspost.com.au"]
    assert hosts("Claim at Prize-Draw.Click/now") == ["prize-draw.click"]  # a path makes it a link
    assert hosts("Go to https://Prize.Win") == ["prize.win"]
