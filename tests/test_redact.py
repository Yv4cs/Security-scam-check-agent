from scamcheck.redact import luhn_ok, medicare_ok, redact, tfn_ok


def test_checksums():
    assert luhn_ok("4111 1111 1111 1111")
    assert not luhn_ok("4111 1111 1111 1112")
    assert tfn_ok("123 456 782")
    assert not tfn_ok("123 456 789")
    assert not tfn_ok("111 111 111")
    assert medicare_ok("2123 45670 1")
    assert not medicare_ok("2123 45671 1")


def test_card_tfn_and_medicare_are_removed():
    r = redact("Card 4111-1111-1111-1111, TFN 123 456 782, Medicare 2123 45670 1")
    assert r.text == "Card [CARD], TFN [TFN], Medicare [MEDICARE]"
    assert r.counts == {"CARD": 1, "TFN": 1, "MEDICARE": 1}


def test_numbers_without_a_valid_checksum_stay():
    text = "Order 123 456 789, tracking 4111111111111112, total $1,299.00"
    assert redact(text).text == text


def test_phone_numbers_and_links_stay_because_they_are_evidence():
    text = "Call 0412 345 678 or visit https://nab-secure.help/login"
    assert redact(text).text == text


def test_a_number_to_call_is_not_read_as_a_tfn():
    # Both pass the TFN checksum. After "call" or "text" they are numbers to ring, and they are evidence.
    for text in ("Call 995309696 for details", "Call 123 456 782 now", "Text us on +61 123 456 782"):
        assert redact(text).text == text


def test_a_tfn_is_still_removed_when_named_or_without_context():
    assert redact("Call me back, my TFN is 123 456 782").text == "Call me back, my TFN is [TFN]"
    assert (
        redact("Your tax file number 123456782 was updated").text == "Your tax file number [TFN] was updated"
    )
    assert redact("Ref 123 456 782").text == "Ref [TFN]"
    assert redact("Call us. 123 456 782 is on file").text == "Call us. [TFN] is on file"


def test_bank_details():
    r = redact("Transfer to BSB 062-000 account number 12345678 today")
    assert r.text == "Transfer to BSB [BSB] account number [ACCOUNT] today"


def test_one_time_codes():
    assert redact("Your verification code is 482913. Do not share it.").text == (
        "Your verification code is [CODE]. Do not share it."
    )
    assert redact("482913 is your Microsoft code").text == "[CODE] is your Microsoft code"
    assert redact("Mã OTP của bạn: 7731").text == "Mã OTP của bạn: [CODE]"


def test_email_keeps_domain_only():
    r = redact("Sent to jane.citizen@gmail.com from alerts@commbank-verify.com")
    assert r.text == "Sent to [EMAIL]@gmail.com from [EMAIL]@commbank-verify.com"
    assert r.counts == {"EMAIL": 2}


def test_vietnamese_account_number():
    assert (
        redact("Chuyển khoản vào số tài khoản 0123456789").text == "Chuyển khoản vào số tài khoản [ACCOUNT]"
    )


def test_long_runs_of_spaces_stay_fast():
    # A quadratic pattern takes seconds on 20,000 spaces; a linear one takes milliseconds.
    import time

    for label in ("BSB", "account", "account number"):
        start = time.perf_counter()
        redact(label + " " * 20_000 + "!")
        assert time.perf_counter() - start < 0.5, label


def test_bsb_and_account_forms_still_redacted():
    out = redact("BSB: 062-000 acc no. 1234 5678, BSB 062000, account #12345678, stk 0123456789").text
    assert "062" not in out and "5678" not in out and "0123456789" not in out
