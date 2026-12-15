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
