import pytest

from scamcheck.models import Verdict
from scamcheck.rules import asks_for_secret, check

GENUINE = [
    (
        "NAB: Your one-time security code is 123456. If you did not request this code, please contact us "
        "immediately or log in to your app to check your account security."
    ),
    (
        "The Australian Taxation Office: Your Notice of Assessment is now available to view in your myGov "
        "account. Please log in to your secure portal to access your documents."
    ),
    "Flybuys: Your points balance has been updated. Log in to your account to view your latest rewards.",
    "CommBank will never ask you to share your PIN or password by SMS.",
]
SCAMS = [
    # Without urgency or a link the rules stop at SUSPICIOUS; the agent (M3) decides the rest.
    ("NAB: unusual sign in detected. Reply with the verification code we just sent.", Verdict.SUSPICIOUS),
    ("Your account is locked. Enter your password at http://203.0.113.9/login immediately.", Verdict.SCAM),
    ("URGENT: verify your account details now or it will be suspended: auspost-help.top", Verdict.SCAM),
    (
        "Unusual activity on your account. Log in via the secure link to avoid suspension: http://bank-auth.top",
        Verdict.SCAM,
    ),
    (
        "Flybuys: your points balance has been updated. Log in at https://www.flybuys.com.au/x",
        Verdict.NO_RED_FLAGS_FOUND,
    ),
]


@pytest.mark.parametrize("text", GENUINE)
def test_genuine_notices_are_not_scam(text):
    assert check(text).verdict == Verdict.NO_RED_FLAGS_FOUND


@pytest.mark.parametrize(("text", "verdict"), SCAMS)
def test_scams_asking_for_secrets_are_flagged(text, verdict):
    assert check(text).verdict == verdict


def test_asking_for_a_secret_needs_an_ask_and_no_negation():
    assert asks_for_secret("please send us the code you received")
    assert asks_for_secret("Vui lòng nhập mật khẩu tại đây")
    assert not asks_for_secret("your one-time code is 123456")
    assert not asks_for_secret("we will never ask you to share your PIN")
    assert not asks_for_secret("Đừng bao giờ gửi mã OTP cho bất kỳ ai")
