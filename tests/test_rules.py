import pytest

from scamcheck.models import Verdict
from scamcheck.rules import asks_for_secret, asks_to_call_a_number, check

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


def test_a_prize_with_a_number_to_call_is_suspicious():
    text = "Congratulations, you have WON a $1000 gift card! Call 0412 345 678 to claim."
    result = check(text)
    assert "call_a_number" in result.flags
    assert result.verdict == Verdict.SUSPICIOUS


def test_a_prize_with_a_number_to_call_and_urgency_is_scam():
    text = "You are a winner! Call 1800 123 456 immediately to claim your prize."
    assert check(text).verdict == Verdict.SCAM


def test_a_number_to_call_alone_is_not_a_red_flag():
    assert check("Your car is ready for pickup. Call us on 03 9123 4567 if you have questions.").verdict == (
        Verdict.NO_RED_FLAGS_FOUND
    )


def test_calling_a_number_needs_a_full_number_after_the_verb():
    assert asks_to_call_a_number("Please call FREEPHONE 0808 145 4742 between 9am-11pm")
    assert asks_to_call_a_number("Hãy gọi ngay 0912345678 để nhận thưởng")
    assert not asks_to_call_a_number("In an emergency call 000.")
    assert not asks_to_call_a_number("I'll call you at 10:30 tomorrow")
    assert not asks_to_call_a_number("call2optout 08001950382")


@pytest.mark.parametrize(
    "text",
    [
        "You have 1 new voicemail. Please call 0871 918 1503.",
        "We tried to make a delivery to you but were unable to do so, please call 0480 123 456 to re-schedule.",
    ],
)
def test_something_waiting_behind_a_number_to_call_is_suspicious(text):
    result = check(text)
    assert "callback_lure" in result.flags
    assert result.verdict == Verdict.SUSPICIOUS


@pytest.mark.parametrize(
    "text",
    [
        "myGov: You have a new message in your myGov inbox. Please log in to your account to view the details.",
        "You have 1 new voicemail. Call 101 to listen.",
    ],
)
def test_genuine_new_message_notices_are_not_flagged(text):
    assert check(text).verdict == Verdict.NO_RED_FLAGS_FOUND


def test_a_refund_for_cancelling_is_not_a_payment_lure():
    genuine = "Amazon: your order is delayed. If you would like to cancel it for a full refund, call us on 1300 975 708."
    assert "asks_for_payment" not in check(genuine).flags
    assert check(genuine).verdict == Verdict.NO_RED_FLAGS_FOUND
    assert "asks_for_payment" in check("You are owed $48.84. Claim your refund at http://203.0.113.9/r").flags
