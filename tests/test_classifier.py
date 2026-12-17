from pathlib import Path

import pytest

MODEL = (
    Path(__file__).resolve().parents[1] / "models" / "xlm-roberta-base-distill-hard-family-s2-vocab40k-onnx"
)
pytestmark = pytest.mark.skipif(not (MODEL / "model.int8.onnx").exists(), reason="exported model not present")


def test_scores_are_probabilities_and_rank_a_lure_above_a_chat():
    pytest.importorskip("onnxruntime")
    from scamcheck.classifier import Classifier

    c = Classifier(MODEL)
    probs = c.probs("hi, running late, see you at 6")
    assert abs(sum(probs.values()) - 1) < 1e-4
    lure = c.scam_score("URGENT: your account is suspended, verify now at http://secure-login-check.xyz")
    assert lure > c.scam_score("hi, running late, see you at 6")


def test_a_hi_mum_scam_reaches_the_agent_and_a_family_text_does_not():
    pytest.importorskip("onnxruntime")
    from scamcheck.classifier import Classifier
    from scamcheck.pipeline import DEFAULT_THRESHOLD

    c = Classifier(MODEL)
    scam = (
        "Hi mum, I dropped my phone in the toilet, this is my new number. Can you text me back on WhatsApp?"
    )
    assert c.scam_score(scam) >= DEFAULT_THRESHOLD
    assert c.scam_score("Hi mum, landed safely, will call you tonight") < DEFAULT_THRESHOLD
