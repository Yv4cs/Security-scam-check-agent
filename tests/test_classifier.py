from pathlib import Path

import pytest

MODEL = Path(__file__).resolve().parents[1] / "models" / "xlm-roberta-base-distill-hard-onnx"
pytestmark = pytest.mark.skipif(not (MODEL / "model.int8.onnx").exists(), reason="exported model not present")


def test_scores_are_probabilities_and_rank_a_lure_above_a_chat():
    pytest.importorskip("onnxruntime")
    from scamcheck.classifier import Classifier

    c = Classifier(MODEL)
    probs = c.probs("hi, running late, see you at 6")
    assert abs(sum(probs.values()) - 1) < 1e-4
    lure = c.scam_score("URGENT: your account is suspended, verify now at http://secure-login-check.xyz")
    assert lure > c.scam_score("hi, running late, see you at 6")
