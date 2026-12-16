import httpx
import pytest

from scamcheck import llm as llm_module
from scamcheck.llm import LLM, LLMError, model_label


def test_model_label_drops_path_and_extension():
    assert model_label("../models/gemma-4-12b-it-UD-Q4_K_XL.gguf") == "gemma-4-12b-it-UD-Q4_K_XL"
    assert model_label("some-hosted-model") == "some-hosted-model"


def test_remote_servers_must_use_https():
    with pytest.raises(ValueError):
        LLM(base_url="http://example.com/v1")
    LLM(base_url="http://127.0.0.1:8090/v1")
    LLM(base_url="http://host.docker.internal:8090/v1")  # the Docker host, from a container


def test_hosted_provider_needs_a_key_from_the_environment(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        LLM.for_provider("groq", "m")


def test_retries_rate_limits_and_never_leaks_the_key(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(429)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"text": "hi"}'}}]})

    client = LLM(
        base_url="https://api.example.com/v1",
        api_key="secret-key",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    assert client.json("s", "u", {}) == {"text": "hi"}
    assert len(calls) == 3 and calls[0].headers["authorization"] == "Bearer secret-key"

    failing = LLM(
        base_url="https://api.example.com/v1",
        api_key="secret-key",
        model="m",
        retries=1,
        transport=httpx.MockTransport(lambda r: httpx.Response(401)),
    )
    with pytest.raises(LLMError) as err:
        failing.json("s", "u", {})
    assert "secret-key" not in str(err.value) and "401" in str(err.value)
