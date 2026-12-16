"""Minimal client for an OpenAI-compatible chat endpoint.

The default is a local llama.cpp server (llama-server), so development and evaluation cost nothing. A hosted
provider with a free tier can be used instead (see PROVIDERS). Its key is read from the environment only,
never from a file or an argument that could end up in shell history, and is never printed.

Only send a hosted provider content that is safe to share: synthetic prompts, never a user's message.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

DEFAULT_URL = "http://127.0.0.1:8090/v1"


@dataclass(frozen=True)
class Provider:
    base_url: str
    key_env: str | None  # environment variable holding the API key; None for a local server


# OpenAI-compatible endpoints. Free tiers and model names change: check each provider's terms before use.
PROVIDERS = {
    "local": Provider(DEFAULT_URL, None),
    "gemini": Provider("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "groq": Provider("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": Provider("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}

_RETRY_STATUS = {408, 429, 500, 502, 503, 504}


def model_label(model_id: str) -> str:
    """'../models/gemma-4-12b-it-UD-Q4_K_XL.gguf' -> 'gemma-4-12b-it-UD-Q4_K_XL'. Other ids are kept as they are."""
    name = model_id.replace("\\", "/").rsplit("/", 1)[-1]
    return name.removesuffix(".gguf")


def _is_local(url: str) -> bool:
    # host.docker.internal is the machine running Docker, as seen from inside a container.
    return urlparse(url).hostname in ("127.0.0.1", "localhost", "::1", "host.docker.internal")


class LLMError(RuntimeError):
    """A request failed. The message never contains the API key."""


class LLM:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
        requests_per_minute: float | None = None,
        retries: int = 4,
        transport: httpx.BaseTransport | None = None,  # for tests
    ):
        self.base_url = (base_url or os.environ.get("SCAMCHECK_LLM_URL") or DEFAULT_URL).rstrip("/")
        if not _is_local(self.base_url) and urlparse(self.base_url).scheme != "https":
            raise ValueError("a remote model server must use https")
        key = api_key or os.environ.get("SCAMCHECK_LLM_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._client = httpx.Client(timeout=timeout, headers=headers, transport=transport)
        self.model = model
        self.retries = retries
        self._interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self._next_slot = 0.0
        self._lock = threading.Lock()

    @classmethod
    def for_provider(cls, name: str, model: str | None = None, **kwargs: Any) -> LLM:
        provider = PROVIDERS[name]
        key = None
        if provider.key_env:
            key = os.environ.get(provider.key_env)
            if not key:
                raise LLMError(f"set {provider.key_env} in the environment to use {name}")
            if not model:
                raise LLMError(f"name a model to use with {name}")
        return cls(base_url=provider.base_url, api_key=key, model=model, **kwargs)

    def _wait_for_slot(self) -> None:
        if not self._interval:
            return
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._interval
        time.sleep(max(0.0, slot - now))

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self.retries + 1):
            self._wait_for_slot()
            try:
                resp = self._client.post(f"{self.base_url}{path}", json=body)
            except httpx.TransportError as e:
                if attempt == self.retries:
                    raise LLMError(
                        f"{type(e).__name__} talking to {urlparse(self.base_url).hostname}"
                    ) from None
            else:
                if resp.status_code < 400:
                    return resp.json()
                if resp.status_code not in _RETRY_STATUS or attempt == self.retries:
                    raise LLMError(f"HTTP {resp.status_code} from {urlparse(self.base_url).hostname}")
            time.sleep(min(2**attempt, 30))
        raise AssertionError("unreachable")

    def model_name(self) -> str:
        """The served model's name, without any local path or file extension (llama-server reports the path)."""
        if self.model:
            return model_label(self.model)
        data = self._client.get(f"{self.base_url}/models").raise_for_status().json()
        return model_label(data["data"][0]["id"])

    def json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        max_tokens: int = 300,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """One chat turn whose reply is constrained to a JSON schema (grammar-constrained on llama.cpp)."""
        body: dict[str, Any] = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}},
        }
        if self.model:
            body["model"] = self.model
        resp = self._post("/chat/completions", body)
        try:
            return json.loads(resp["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError):
            raise LLMError("the reply was not the JSON that was asked for") from None
