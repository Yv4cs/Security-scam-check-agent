"""Minimal client for an OpenAI-compatible chat endpoint.

The default is a local llama.cpp server (llama-server), so development and evaluation cost nothing. Any
other OpenAI-compatible endpoint can be used by setting SCAMCHECK_LLM_URL (and SCAMCHECK_LLM_KEY).
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

DEFAULT_URL = "http://127.0.0.1:8090/v1"


def model_label(model_id: str) -> str:
    """'../models/gemma-4-12b-it-UD-Q4_K_XL.gguf' -> 'gemma-4-12b-it-UD-Q4_K_XL'. Other ids are kept as they are."""
    name = model_id.replace("\\", "/").rsplit("/", 1)[-1]
    return name.removesuffix(".gguf")


class LLM:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, timeout: float = 120.0):
        self.base_url = (base_url or os.environ.get("SCAMCHECK_LLM_URL") or DEFAULT_URL).rstrip("/")
        key = api_key or os.environ.get("SCAMCHECK_LLM_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._client = httpx.Client(timeout=timeout, headers=headers)

    def model_name(self) -> str:
        """The served model's name, without any local path or file extension (llama-server reports the path)."""
        data = self._client.get(f"{self.base_url}/models").raise_for_status().json()
        return model_label(data["data"][0]["id"])

    def json(self, system: str, user: str, schema: dict[str, Any], max_tokens: int = 300) -> dict[str, Any]:
        """One chat turn whose reply is constrained to a JSON schema (grammar-constrained on llama.cpp)."""
        body = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}},
        }
        resp = self._client.post(f"{self.base_url}/chat/completions", json=body).raise_for_status().json()
        return json.loads(resp["choices"][0]["message"]["content"])
