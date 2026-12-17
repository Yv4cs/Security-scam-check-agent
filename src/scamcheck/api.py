"""HTTP API and web page for the checker.

    uv run --group api uvicorn scamcheck.api:create_app --factory --port 8000

Configuration, all from the environment:
- SCAMCHECK_MODEL_DIR       exported classifier (default models/xlm-roberta-base-distill-hard-family-s2-vocab40k-onnx)
- SCAMCHECK_LLM_URL         OpenAI-compatible server for the agent, e.g. http://127.0.0.1:8090/v1. Unset: no
                            agent, the checks and the classifier decide.
- SCAMCHECK_ONLINE=1        also run RDAP domain age and link reputation (keys as in reputation.py)
- SCAMCHECK_RATE_PER_MINUTE / SCAMCHECK_RATE_PER_DAY   requests per client (default 10 / 200)
- SCAMCHECK_PROXY_HOPS=N    number of trusted proxies in front of the app (default 0: X-Forwarded-For is
                            ignored). The client address is the Nth X-Forwarded-For entry from the right, the
                            one the outermost trusted proxy wrote; entries further left are sent by the client
                            and could be forged to dodge the rate limit.
- SCAMCHECK_CLIENT_IP_HEADER  header set by a trusted edge that replaces any value the client sent, e.g.
                            cf-connecting-ip behind Cloudflare. When the request has it, it wins over
                            X-Forwarded-For. Only set it when every request passes that edge.

Every response carries security headers. The page's one inline <script> and <style> are allowed by their
SHA-256 hashes in the Content-Security-Policy, computed from the file at start-up, so nothing else can run.

Privacy: messages are never stored or logged. Each request writes one trace line (timings, gate decision,
verdict, internal score) with a random request id and no message text and no client address.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from scamcheck.pipeline import DEFAULT_THRESHOLD, Pipeline

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
MAX_CHARS = 2000

log = logging.getLogger("scamcheck.trace")


def _inline_hashes(html: str, tag: str) -> str:
    """CSP sources for each inline <tag>...</tag> block, as the browser hashes them.

    Browsers hash the text after the HTML parser has turned CRLF and lone CR into LF, so the same is done here:
    a Windows checkout has CRLF, Linux has LF, and both must give the hashes the browser computes.
    """
    html = html.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.findall(rf"<{tag}>(.*?)</{tag}>", html, re.DOTALL)
    return " ".join(
        "'sha256-" + base64.b64encode(hashlib.sha256(b.encode()).digest()).decode() + "'" for b in blocks
    )


def security_headers(html: str) -> dict[str, str]:
    csp = "; ".join(
        [
            "default-src 'none'",
            f"script-src {_inline_hashes(html, 'script')}",
            f"style-src {_inline_hashes(html, 'style')}",
            "img-src data:",  # the favicon
            "connect-src 'self'",
            "base-uri 'none'",
            "form-action 'self'",
            "frame-ancestors 'none'",
        ]
    )
    return {
        "Content-Security-Policy": csp,
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=()",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Strict-Transport-Security": "max-age=31536000",  # ignored by browsers over plain http
    }


class CheckRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)


class RateLimiter:
    """Sliding windows per client, in memory: enough for one process. A shared store is needed to scale out."""

    def __init__(self, per_minute: int, per_day: int):
        self.windows = ((60.0, per_minute), (86400.0, per_day))
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def retry_after(self, client: str, now: float | None = None) -> int:
        """0 when the request may go ahead (and it is counted), else seconds to wait."""
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] > self.windows[-1][0]:
                hits.popleft()
            for span, limit in self.windows:
                recent = [t for t in hits if now - t <= span]
                if len(recent) >= limit:
                    return max(1, int(span - (now - recent[0])) + 1)
            hits.append(now)
            return 0


def client_address(forwarded: str | None, peer: str, hops: int) -> str:
    """The address to rate-limit: the peer itself, or the one the outermost of `hops` trusted proxies saw."""
    if hops <= 0 or not forwarded:
        return peer
    entries = [e.strip() for e in forwarded.split(",") if e.strip()]
    if not entries:
        return peer
    # Each proxy appends the address it received from, so the last `hops` entries are trustworthy.
    return entries[-hops] if len(entries) >= hops else entries[0]


def pipeline_from_env() -> Pipeline:
    pipe = Pipeline(threshold=float(os.environ.get("SCAMCHECK_THRESHOLD", str(DEFAULT_THRESHOLD))))
    model_dir = Path(
        os.environ.get(
            "SCAMCHECK_MODEL_DIR", ROOT / "models" / "xlm-roberta-base-distill-hard-family-s2-vocab40k-onnx"
        )
    )
    if (model_dir / "model.int8.onnx").exists():
        from scamcheck.classifier import Classifier

        pipe.classifier = Classifier(model_dir)
    else:
        log.warning(
            "no classifier at %s: every message goes to the agent or is checked by rules only", model_dir
        )
    if url := os.environ.get("SCAMCHECK_LLM_URL"):
        from scamcheck.llm import LLM

        pipe.llm = LLM(base_url=url, timeout=60.0, retries=1)
    if os.environ.get("SCAMCHECK_ONLINE") == "1":
        from scamcheck.rdap import RdapClient, default_cache_dir
        from scamcheck.reputation import services_from_env

        pipe.rdap = RdapClient(cache_dir=default_cache_dir())
        pipe.services = services_from_env()
    return pipe


def create_app(pipeline: Pipeline | None = None, limiter: RateLimiter | None = None) -> FastAPI:
    if not log.handlers:  # one JSON line per request on stdout
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False
    app = FastAPI(title="scam-check", docs_url=None, redoc_url=None)
    page = (STATIC / "index.html").read_bytes()  # read once: served as is, and hashed for the CSP
    headers = security_headers(page.decode("utf-8"))

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.update(headers)
        return response

    pipe = pipeline if pipeline is not None else pipeline_from_env()
    limits = limiter or RateLimiter(
        int(os.environ.get("SCAMCHECK_RATE_PER_MINUTE", "10")),
        int(os.environ.get("SCAMCHECK_RATE_PER_DAY", "200")),
    )
    hops = int(os.environ.get("SCAMCHECK_PROXY_HOPS", "0"))
    ip_header = os.environ.get("SCAMCHECK_CLIENT_IP_HEADER", "").strip().lower()

    def client_of(request: Request) -> str:
        if ip_header and (edge := request.headers.get(ip_header, "").strip()):
            return edge
        peer = request.client.host if request.client else "unknown"
        return client_address(request.headers.get("x-forwarded-for"), peer, hops)

    @app.get("/api/health")
    def health() -> dict:
        return {
            "classifier": pipe.classifier is not None,
            "agent": pipe.llm is not None,
            "online": pipe.rdap is not None,
        }

    @app.post("/api/check")
    def check(body: CheckRequest, request: Request) -> JSONResponse:
        wait = limits.retry_after(client_of(request))
        if wait:
            raise HTTPException(
                429, "Too many checks. Please try again later.", headers={"Retry-After": str(wait)}
            )
        request_id = uuid.uuid4().hex[:12]
        start = time.perf_counter()
        answer, trace = pipe.run(body.text)
        log.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "lang": answer.lang,
                    "chars": len(body.text),
                    "verdict": answer.verdict.value,
                    "gate": trace.gate,
                    "score": None if trace.score is None else round(trace.score, 4),
                    "ms": {**trace.ms, "total": round(1000 * (time.perf_counter() - start), 1)},
                    "flags": trace.flags,
                    "agent_failed": trace.agent_failed,
                    "dropped_reasons": trace.dropped_reasons,
                }
            )
        )
        return JSONResponse(
            {"request_id": request_id, **answer.model_dump(mode="json")},
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/")
    def index() -> HTMLResponse:
        return HTMLResponse(page)

    return app
