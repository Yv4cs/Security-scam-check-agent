# Public demo on Render's free plan (see render.yaml): the web page with the offline checks, RDAP domain age and
# the classifier, on CPU. No LLM agent and no blocklist lookups, so no keys. Built from the repository root,
# like ../Dockerfile, plus the classifier from the Hugging Face Hub, pinned to a commit so a rebuild serves the
# same model.
FROM python:3.15-slim

# Security fixes Debian released after the base image was built. pip is removed: uv installs everything, and
# pip's bundled copies of urllib3, msgpack and setuptools would only add unpatched code to the image.
RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/* \
    && python -m pip uninstall -y pip

COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --group api --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --group api

ARG MODEL=https://huggingface.co/yv4cs/scam-check-xlmr-en-vi/resolve/35e0ff45d8af9d68217197bbcd28f30d1c9b94a5
ADD ${MODEL}/model.int8.onnx ${MODEL}/tokenizer.json /models/classifier/
RUN chmod -R a+rX /models

RUN useradd --create-home --uid 10001 app
USER app
ENV PATH="/app/.venv/bin:$PATH" \
    SCAMCHECK_MODEL_DIR=/models/classifier \
    SCAMCHECK_CACHE_DIR=/tmp/scamcheck
# Render sets PORT.
CMD ["sh", "-c", "exec uvicorn scamcheck.api:create_app --factory --host 0.0.0.0 --port ${PORT:-10000}"]
