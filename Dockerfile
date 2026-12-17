# The scam-check API and web page, CPU only. The classifier is mounted at run time (see compose.yaml),
# and the LLM agent, when used, runs outside the container.
FROM python:3.13-slim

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

RUN useradd --create-home --uid 10001 app
USER app
ENV PATH="/app/.venv/bin:$PATH" \
    SCAMCHECK_MODEL_DIR=/models/classifier \
    SCAMCHECK_CACHE_DIR=/tmp/scamcheck
EXPOSE 8000
CMD ["uvicorn", "scamcheck.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
