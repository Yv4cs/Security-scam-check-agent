# Hugging Face Space: the web page with the offline checks, RDAP domain age and the classifier, on the free CPU
# tier. No LLM agent: messages it would read are answered by the checks and the classifier.
# The source is this repository at SOURCE_REF and the classifier comes from the Hugging Face Hub at MODEL_REV,
# both pinned to commit hashes in the copy uploaded to the Space, so a rebuild serves the same thing.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

ARG SOURCE_REF=main
ARG MODEL_REPO=yv4cs/scam-check-xlmr-en-vi
ARG MODEL_REV=main

WORKDIR /app
ADD https://codeload.github.com/Yv4cs/Security-scam-check-agent/tar.gz/${SOURCE_REF} /tmp/source.tar.gz
RUN tar -xzf /tmp/source.tar.gz --strip-components=1 && rm /tmp/source.tar.gz \
    && uv sync --frozen --no-dev --group api

ADD https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REV}/model.int8.onnx /models/classifier/
ADD https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REV}/tokenizer.json /models/classifier/
RUN chmod -R a+rX /models

# Spaces run the container as uid 1000.
RUN useradd --create-home --uid 1000 user
USER user
ENV PATH="/app/.venv/bin:$PATH" \
    SCAMCHECK_MODEL_DIR=/models/classifier \
    SCAMCHECK_CACHE_DIR=/tmp/scamcheck \
    SCAMCHECK_ONLINE=1 \
    SCAMCHECK_PROXY_HOPS=1
EXPOSE 7860
CMD ["uvicorn", "scamcheck.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]
