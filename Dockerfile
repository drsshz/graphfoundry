# syntax=docker/dockerfile:1.10

FROM python:3.13.11-slim-bookworm@sha256:20080e807bfc404f8450b185cf0fc95d553462673598549613735f70a5b4d5d0 AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 /uv /uvx /bin/

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_CACHE_DIR=/root/.cache/uv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install locked third-party dependencies first so source edits retain this layer.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --no-install-project

COPY README.md ./
COPY src/ ./src/
COPY alembic.ini ./
COPY migrations/ ./migrations/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

ARG GRAPHFOUNDRY_MODEL_ID=HuggingFaceTB/SmolLM2-360M-Instruct
ARG GRAPHFOUNDRY_MODEL_REVISION=a10cc1512eabd3dde888204e902eca88bddb4951
RUN mkdir -p /opt/models/smollm2-360m-instruct \
    && /opt/venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='${GRAPHFOUNDRY_MODEL_ID}', revision='${GRAPHFOUNDRY_MODEL_REVISION}', local_dir='/opt/models/smollm2-360m-instruct', allow_patterns=['config.json','generation_config.json','merges.txt','model.safetensors','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.json'])"

FROM python:3.13.11-slim-bookworm@sha256:20080e807bfc404f8450b185cf0fc95d553462673598549613735f70a5b4d5d0 AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    HOME=/home/graphfoundry \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/models/smollm2-360m-instruct /opt/models/smollm2-360m-instruct
COPY --from=builder /app/alembic.ini /app/alembic.ini
COPY --from=builder /app/migrations/ /app/migrations/

RUN groupadd --system --gid 10001 graphfoundry \
    && useradd --system --uid 999 --gid graphfoundry \
        --home-dir /home/graphfoundry --no-create-home graphfoundry \
    && install -d -o graphfoundry -g graphfoundry -m 0700 /home/graphfoundry/.ray \
    && install -d -o graphfoundry -g graphfoundry -m 1777 /tmp/ray

# Compose replaces this local-Raylet probe with service-specific readiness checks.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "from pathlib import Path; import sys; s=Path('/tmp/ray/session_latest/sockets/raylet'); p=any('raylet/raylet' in x.read_text(errors='ignore') for x in Path('/proc').glob('[0-9]*/cmdline')); sys.exit(0 if s.exists() and p else 1)"

USER graphfoundry:graphfoundry

CMD ["python", "-c", "import graphfoundry; print('GraphFoundry image ready')"]

FROM builder AS integration-builder
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable

FROM runtime AS integration
COPY --from=integration-builder /opt/venv /opt/venv
COPY pyproject.toml /app/pyproject.toml
COPY tests/integration/ /app/tests/integration/
COPY alembic.ini /app/alembic.ini
COPY migrations/ /app/migrations/

USER graphfoundry:graphfoundry
ENTRYPOINT ["python", "-m", "pytest"]
