# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

RUN pip install --no-cache-dir uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

COPY src/ ./src/
RUN uv sync --frozen


FROM python:3.12-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -u 1000 -m appuser

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY dvc.yaml ./dvc.yaml
COPY .dvc/ ./.dvc/
COPY data/raw/ml-latest-small.dvc ./data/raw/ml-latest-small.dvc
COPY data/raw/ml-latest-small/ ./data/raw/ml-latest-small/

RUN mkdir -p /mlflow-data && chown appuser:appuser /mlflow-data
RUN chown -R appuser:appuser /app

ENV PATH="/app/.venv/bin:$PATH"

USER appuser

CMD ["dvc", "repro"]
