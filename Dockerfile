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

RUN pip install --no-cache-dir uv

RUN useradd -u 1000 -m appuser

WORKDIR /app

RUN chown appuser:appuser /app

COPY --chown=appuser:appuser --from=builder /app/.venv /app/.venv
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser scripts/ ./scripts/
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser dvc.yaml ./dvc.yaml
COPY --chown=appuser:appuser .dvc/ ./.dvc/
# Carried so the container hashes stage dependencies by the same rules as
# the host. `PYTHONDONTWRITEBYTECODE=1` below already keeps `__pycache__`
# out of the image, but the two must not depend on each other to agree.
COPY --chown=appuser:appuser .dvcignore ./.dvcignore
COPY --chown=appuser:appuser data/raw/ml-latest-small.dvc ./data/raw/ml-latest-small.dvc
COPY --chown=appuser:appuser data/raw/ml-latest-small/ ./data/raw/ml-latest-small/

RUN mkdir -p /mlflow-data data/processed models \
    && chown appuser:appuser /mlflow-data data/processed models

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONDONTWRITEBYTECODE=1

RUN dvc config core.no_scm true

USER appuser

CMD ["dvc", "repro"]
