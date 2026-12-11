FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install deps first for layer caching
COPY pyproject.toml ./
RUN mkdir -p src/chronos_mem && touch src/chronos_mem/__init__.py \
    && pip install -e .

COPY alembic.ini ./
COPY alembic ./alembic
COPY src ./src

# Test image: adds pytest etc. tests/ and scripts/ are bind-mounted by compose (service `test`).
FROM base AS dev
RUN pip install -e ".[dev]"
CMD ["pytest"]

# Default (last) stage: what api / migrate / worker use.
FROM base AS runtime
EXPOSE 8000
CMD ["uvicorn", "chronos_mem.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
