FROM python:3.15-slim

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    MEMWELL_HOST=0.0.0.0 \
    MEMWELL_PORT=8000 \
    MEMWELL_DATA_DIR=/data

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 memwell && mkdir -p /data && chown memwell /data
USER memwell
VOLUME ["/data"]
EXPOSE 8000

CMD ["/app/.venv/bin/memwell", "serve"]
