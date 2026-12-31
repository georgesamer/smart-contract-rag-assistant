# syntax=docker/dockerfile:1

ARG PYTHON_VERSION=3.11.9
FROM python:${PYTHON_VERSION}-slim AS base

# Prevent .pyc files, keep logs unbuffered, and avoid hardlink warnings with cache mounts
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

# Writable home and cache directories for the non-root appuser
ENV HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    HF_HOME=/tmp/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/tmp/.cache/sentence_transformers \
    TORCH_HOME=/tmp/.cache/torch

# Copy uv binary from the official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/

WORKDIR /app

# Create a non-privileged user
ARG UID=10001
RUN adduser \
    --disabled-password \
    --gecos "" \
    --home "/nonexistent" \
    --shell "/sbin/nologin" \
    --no-create-home \
    --uid "${UID}" \
    appuser

# Install dependencies with uv (leveraging BuildKit cache and bind mount)
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=requirements.txt,target=requirements.txt \
    uv pip install --system -r requirements.txt

USER appuser

# Copy application code
COPY . .

EXPOSE 8000
EXPOSE 7860

CMD uvicorn server:app --host 0.0.0.0 --port 8000