# ==============================================================================
# Multi-Stage Dockerfile for RedVox Next-Gen Web Application & Streaming Engine
# Stage 1: Build Vue 3 + Vite Single Page Application
# Stage 2: Production Python Runtime with FFmpeg, Audio Codecs, Gunicorn & Celery
# ==============================================================================

# --- Stage 1: Frontend SPA Builder ---
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend

# Install dependencies
COPY redvox_gui/frontend/package*.json ./
RUN npm ci || npm install

# Build production assets directly to /dist
COPY redvox_gui/frontend/ ./
RUN npx vite build --outDir /dist --emptyOutDir

# --- Stage 2: Production Python Runtime ---
FROM python:3.11-slim AS production

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app:/app/redvox_gui"

WORKDIR /app

# Install OS libraries required for audio DSP, codecs, and database connectors
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    build-essential \
    libpq-dev \
    netcat-openbsd \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install RedVox Python SDK
COPY pyproject.toml README.md ./
COPY redvox ./redvox
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e .

# Install production deployment, REST API, and data analytics dependencies
RUN pip install --no-cache-dir \
    gunicorn \
    celery \
    redis \
    psycopg2-binary \
    django-redis \
    whitenoise \
    djangorestframework \
    drf-yasg \
    matplotlib \
    seaborn \
    quantum_inferno \
    redvox-pandas

# Copy Django Web Application
COPY redvox_gui /app/redvox_gui

# Copy compiled Vue 3 SPA distribution from Stage 1 into Django static directory
COPY --from=frontend-builder /dist /app/redvox_gui/viewer/static/nextgen

# Setup entrypoint script
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

WORKDIR /app/redvox_gui

# Expose internal Gunicorn application port
EXPOSE 8000

ENTRYPOINT ["/entrypoint.sh"]
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "3", "--threads", "2", "--timeout", "120", "redvox_gui.wsgi:application"]
