# ==============================================================================
# Multi-Stage Dockerfile for RedVox Next-Gen Unified Web Application
# Supports BOTH:
#   1. Standalone Single-Container Deployment (SQLite + WhiteNoise + Local Cache)
#   2. Multi-Container Docker Compose Stack (Nginx + PostgreSQL + Redis + Celery)
# ==============================================================================

# --- Stage 1: Frontend Vue 3 + Vite SPA & WebUSB ADB Builder ---
FROM --platform=$BUILDPLATFORM node:20-alpine AS frontend-builder
WORKDIR /app/frontend

COPY redvox_gui/frontend/package*.json ./
RUN npm ci || npm install

COPY redvox_gui/frontend/ ./
RUN npx vite build --outDir /dist --emptyOutDir

# --- Stage 2: Unified Production Python Runtime ---
FROM python:3.11-slim AS production

LABEL org.opencontainers.image.title="RedVox Python SDK & Next-Gen Django Web Application" \
      org.opencontainers.image.description="Unified RedVox acoustic/infrasound web console with passive always-on station ingestion, holistic sensor DB, correlated .rdvxm/.wav retention, transcription + speaker diarization + RedVox sound labeling, continuous chronological playback, RedVox Cloud sync (2015-2026+), and multi-device sensor array sync." \
      org.opencontainers.image.url="https://github.com/JayM3141/redvox-python-sdk" \
      org.opencontainers.image.source="https://github.com/JayM3141/redvox-python-sdk" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app:/app/redvox_gui" \
    DJANGO_SETTINGS_MODULE="redvox_gui.settings" \
    DEBUG=0 \
    PORT=8000 \
    ALLOWED_HOSTS="*" \
    REDVOX_DATA_DIR="/data" \
    SERVE_MEDIA=1 \
    REDVOX_PASSIVE_INGEST_ENABLED=1 \
    REDVOX_PASSIVE_POLL_SECONDS=60 \
    REDVOX_DEVICE_SYNC_ENABLED=1 \
    REDVOX_ML_MAX_RAM_MB=512 \
    GUNICORN_WORKERS=1 \
    GUNICORN_THREADS=6 \
    GUNICORN_TIMEOUT=180

WORKDIR /app

# Install OS libraries for audio DSP, Postgres, bundled Android ADB, optional iOS USB & native R statistical runtime
RUN DEBIAN_FRONTEND=noninteractive apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libgomp1 \
    build-essential \
    libpq-dev \
    netcat-openbsd \
    curl \
    adb \
    && (DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends r-base-core r-cran-dplyr r-cran-tidyr || DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends r-base-core || true) \
    && (DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends vamp-plugin-sdk sonic-annotator || true) \
    && (DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libimobiledevice-utils ifuse usbmuxd || true) \
    && rm -rf /var/lib/apt/lists/*

# Install RedVox SDK + Django Web Stack in a single unified dependency resolution pass
COPY pyproject.toml README.md LICENSE ./
COPY redvox ./redvox
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e . \
        "django>=5.1,<6.2" \
        "gunicorn>=22.0" \
        "celery>=5.4.0" \
        "redis>=5.0.1" \
        "psycopg2-binary>=2.9.9" \
        "django-redis>=5.4.0" \
        "whitenoise>=6.7.0" \
        "djangorestframework>=3.15.0" \
        "drf-yasg>=1.21.7" \
        "matplotlib>=3.8,<3.12" \
        "seaborn>=0.13.0" \
        "openpyxl>=3.1.2" \
        "scikit-learn>=1.5,<1.11" \
        "onnxruntime>=1.19.0" \
        "onnx>=1.16.0" \
        "skl2onnx>=1.17.0" \
        "lightgbm>=4.5.0" \
        "opentelemetry-distro>=0.48b0" \
        "opentelemetry-exporter-otlp>=1.27.0" \
        "opentelemetry-instrumentation-django>=0.48b0" \
        "opentelemetry-instrumentation-sqlite3>=0.48b0" \
        "opentelemetry-instrumentation-psycopg2>=0.48b0" \
        "opentelemetry-instrumentation-redis>=0.48b0" \
        "opentelemetry-instrumentation-celery>=0.48b0" \
        "opentelemetry-instrumentation-requests>=0.48b0" \
        "opentelemetry-instrumentation-urllib3>=0.48b0" \
        "opentelemetry-instrumentation-urllib>=0.48b0" \
        "opentelemetry-instrumentation-botocore>=0.48b0" \
    && opentelemetry-bootstrap -a install

# Optional heavy add-ons kept in a separate layer so toggling them never invalidates the core stack cache
ARG INSTALL_ASR=0
ARG INSTALL_GPU_TRAINING=0
ARG INSTALL_QUANTUM=0
ARG INSTALL_CHROMA=0
ARG INSTALL_IOS_PY=0
RUN set -e \
    && if [ "$INSTALL_ASR" = "1" ]; then pip install --no-cache-dir "faster-whisper>=1.0.0"; fi \
    && if [ "$INSTALL_GPU_TRAINING" = "1" ]; then pip install --no-cache-dir "torch>=2.4.0" "torchaudio>=2.4.0" "tensorflow>=2.17.0" "tensorflow-hub>=0.16.1" "keras>=3.5.0"; fi \
    && if [ "$INSTALL_QUANTUM" = "1" ]; then pip install --no-cache-dir "qiskit>=1.2.0"; fi \
    && if [ "$INSTALL_CHROMA" = "1" ]; then pip install --no-cache-dir "chromadb>=0.5.0" "huggingface-hub>=0.25.0"; fi \
    && if [ "$INSTALL_IOS_PY" = "1" ]; then pip install --no-cache-dir "pymobiledevice3>=4.0.0"; fi

# Copy Django Web Application, compiled Vue 3 SPA + WebUSB assets, and auto-launch watcher scripts
COPY redvox_gui /app/redvox_gui
COPY scripts/redvox_autolaunch_watcher.py /app/scripts/redvox_autolaunch_watcher.py
COPY install_android_autolaunch.bat uninstall_android_autolaunch.bat /app/
COPY --from=frontend-builder /dist /app/redvox_gui/viewer/static/nextgen

# Prepare persistent data mount and entrypoint
RUN mkdir -p /data/media/audio_cache /data/media/uploads /data/media/samples /data/media/cloud /data/media/data_windows /data/media/passive_ingest /data/media/inbox /data/media/usb_devices /data/media/ml_models /data/media/enhanced_audio /data/media/analysis_sessions /data/media/generated /data/sessions \
    && chmod -R a+rwx /data

COPY docker/entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh

WORKDIR /app/redvox_gui

VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/api/info/" >/dev/null || exit 1

ENTRYPOINT ["/entrypoint.sh"]
CMD ["web"]
