#!/bin/sh
set -e

echo "=== RedVox Next-Gen Unified Container Initializing ==="

# Wait for PostgreSQL only when externally configured (Docker Compose / managed DB)
if [ -n "$DB_HOST" ]; then
    HOST="${DB_HOST}"
    PORT_DB="${DB_PORT:-5432}"
    echo "Waiting for PostgreSQL at ${HOST}:${PORT_DB}..."
    while ! nc -z "$HOST" "$PORT_DB"; do
        sleep 0.5
    done
    echo "PostgreSQL is ready!"
fi

# Wait for Redis only when externally configured (Docker Compose / managed Redis)
if [ -n "$REDIS_HOST" ]; then
    R_HOST="${REDIS_HOST}"
    R_PORT="${REDIS_PORT:-6379}"
    echo "Waiting for Redis at ${R_HOST}:${R_PORT}..."
    while ! nc -z "$R_HOST" "$R_PORT"; do
        sleep 0.5
    done
    echo "Redis is ready!"
fi

# Ensure persistent media & session directory structure exists
DATA_ROOT="${REDVOX_DATA_DIR:-/app/redvox_gui}"
MEDIA_DIR="${REDVOX_MEDIA_ROOT:-${DATA_ROOT}/media}"
mkdir -p \
    "${DATA_ROOT}/sessions" \
    "${MEDIA_DIR}/audio_cache" \
    "${MEDIA_DIR}/uploads" \
    "${MEDIA_DIR}/samples" \
    "${MEDIA_DIR}/cloud" \
    "${MEDIA_DIR}/data_windows" \
    "${MEDIA_DIR}/passive_ingest" \
    "${MEDIA_DIR}/inbox" \
    "${MEDIA_DIR}/usb_devices" \
    "${MEDIA_DIR}/ml_models" \
    "${MEDIA_DIR}/enhanced_audio" \
    "${MEDIA_DIR}/analysis_sessions" \
    "${MEDIA_DIR}/generated"

# Seed bundled RedVox API 900 & API 1000 sample packets on first boot if samples dir is empty
if [ "${REDVOX_SEED_SAMPLES:-1}" != "0" ] && [ -d "/app/redvox/tests/test_data" ]; then
    if [ -z "$(find "${MEDIA_DIR}/samples" -maxdepth 1 \( -name '*.rdvxm' -o -name '*.rdvxz' \) 2>/dev/null)" ]; then
        echo "Seeding initial RedVox sample packets into ${MEDIA_DIR}/samples..."
        cp -n /app/redvox/tests/test_data/*.rdvxm "${MEDIA_DIR}/samples/" 2>/dev/null || true
        cp -n /app/redvox/tests/test_data/*.rdvxz "${MEDIA_DIR}/samples/" 2>/dev/null || true
    fi
fi

# Apply database migrations (SQLite in standalone mode or PostgreSQL in Compose mode)
if [ "${SKIP_MIGRATE:-0}" != "1" ]; then
    echo "Applying database migrations..."
    python manage.py migrate --noinput
fi

# Collect static assets for WhiteNoise / Nginx
if [ "${SKIP_COLLECTSTATIC:-0}" != "1" ]; then
    echo "Collecting static assets..."
    python manage.py collectstatic --noinput --clear
fi

# Default "web" command binds to dynamic $PORT for standalone Docker & PaaS platforms
export DJANGO_SETTINGS_MODULE="${DJANGO_SETTINGS_MODULE:-redvox_gui.settings}"
if [ "$1" = "web" ] || [ -z "$1" ]; then
    APP_PORT="${PORT:-8000}"
    WORKERS="${GUNICORN_WORKERS:-1}"
    THREADS="${GUNICORN_THREADS:-6}"
    TIMEOUT="${GUNICORN_TIMEOUT:-180}"
    # Avoid localhost:4318 export errors when running locally without an OTLP collector.
    # On Railway, OTEL_EXPORTER_OTLP_ENDPOINT/PROTOCOL/HEADERS/SERVICE_NAME/SERVICE_VERSION
    # are injected automatically and read untouched by the OpenTelemetry SDK.
    if [ -z "${OTEL_EXPORTER_OTLP_ENDPOINT:-}" ] && [ -z "${OTEL_EXPORTER_OTLP_TRACES_ENDPOINT:-}" ] && [ -z "${OTEL_TRACES_EXPORTER:-}" ]; then
        export OTEL_TRACES_EXPORTER="none"
        export OTEL_METRICS_EXPORTER="${OTEL_METRICS_EXPORTER:-none}"
        export OTEL_LOGS_EXPORTER="${OTEL_LOGS_EXPORTER:-none}"
    fi
    if command -v opentelemetry-instrument >/dev/null 2>&1; then
        echo "=== Starting OpenTelemetry-Instrumented Gunicorn on 0.0.0.0:${APP_PORT} (workers=${WORKERS}, threads=${THREADS}) ==="
        exec opentelemetry-instrument \
            gunicorn \
            --bind "0.0.0.0:${APP_PORT}" \
            --workers "${WORKERS}" \
            --threads "${THREADS}" \
            --timeout "${TIMEOUT}" \
            redvox_gui.wsgi:application
    fi
    echo "=== Starting Gunicorn on 0.0.0.0:${APP_PORT} (workers=${WORKERS}, threads=${THREADS}) ==="
    exec gunicorn \
        --bind "0.0.0.0:${APP_PORT}" \
        --workers "${WORKERS}" \
        --threads "${THREADS}" \
        --timeout "${TIMEOUT}" \
        redvox_gui.wsgi:application
fi

echo "=== Executing Custom Service Command: $@ ==="
exec "$@"
