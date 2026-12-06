#!/bin/sh
set -e

echo "=== RedVox Next-Gen Web Application Container Initializing ==="

# Wait for PostgreSQL if DATABASE_URL or DB_HOST is set
if [ -n "$DB_HOST" ] || [ -n "$DATABASE_URL" ]; then
    HOST="${DB_HOST:-db}"
    PORT="${DB_PORT:-5432}"
    echo "Waiting for PostgreSQL at ${HOST}:${PORT}..."
    while ! nc -z "$HOST" "$PORT"; do
        sleep 0.5
    done
    echo "PostgreSQL is ready!"
fi

# Wait for Redis if REDIS_URL or REDIS_HOST is set
if [ -n "$REDIS_HOST" ] || [ -n "$REDIS_URL" ]; then
    R_HOST="${REDIS_HOST:-redis}"
    R_PORT="${REDIS_PORT:-6379}"
    echo "Waiting for Redis at ${R_HOST}:${R_PORT}..."
    while ! nc -z "$R_HOST" "$R_PORT"; do
        sleep 0.5
    done
    echo "Redis is ready!"
fi

# Run database migrations
echo "Applying database migrations..."
python manage.py migrate --noinput

# Collect static files
echo "Collecting static assets..."
python manage.py collectstatic --noinput --clear

# Ensure media directory structure exists
mkdir -p /app/redvox_gui/media/audio_cache
mkdir -p /app/redvox_gui/media/uploads
mkdir -p /app/redvox_gui/media/samples

echo "=== Initialization Complete. Executing Service Command: $@ ==="
exec "$@"
