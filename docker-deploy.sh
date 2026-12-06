#!/usr/bin/env bash
set -e

# Automatically switch working directory to this script's directory
cd "$(dirname "$0")"

echo "==============================================================================="
echo "       RedVox Next-Gen Web Application - Docker Deployment Engine"
echo "==============================================================================="

# Detect Docker Compose binary
if command -v docker &> /dev/null && docker compose version &> /dev/null; then
    COMPOSE_CMD="docker compose"
elif command -v docker-compose &> /dev/null; then
    COMPOSE_CMD="docker-compose"
else
    echo "[ERROR] Docker or Docker Compose is not installed."
    exit 1
fi

# Ensure .env file exists
if [ ! -f .env ]; then
    echo "[INFO] Creating .env file from .env.docker.example..."
    cp .env.docker.example .env
fi

echo "[INFO] Building and starting cluster in background..."
$COMPOSE_CMD up --build -d

echo ""
echo "==============================================================================="
echo "[SUCCESS] RedVox Next-Gen Web Application Cluster is running!"
echo ""
echo "  - Web Application & Audio Player:  http://localhost"
echo "  - Next-Gen Audio Suite:            http://localhost/nextgen/"
echo "  - Vue 3 Vite SPA Viewer:          http://localhost/nextgen/spa/"
echo "  - API Audio Catalog:               http://localhost/api/audio/catalog/"
echo ""
echo "Cluster management commands:"
echo "  - Live logs:        $COMPOSE_CMD logs -f"
echo "  - Stop cluster:     $COMPOSE_CMD down"
echo "  - Status check:     $COMPOSE_CMD ps"
echo "==============================================================================="
