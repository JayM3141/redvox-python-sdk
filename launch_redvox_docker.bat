@echo off
setlocal enabledelayedexpansion
title RedVox Standalone Docker - One-Click Launcher

REM ============================================================================
REM RedVox Next-Gen Unified Platform - One-Click Standalone Docker Launcher
REM Double-click to start Docker Desktop (if needed), launch the single-container
REM unified RedVox app (SQLite + WhiteNoise + ONNX INT8 ML + Passive Ingest),
REM wait for health check, and open http://localhost:8000 in your browser.
REM ============================================================================

cd /d "%~dp0"

echo ============================================================================
echo   RedVox Standalone Single-Container Docker Launcher (One-Click)
echo ============================================================================

where docker >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Docker CLI not found in PATH. Install Docker Desktop or use launch_redvox_gui.bat.
    pause
    exit /b 1
)

docker info >nul 2>nul
if %ERRORLEVEL% neq 0 (
    if exist "C:\Program Files\Docker\Docker\Docker Desktop.exe" (
        echo [INFO] Starting Docker Desktop in background...
        start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe"
        set /a WAITED=0
        :WAIT_DOCKER
        timeout /t 4 /nobreak >nul
        set /a WAITED+=4
        docker info >nul 2>nul
        if !ERRORLEVEL! equ 0 goto DOCKER_OK
        if !WAITED! geq 90 (
            echo [TIMEOUT] Waiting for Docker Desktop. Verify it is running and press a key.
            pause
            docker info >nul 2>nul
            if !ERRORLEVEL! equ 0 goto DOCKER_OK
            exit /b 1
        )
        echo   ... waiting for Docker engine (!WAITED!s)
        goto WAIT_DOCKER
    ) else (
        echo [ERROR] Docker Desktop is not running. Start Docker Desktop and try again.
        pause
        exit /b 1
    )
)
:DOCKER_OK

docker compose version >nul 2>nul
if %ERRORLEVEL% equ 0 (
    set "COMPOSE_CMD=docker compose"
) else (
    where docker-compose >nul 2>nul
    if %ERRORLEVEL% equ 0 (
        set "COMPOSE_CMD=docker-compose"
    ) else (
        echo [ERROR] Docker Compose plugin not found.
        pause
        exit /b 1
    )
)

echo [INFO] Pulling latest pre-built image from GHCR (or Docker Hub / local Dockerfile fallback)...
%COMPOSE_CMD% -f docker-compose.standalone.yml pull
if %ERRORLEVEL% neq 0 (
    echo [WARN] GHCR pull unavailable; trying Docker Hub jaymcarthur510/redvox-python-sdk:latest...
    docker pull jaymcarthur510/redvox-python-sdk:latest
    if !ERRORLEVEL! equ 0 (
        set "REDVOX_IMAGE=jaymcarthur510/redvox-python-sdk:latest"
    ) else (
        echo [WARN] Remote pulls unavailable; building unified image locally from Dockerfile...
        docker build -t ghcr.io/jaym3141/redvox-python-sdk:latest .
        if !ERRORLEVEL! neq 0 (
            echo [ERROR] Local Docker build failed.
            pause
            exit /b 1
        )
    )
)

echo [INFO] Starting unified standalone RedVox container on http://localhost:8000 ...
%COMPOSE_CMD% -f docker-compose.standalone.yml up -d
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to start standalone container.
    pause
    exit /b 1
)

echo [INFO] Waiting for container HTTP health check...
set /a TRIES=0
:WAIT_HTTP
timeout /t 2 /nobreak >nul
set /a TRIES+=1
curl -fsS http://127.0.0.1:8000/api/info/ >nul 2>nul
if %ERRORLEVEL% equ 0 goto LIVE
if !TRIES! lss 30 goto WAIT_HTTP

:LIVE
echo.
echo ============================================================================
echo   [SUCCESS] RedVox Standalone Container is LIVE!
echo.
echo   - Main Dashboard:                  http://localhost:8000/
echo   - 2D/3D Signal Analysis, Pose^&ENF: http://localhost:8000/analysis/
echo   - Standalone Audio Enhancer (DSP): http://localhost:8000/audio-enhancer/
echo   - Audio ^& Multi-Device Sync:       http://localhost:8000/nextgen/
echo   - Passive Auto-Ingest Master Log:  http://localhost:8000/passive-ingest/
echo   - USB / Phone Sync (Android^&iOS): http://localhost:8000/devices/
echo   - Colour-Coded Data Calendar:      http://localhost:8000/calendar/
echo   - Selective, RedPandas ^& AI PDF:   http://localhost:8000/selective-studio/
echo   - ML, Voice, Plugins ^& Qiskit:     http://localhost:8000/ml-studio/
echo   - 3D Vector-Tile Map ^& GIS:        http://localhost:8000/map/
echo   - Cloud Connect ^& Multi-Lang SDK:  http://localhost:8000/cloud/
echo   - OpenAPI / Swagger Docs:          http://localhost:8000/swagger/
echo.
echo   Stop container:  %COMPOSE_CMD% -f docker-compose.standalone.yml down
echo   View logs:       %COMPOSE_CMD% -f docker-compose.standalone.yml logs -f
echo ============================================================================
start "" "http://localhost:8000/"
pause
