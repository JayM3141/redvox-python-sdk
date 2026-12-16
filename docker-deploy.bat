@echo off
setlocal enabledelayedexpansion

:: Automatically switch working directory to this script's directory
cd /d "%~dp0"

echo ===============================================================================
echo        RedVox Next-Gen Web Application - Docker Deployment Engine
echo ===============================================================================

:: Check Docker installation
where docker >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Docker CLI was not found in PATH. Please install Docker Desktop and start it.
    pause
    exit /b 1
)

:: Check if Docker daemon engine is running; if not, launch Docker Desktop
docker info >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [NOTICE] Docker daemon engine is not responding.
    if exist "C:\Program Files\Docker\Docker\Docker Desktop.exe" (
        echo [INFO] Launching Docker Desktop in the background...
        start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe"
        echo [INFO] Waiting for Docker daemon engine to initialize...
        set /a WAITED=0
        :WAIT_DOCKER
        timeout /t 4 /nobreak >nul
        set /a WAITED+=4
        docker info >nul 2>nul
        if !ERRORLEVEL! equ 0 (
            echo [SUCCESS] Docker Desktop engine is now active and ready!
            goto DOCKER_READY
        )
        if !WAITED! geq 90 (
            echo.
            echo [TIMEOUT] Docker Desktop is taking longer than expected to initialize.
            echo Please verify Docker Desktop in your system tray, then press any key to retry.
            pause
            docker info >nul 2>nul
            if !ERRORLEVEL! equ 0 goto DOCKER_READY
            exit /b 1
        )
        echo   ... waiting for Docker engine (!WAITED!s elapsed)
        goto WAIT_DOCKER
    ) else (
        echo.
        echo [ERROR] Docker Desktop is not running.
        echo Please open Docker Desktop from your Start Menu, wait until it starts, and re-run.
        pause
        exit /b 1
    )
)
:DOCKER_READY

:: Check docker compose plugin (v2) or legacy docker-compose (v1)
docker compose version >nul 2>nul
if %ERRORLEVEL% equ 0 (
    set "COMPOSE_CMD=docker compose"
) else (
    where docker-compose >nul 2>nul
    if %ERRORLEVEL% equ 0 (
        set "COMPOSE_CMD=docker-compose"
    ) else (
        echo [ERROR] Neither 'docker compose' nor 'docker-compose' was found.
        pause
        exit /b 1
    )
)

:: Prepare .env file if missing
if not exist .env (
    echo [INFO] No .env file detected. Copying from .env.docker.example...
    copy .env.docker.example .env >nul
)

echo [INFO] Building and launching RedVox Next-Gen cluster...
echo [INFO] Stack: Nginx Reverse Proxy + Gunicorn/Django + Celery + Redis + PostgreSQL
echo.

%COMPOSE_CMD% up --build -d

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Failed to start Docker Compose cluster. Check the logs above.
    pause
    exit /b 1
)

echo.
echo ===============================================================================
echo [SUCCESS] RedVox Next-Gen Web Application is running!
echo.
echo   - Main Dashboard:                  http://localhost:8080/
echo   - 2D/3D Signal Analysis, Pose^&ENF: http://localhost:8080/analysis/
echo   - Standalone Audio Enhancer (DSP): http://localhost:8080/audio-enhancer/
echo   - Next-Gen Audio ^& Array Suite:    http://localhost:8080/nextgen/
echo   - Passive Auto-Ingest:             http://localhost:8080/passive-ingest/
echo   - Selective Studio, RedPandas/PDF: http://localhost:8080/selective-studio/
echo   - ML, Voice, Plugins ^& Quantum:    http://localhost:8080/ml-studio/
echo   - 3D Vector-Tile Map ^& GIS:        http://localhost:8080/map/
echo   - Cloud Connect ^& Multi-Lang SDK:  http://localhost:8080/cloud/
echo   - Vue 3 Vite SPA Viewer:           http://localhost:8080/nextgen/spa/
echo   - OpenAPI / Swagger Docs:          http://localhost:8080/swagger/
echo   - API Audio Catalog:               http://localhost:8080/api/audio/catalog/
echo.
echo Useful management commands:
echo   - View live logs:     %COMPOSE_CMD% logs -f
echo   - Stop cluster:       %COMPOSE_CMD% down
echo   - Enable GPU ML:      %COMPOSE_CMD% --profile gpu-ml up -d
echo ===============================================================================
start "" "http://localhost:8080/"
pause
