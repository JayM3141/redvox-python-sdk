@echo off
setlocal enabledelayedexpansion
title RedVox Next-Gen Platform - One-Click Local Launcher

REM ============================================================================
REM RedVox Next-Gen Web Platform - Portable One-Click Local Windows Launcher
REM Double-click to automatically prepare directories, apply DB migrations,
REM launch the Django + ONNX ML + Passive Ingest server, and open your browser.
REM ============================================================================

set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
set "GUI_DIR=%PROJECT_DIR%\redvox_gui"

echo ============================================================================
echo   RedVox Next-Gen Acoustic, Sensor Array, ML, Voice ^& Quantum Platform
echo ============================================================================
echo   Workspace: %PROJECT_DIR%
echo.

if not exist "%GUI_DIR%\manage.py" (
    echo [ERROR] Could not locate redvox_gui\manage.py inside %PROJECT_DIR%
    pause
    exit /b 1
)

REM 1. Locate or bootstrap local virtual environment (.venv)
set "PYTHON_EXE=%PROJECT_DIR%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [INFO] No .venv found. Creating virtual environment and installing dependencies...
    where python >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Python 3.11+ was not found on PATH. Install Python or use launch_redvox_docker.bat.
        pause
        exit /b 1
    )
    python -m venv "%PROJECT_DIR%\.venv"
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv virtual environment.
        pause
        exit /b 1
    )
    "%PYTHON_EXE%" -m pip install --upgrade pip
    "%PYTHON_EXE%" -m pip install -e "%PROJECT_DIR%[ml-onnx]" "django>=5.1,<6.2" "djangorestframework>=3.15" "drf-yasg>=1.21.7" "whitenoise>=6.7" "matplotlib>=3.8" "seaborn>=0.13" "openpyxl>=3.1.2" "lightgbm>=4.5"
)

REM Verify core runtime imports cleanly (auto-install missing core packages if needed)
"%PYTHON_EXE%" -c "import django, lz4, onnxruntime, sklearn" 2>nul
if errorlevel 1 (
    echo [INFO] Installing/updating required RedVox Django + ONNX ML dependencies...
    "%PYTHON_EXE%" -m pip install -e "%PROJECT_DIR%[ml-onnx]" "django>=5.1,<6.2" "djangorestframework>=3.15" "drf-yasg>=1.21.7" "whitenoise>=6.7" "matplotlib>=3.8" "seaborn>=0.13" "openpyxl>=3.1.2" "lightgbm>=4.5"
)

REM 2. Ensure full media & ML directory structure exists
for %%D in (
    "%GUI_DIR%\sessions"
    "%GUI_DIR%\media"
    "%GUI_DIR%\media\audio_cache"
    "%GUI_DIR%\media\uploads"
    "%GUI_DIR%\media\samples"
    "%GUI_DIR%\media\cloud"
    "%GUI_DIR%\media\data_windows"
    "%GUI_DIR%\media\passive_ingest"
    "%GUI_DIR%\media\inbox"
    "%GUI_DIR%\media\usb_devices"
    "%GUI_DIR%\media\ml_models"
    "%GUI_DIR%\media\enhanced_audio"
    "%GUI_DIR%\media\analysis_sessions"
    "%GUI_DIR%\media\generated"
) do (
    if not exist "%%~D" mkdir "%%~D"
)

REM Seed bundled RedVox sample packets on first run if samples directory is empty
dir /b "%GUI_DIR%\media\samples\*.rdvx*" >nul 2>nul
if errorlevel 1 (
    if exist "%PROJECT_DIR%\redvox\tests\test_data" (
        echo [INFO] Seeding initial RedVox sample packets into media\samples...
        xcopy /Y /Q "%PROJECT_DIR%\redvox\tests\test_data\*.rdvxm" "%GUI_DIR%\media\samples\" >nul 2>nul
        xcopy /Y /Q "%PROJECT_DIR%\redvox\tests\test_data\*.rdvxz" "%GUI_DIR%\media\samples\" >nul 2>nul
    )
)

REM 3. Configure runtime environment & apply latest Django database migrations
set "PYTHONPATH=%PROJECT_DIR%;%GUI_DIR%"
set "DJANGO_DEBUG=True"
set "DEBUG=1"
set "PYTHONUNBUFFERED=1"
set "REDVOX_PASSIVE_INGEST_ENABLED=1"
set "REDVOX_DEVICE_SYNC_ENABLED=1"
set "REDVOX_ML_MAX_RAM_MB=512"

cd /d "%GUI_DIR%"
echo [INFO] Checking and applying database migrations...
"%PYTHON_EXE%" manage.py migrate --noinput
if errorlevel 1 (
    echo [WARN] Database migration reported a warning. Continuing startup...
)

REM 4. Launch Django web server in a dedicated console window
echo [INFO] Launching RedVox Django server on http://127.0.0.1:8000 ...
start "RedVox Next-Gen Server (http://127.0.0.1:8000)" cmd /k "set PYTHONPATH=%PROJECT_DIR%;%GUI_DIR%&& set DEBUG=1&& set PYTHONUNBUFFERED=1&& set REDVOX_PASSIVE_INGEST_ENABLED=1&& set REDVOX_DEVICE_SYNC_ENABLED=1&& cd /d ""%GUI_DIR%"" && ""%PYTHON_EXE%"" manage.py runserver 127.0.0.1:8000"

REM 5. Wait cleanly until /api/info/ responds HTTP 200 (up to 30 seconds)
echo [INFO] Waiting for RedVox server to become ready...
set /a TRIES=0
:WAIT_LOOP
timeout /t 1 /nobreak >nul
set /a TRIES+=1
"%PYTHON_EXE%" -c "import urllib.request; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); op.open('http://127.0.0.1:8000/api/info/', timeout=2)" >nul 2>nul
if %ERRORLEVEL% equ 0 goto SERVER_READY
if !TRIES! lss 30 goto WAIT_LOOP

:SERVER_READY
echo.
echo ============================================================================
echo   [READY] RedVox Next-Gen Platform is LIVE!
echo.
echo   - Main Dashboard:                  http://127.0.0.1:8000/
echo   - 2D/3D Signal Analysis, Pose^&ENF: http://127.0.0.1:8000/analysis/
echo   - Standalone Audio Enhancer (DSP): http://127.0.0.1:8000/audio-enhancer/
echo   - Audio ^& Multi-Device Sync:       http://127.0.0.1:8000/nextgen/
echo   - Passive Auto-Ingest Master Log:  http://127.0.0.1:8000/passive-ingest/
echo   - USB / Phone Sync (Android^&iOS): http://127.0.0.1:8000/devices/
echo   - Colour-Coded Data Calendar:      http://127.0.0.1:8000/calendar/
echo   - Selective, RedPandas ^& AI PDF:   http://127.0.0.1:8000/selective-studio/
echo   - ML, Voice, Plugins ^& Qiskit:     http://127.0.0.1:8000/ml-studio/
echo   - 3D Vector-Tile Map ^& GIS:        http://127.0.0.1:8000/map/
echo   - Cloud Connect ^& Multi-Lang SDK:  http://127.0.0.1:8000/cloud/
echo   - OpenAPI / Swagger Docs:          http://127.0.0.1:8000/swagger/
echo ============================================================================
echo.
start "" "http://127.0.0.1:8000/"
echo Press any key to close this launcher window (the server keeps running in its window).
pause >nul
