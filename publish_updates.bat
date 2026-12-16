@echo off
setlocal enabledelayedexpansion
title RedVox Platform - Verify, Commit & Push to GitHub / Docker Hub / Streamlit

REM ============================================================================
REM One-Click Local Verification & Multi-Platform Publish Script
REM   1. Checks Django config, migrations, and runs the full viewer test suite
REM   2. Commits & pushes to GitHub (master), automatically triggering:
REM      - GitHub Actions multi-arch Docker build -> GHCR + Docker Hub
REM      - Streamlit Community Cloud auto-redeploy (streamlit_app.py)
REM   3. Opens GitHub Actions so you can watch Docker Hub publish complete
REM ============================================================================

set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
set "GUI_DIR=%PROJECT_DIR%\redvox_gui"
set "PYTHON_EXE=%PROJECT_DIR%\.venv\Scripts\python.exe"

echo ============================================================================
echo   RedVox Platform - Full Verification ^& Multi-Platform Publish
echo ============================================================================

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found at %PYTHON_EXE%. Run launch_redvox_gui.bat first.
    pause
    exit /b 1
)

cd /d "%GUI_DIR%"
echo [1/5] Running Django system check...
"%PYTHON_EXE%" manage.py check
if errorlevel 1 (
    echo [ERROR] Django check failed.
    pause
    exit /b 1
)

echo [2/5] Checking database migrations...
"%PYTHON_EXE%" manage.py makemigrations --check --dry-run
if errorlevel 1 (
    echo [WARN] Pending model migration detected; creating migration automatically...
    "%PYTHON_EXE%" manage.py makemigrations
)
"%PYTHON_EXE%" manage.py migrate --noinput
if errorlevel 1 (
    echo [ERROR] Migration failed.
    pause
    exit /b 1
)

echo [3/5] Running complete Django test suite (all viewer tests)...
"%PYTHON_EXE%" manage.py test viewer --verbosity=2
if errorlevel 1 (
    echo [ERROR] One or more tests failed. Fix errors before pushing.
    pause
    exit /b 1
)

cd /d "%PROJECT_DIR%"
echo [4/5] Staging and committing updates to git...
git status --short
git add -A
git diff --cached --quiet
if %ERRORLEVEL% equ 0 (
    echo [INFO] Working tree already clean; pushing any unpushed commits...
) else (
    git commit -m "Update RedVox platform: 3D Device Orientation phone model, ENF 50/60Hz forensics, interactive Signal Analysis Studio, RedVox-Extensibility DSP Enhancer, persistent profile/auth, AI PDF reports, multi-language Swagger, Streamlit & .bat launchers"
)

echo [5/5] Pushing to GitHub origin/master (triggers GHCR + Docker Hub + Streamlit Cloud)...
git -c http.sslBackend=openssl -c http.version=HTTP/1.1 push origin master
if errorlevel 1 (
    echo [ERROR] git push failed. Verify network / credentials and retry.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo   [SUCCESS] Pushed to GitHub!
echo   - GitHub Actions (Docker Hub + GHCR): https://github.com/JayM3141/redvox-python-sdk/actions
echo   - Docker Hub:                         https://hub.docker.com/r/jaymcarthur510/redvox-python-sdk
echo   - Streamlit Cloud:                    https://share.streamlit.io/user/jaym3141
echo   - Railway (redeploy once CI finishes): https://redvox-python-sdk-production.up.railway.app/
echo ============================================================================
start "" "https://github.com/JayM3141/redvox-python-sdk/actions"
pause
