@echo off
setlocal enabledelayedexpansion
title RedVox Streamlit Frontend - One-Click Local Launcher

REM ============================================================================
REM RedVox Next-Gen Streamlit Frontend (Audio, 3D Phone Pose, ENF & Railway Sync)
REM Double-click to launch streamlit_app.py locally in your browser.
REM ============================================================================

set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
set "PYTHON_EXE=%PROJECT_DIR%\.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo [INFO] Creating local .venv for RedVox Streamlit...
    python -m venv "%PROJECT_DIR%\.venv"
    if errorlevel 1 (
        echo [ERROR] Python 3.11+ not found on PATH.
        pause
        exit /b 1
    )
)

"%PYTHON_EXE%" -c "import streamlit, plotly, matplotlib, redvox" 2>nul
if errorlevel 1 (
    echo [INFO] Installing Streamlit + Plotly + RedVox SDK dependencies...
    "%PYTHON_EXE%" -m pip install --upgrade pip
    "%PYTHON_EXE%" -m pip install -r "%PROJECT_DIR%\requirements.txt"
)

echo [INFO] Launching RedVox Streamlit Frontend on http://localhost:8501 ...
cd /d "%PROJECT_DIR%"
"%PYTHON_EXE%" -m streamlit run streamlit_app.py --server.port 8501
pause
