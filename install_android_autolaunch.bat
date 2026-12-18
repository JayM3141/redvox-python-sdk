@echo off
setlocal
title Install RedVox Android Auto-Launch on Plug-In
cd /d "%~dp0"

set "PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYW%" set "PYW=%~dp0.venv\Scripts\python.exe"
if not exist "%PYW%" (
    for /f "delims=" %%I in ('where pythonw 2^>nul') do set "PYW=%%I"
)
if not exist "%PYW%" (
    for /f "delims=" %%I in ('where python 2^>nul') do set "PYW=%%I"
)
if not exist "%PYW%" (
    echo [ERROR] Python 3 not found. Run launch_redvox_gui.bat once first to create .venv.
    pause
    exit /b 1
)

set "SCRIPT=%~dp0scripts\redvox_autolaunch_watcher.py"
set "VBS=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\RedVoxAndroidAutoLaunch.vbs"

> "%VBS%" echo Set WshShell = CreateObject("WScript.Shell")
>> "%VBS%" echo WshShell.Run """%PYW%"" ""%SCRIPT%"" --mode auto --open-browser", 0, False

echo [OK] Installed silent Windows Startup watcher:
echo      %VBS%
echo [INFO] Starting watcher in background now...
wscript.exe "%VBS%"
echo.
echo Plugging in any Android phone WITH RedVox installed will now automatically
echo start ADB, launch RedVox (if not already running), and extract new .rdvxm files.
echo Phones WITHOUT RedVox are ignored.
echo.
echo To remove later, run uninstall_android_autolaunch.bat.
pause
