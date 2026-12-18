@echo off
setlocal
title Uninstall RedVox Android Auto-Launch

set "VBS=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\RedVoxAndroidAutoLaunch.vbs"
if exist "%VBS%" (
    del /f /q "%VBS%"
    echo [OK] Removed Startup entry: %VBS%
) else (
    echo [INFO] No Startup entry found.
)

set "PIDFILE=%USERPROFILE%\.redvox_autolaunch.pid"
if exist "%PIDFILE%" (
    set /p WPID=<"%PIDFILE%"
    if not "%WPID%"=="" (
        taskkill /PID %WPID% /F >nul 2>nul
        echo [OK] Stopped background watcher (PID %WPID%).
    )
    del /f /q "%PIDFILE%" >nul 2>nul
)

echo Done.
pause
