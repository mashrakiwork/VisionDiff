@echo off
cd /d "%~dp0"

echo.
echo   VisionDiff - stopping
echo   ==================================================

echo   Unloading models...
curl -s -X POST http://127.0.0.1:8000/api/v1/models/unload-all >nul 2>&1

echo   Closing VisionDiff windows...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop.ps1"

echo   ==================================================
echo.
