@echo off
cd /d "%~dp0"

echo.
echo   VisionDiff - stopping
echo   ==================================================

:: Unload any resident Model first. A stopped backend cannot do this for itself,
:: and a model left loaded holds GPU memory until LM Studio's TTL expires.
echo   Unloading models...
curl -s -X POST http://127.0.0.1:8000/api/v1/models/unload-all >nul 2>&1

:: Matching by window title does not work here - see the comment in stop.ps1.
echo   Closing VisionDiff windows...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop.ps1"

echo   ==================================================
echo.
