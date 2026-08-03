@echo off
cd /d "%~dp0"

echo.
echo   VisionDiff - stopping
echo   ==================================================

:: Unload any resident Model first. A stopped backend cannot do this for itself,
:: and a model left loaded holds GPU memory until LM Studio's TTL expires.
echo   Unloading models...
curl -s -X POST http://127.0.0.1:8000/api/v1/models/unload-all >nul 2>&1

echo   Closing VisionDiff windows...
taskkill /fi "WINDOWTITLE eq VisionDiff backend*" /t /f >nul 2>&1
taskkill /fi "WINDOWTITLE eq VisionDiff frontend*" /t /f >nul 2>&1

echo   Done.
echo.
