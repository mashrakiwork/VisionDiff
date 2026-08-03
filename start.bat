@echo off
cd /d "%~dp0"

echo.
echo   VisionDiff - starting
echo   ==================================================

:: The LM Studio server is idempotent to start, so this is safe to run every time.
if exist "%USERPROFILE%\.lmstudio\bin\lms.exe" (
  echo   Starting LM Studio server...
  "%USERPROFILE%\.lmstudio\bin\lms.exe" server start >nul 2>&1
) else (
  where lms >nul 2>&1
  if not errorlevel 1 (
    echo   Starting LM Studio server...
    lms server start >nul 2>&1
  ) else (
    echo   [ !! ] LM Studio CLI not found - start the LM Studio app manually.
  )
)

if not exist "backend\.venv" (
  echo.
  echo   Backend dependencies are not installed. Run setup.bat first.
  exit /b 1
)
if not exist "frontend\node_modules" (
  echo.
  echo   Frontend dependencies are not installed. Run setup.bat first.
  exit /b 1
)

echo   Starting backend  on http://127.0.0.1:8000
start "VisionDiff backend" cmd /k "cd /d "%~dp0backend" && uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload"

echo   Starting frontend on http://localhost:5173
start "VisionDiff frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev"

:: Give Vite a moment to bind the port before the browser races it.
timeout /t 4 /nobreak >nul
start "" "http://localhost:5173"

echo   ==================================================
echo    VisionDiff is running. Close the two spawned
echo    windows, or run stop.bat, to shut it down.
echo   ==================================================
echo.
