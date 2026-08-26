@echo off
cd /d "%~dp0"

echo.
echo   VisionDiff - starting
echo   ==================================================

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

powershell -NoProfile -ExecutionPolicy Bypass -Command "$busy = 0; foreach ($port in 8000, 5173) { $conn = @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)[0]; if ($conn) { $owner = Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue; Write-Host ('   [ !! ] port ' + $port + ' is already in use by PID ' + $conn.OwningProcess); if ($owner) { Write-Host ('          ' + $owner.Path) }; $busy = 1 } }; exit $busy"
if errorlevel 1 (
  echo.
  echo   Close whatever holds the port, then start again.
  exit /b 1
)

echo   Starting backend  on http://127.0.0.1:8000
:: /d sets the new window's working directory, so the command itself stays a
:: plain relative one. The nested-quote form this replaces broke on any path
:: containing a bracket or an ampersand.
start "VisionDiff backend" /d "%~dp0backend" cmd /k "uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload"

echo   Starting frontend on http://localhost:5173
start "VisionDiff frontend" /d "%~dp0frontend" cmd /k "npm run dev"

powershell -NoProfile -Command "Start-Sleep -Seconds 4"
start "" "http://localhost:5173"

echo   ==================================================
echo    VisionDiff is running. Close the two spawned
echo    windows, or run stop.bat, to shut it down.
echo   ==================================================
echo.
