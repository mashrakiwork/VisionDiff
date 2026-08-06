@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo.
echo   VisionDiff - Setup
echo   ==================================================
echo.

set "MISSING="

:: --- required tools ---------------------------------------------------------
call :check "uv"   "uv     " "https://docs.astral.sh/uv/getting-started/installation/"
call :check "node" "Node.js" "https://nodejs.org  (version 20 or newer)"
call :check "npm"  "npm    " "ships with Node.js"

:: --- optional, but the app is degraded without them -------------------------
where ffmpeg >nul 2>&1
if errorlevel 1 (
  echo   [ !! ] ffmpeg   not found - image normalisation will be unavailable
  echo                   install: winget install Gyan.FFmpeg
) else (
  echo   [ OK ] ffmpeg
)

if exist "%USERPROFILE%\.lmstudio\bin\lms.exe" (
  echo   [ OK ] LM Studio
) else (
  where lms >nul 2>&1
  if errorlevel 1 (
    echo   [ !! ] LM Studio  not found - required to run any Comparison
    echo                   install: https://lmstudio.ai/download - the "LM Studio"
    echo                   download, not "Bionic" - then run 'lms bootstrap'
  ) else (
    echo   [ OK ] LM Studio
  )
)

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >nul 2>&1
if errorlevel 1 (
  echo   [ !! ] GPU      no CUDA device detected - models will run on CPU, very slowly
) else (
  for /f "tokens=*" %%g in ('nvidia-smi --query-gpu^=name^,memory.total --format^=csv^,noheader') do (
    echo   [ OK ] GPU      %%g
  )
)

if defined MISSING (
  echo.
  echo   Cannot continue until the tools marked FAIL above are installed.
  exit /b 1
)

:: --- config -----------------------------------------------------------------
if not exist ".env" (
  copy /y ".env.example" ".env" >nul
  echo.
  echo   Created .env from .env.example
)

:: --- backend ----------------------------------------------------------------
echo.
echo   Installing backend dependencies...
pushd backend
call uv sync --python 3.12
if errorlevel 1 (
  popd
  echo   Backend install failed.
  exit /b 1
)

echo   Creating database schema...
call uv run python -m app.scripts.init_db
if errorlevel 1 (
  popd
  echo   Database initialisation failed.
  exit /b 1
)

:: Deterministic from a fixed seed, so this is idempotent - an existing dataset
:: that still verifies is left alone.
echo   Generating bundled datasets...
call uv run python -m app.scripts.generate_datasets
if errorlevel 1 (
  popd
  echo   Dataset generation failed.
  exit /b 1
)
popd

:: --- frontend ---------------------------------------------------------------
echo.
echo   Installing frontend dependencies...
pushd frontend
call npm install --no-fund --no-audit
if errorlevel 1 (
  popd
  echo   Frontend install failed.
  exit /b 1
)
popd

echo.
echo   ==================================================
echo    Setup complete. Run start.bat to launch VisionDiff.
echo   ==================================================
echo.
exit /b 0

:: ---------------------------------------------------------------------------
:check
where %~1 >nul 2>&1
if errorlevel 1 (
  echo   [FAIL] %~2 not found
  echo                   install: %~3
  set "MISSING=1"
) else (
  echo   [ OK ] %~2
)
exit /b 0
