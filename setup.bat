@echo off
:: No delayed expansion: this script has no need for it, and it would eat the
:: exclamation marks in the [ !! ] warning marker.
setlocal
cd /d "%~dp0"

:: VisionDiff setup. Everything is resolved from %~dp0 - the folder this file
:: sits in - so the repository can be cloned anywhere and this still works.
::
:: Note on style: this script uses goto rather than parenthesised if/else blocks
:: around text that contains a URL or a version note. A closing bracket inside
:: an expanded argument terminates the block early, which silently ran the
:: failure branch of a check that had actually passed.

echo.
echo   VisionDiff - Setup
echo   ==================================================
echo.

set "MISSING="

:: --- 1. Tools ---------------------------------------------------------------
:: Anything missing is installed with winget, so a machine with nothing on it
:: ends up able to run the app. Each one is re-checked afterwards; setup only
:: continues once the tool actually answers.

call :require uv   "uv     " "astral-sh.uv"      "https://docs.astral.sh/uv/getting-started/installation/"
call :require node "Node.js" "OpenJS.NodeJS.LTS" "https://nodejs.org - version 20 or newer"
call :require npm  "npm    " ""                  "ships with Node.js"
call :lmstudio
call :optional ffmpeg "ffmpeg " "Gyan.FFmpeg" "image normalisation will be unavailable"
call :gpu

if defined MISSING goto :tools_missing

:: --- 2. Config --------------------------------------------------------------
if exist ".env" goto :env_ready
copy /y ".env.example" ".env" >nul
echo.
echo   Created .env from .env.example
:env_ready

:: --- 3. Backend -------------------------------------------------------------
echo.
echo   Installing backend dependencies...
pushd backend
call uv sync --python 3.12
if errorlevel 1 goto :backend_failed

:: A venv can be present, and its python importable, while the .exe shims uv
:: writes for console scripts fail with "trampoline failed to canonicalize
:: script path". Whatever leaves them in that state, a plain `uv sync` then
:: considers the environment up to date and does not rewrite them; only
:: --reinstall does. start.bat runs uvicorn through one of those shims, so
:: prove it works here rather than letting the launcher find out.
call uv run uvicorn --version >nul 2>&1
if not errorlevel 1 goto :backend_env_ok
echo   Virtualenv scripts are broken - rebuilding...
call uv sync --python 3.12 --reinstall
if errorlevel 1 goto :backend_failed
call uv run uvicorn --version >nul 2>&1
if errorlevel 1 goto :venv_broken
:backend_env_ok

echo   Creating database schema...
call uv run python -m app.scripts.init_db
if errorlevel 1 goto :backend_failed

:: Deterministic from a fixed seed, so this is idempotent - an existing dataset
:: that still verifies is left alone.
echo   Generating bundled datasets...
call uv run python -m app.scripts.generate_datasets
if errorlevel 1 goto :backend_failed
popd

:: --- 4. Frontend ------------------------------------------------------------
echo.
echo   Installing frontend dependencies...
pushd frontend
call npm install --no-fund --no-audit
if errorlevel 1 goto :frontend_failed
:: start.bat runs the dev server through this shim, so check it is there.
if not exist "node_modules\.bin\vite.cmd" goto :frontend_incomplete
popd

echo.
echo   ==================================================
echo    Setup complete. Run start.bat to launch VisionDiff.
echo   ==================================================
echo.
exit /b 0


:: ===========================================================================
:: Failures
:: ===========================================================================

:tools_missing
echo.
echo   Cannot continue until the tools marked FAIL above are installed.
exit /b 1

:backend_failed
popd
echo.
echo   Backend setup failed - see the output above.
exit /b 1

:frontend_failed
popd
echo.
echo   Frontend install failed - see the output above.
exit /b 1

:frontend_incomplete
popd
echo.
echo   npm reported success but node_modules is missing the vite binary.
echo   Delete frontend\node_modules and run setup.bat again.
exit /b 1

:venv_broken
popd
echo.
echo   The backend virtualenv could not be repaired.
echo   Delete backend\.venv and run setup.bat again.
exit /b 1


:: ===========================================================================
:: Helpers
:: ===========================================================================

:require
:: %1 executable  %2 label  %3 winget id, blank if it has none  %4 manual install hint
where %~1 >nul 2>&1
if not errorlevel 1 goto :require_ok
if "%~3"=="" goto :require_failed
echo   [ .. ] %~2 not found - installing %~3 with winget
call :winget_install "%~3"
call :refresh_path
where %~1 >nul 2>&1
if not errorlevel 1 goto :require_ok
:require_failed
echo   [FAIL] %~2 not found
echo                   install: %~4
set "MISSING=1"
exit /b 0
:require_ok
echo   [ OK ] %~2
exit /b 0

:optional
:: Same, but a failure is a warning: the app runs without it.
where %~1 >nul 2>&1
if not errorlevel 1 goto :optional_ok
if "%~3"=="" goto :optional_absent
echo   [ .. ] %~2 not found - installing %~3 with winget
call :winget_install "%~3"
call :refresh_path
where %~1 >nul 2>&1
if not errorlevel 1 goto :optional_ok
:optional_absent
echo   [ !! ] %~2 not installed - %~4
exit /b 0
:optional_ok
echo   [ OK ] %~2
exit /b 0

:lmstudio
:: The backend talks to LM Studio through its CLI. The installer puts the
:: binary inside the app; `lms bootstrap` is what copies it to
:: %%USERPROFILE%%\.lmstudio\bin and onto PATH, so bootstrap is tried before
:: concluding anything is missing.
if exist "%USERPROFILE%\.lmstudio\bin\lms.exe" goto :lmstudio_ok
where lms >nul 2>&1
if not errorlevel 1 goto :lmstudio_ok

call :lms_bootstrap
if exist "%USERPROFILE%\.lmstudio\bin\lms.exe" goto :lmstudio_ok

echo   [ .. ] LM Studio not found - installing ElementLabs.LMStudio with winget
echo                   this is a large download and can take several minutes
call :winget_install "ElementLabs.LMStudio"
call :lms_bootstrap
call :refresh_path
if exist "%USERPROFILE%\.lmstudio\bin\lms.exe" goto :lmstudio_ok
where lms >nul 2>&1
if not errorlevel 1 goto :lmstudio_ok

echo   [FAIL] LM Studio not found - required to run any Comparison
echo                   install: https://lmstudio.ai/download - the "LM Studio"
echo                   download, not "Bionic" - then run 'lms bootstrap'
set "MISSING=1"
exit /b 0
:lmstudio_ok
echo   [ OK ] LM Studio
exit /b 0

:lms_bootstrap
:: Both install layouts winget can produce: per-user and machine-wide.
set "LMSAPP=%LOCALAPPDATA%\Programs\LM Studio\resources\app\.webpack\lms.exe"
if exist "%LMSAPP%" goto :lms_bootstrap_run
set "LMSAPP=%ProgramFiles%\LM Studio\resources\app\.webpack\lms.exe"
if exist "%LMSAPP%" goto :lms_bootstrap_run
exit /b 1
:lms_bootstrap_run
"%LMSAPP%" bootstrap -y >nul 2>&1
exit /b 0

:winget_install
where winget >nul 2>&1
if errorlevel 1 goto :winget_absent
:: --no-upgrade: setup installs what is missing. Bumping a toolchain the
:: machine already has is not this script's business.
winget install --id %~1 -e --source winget --no-upgrade --accept-package-agreements --accept-source-agreements --disable-interactivity
exit /b 0
:winget_absent
echo                   winget is not available, so this cannot be installed automatically
exit /b 1

:refresh_path
:: A winget install writes PATH in the registry, which an already-running shell
:: never sees. Re-read it so the tool is usable without reopening the window.
for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')"`) do set "PATH=%%P"
exit /b 0

:gpu
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >nul 2>&1
if errorlevel 1 goto :gpu_none
for /f "tokens=*" %%g in ('nvidia-smi --query-gpu^=name^,memory.total --format^=csv^,noheader') do echo   [ OK ] GPU      %%g
exit /b 0
:gpu_none
echo   [ !! ] GPU      no CUDA device detected - models will run on CPU, very slowly
exit /b 0
