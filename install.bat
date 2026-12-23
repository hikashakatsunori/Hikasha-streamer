@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Hikasha AI - Installer
cd /d "%~dp0"

echo ============================================================
echo  Hikasha AI - one-time installer (backend + models + frontend)
echo ============================================================
echo.

where powershell >nul 2>nul
if errorlevel 1 goto :no_powershell
where node >nul 2>nul
if errorlevel 1 goto :no_node
where npm >nul 2>nul
if errorlevel 1 goto :no_node

if "%HIKASHA_HOME%"=="" set "HIKASHA_HOME=%USERPROFILE%\HikashaAI"
echo Runtime home: %HIKASHA_HOME%
if not exist "%HIKASHA_HOME%" mkdir "%HIKASHA_HOME%" >nul 2>nul

rem --- Make sure uv is available (setup.ps1 uses it for the Python venv) ---
where uv >nul 2>nul
if errorlevel 1 if exist "%USERPROFILE%\.local\bin\uv.exe" set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
  echo [uv] not found - installing uv ^(official installer^)...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  if exist "%USERPROFILE%\.local\bin\uv.exe" set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
where uv >nul 2>nul
if errorlevel 1 (
  echo ERROR: uv is not available. Install it from https://docs.astral.sh/uv/ then re-run install.bat.
  goto :fail
)

echo.
echo [1/3] Backend: Python environment, llama.cpp server, exact models...
echo       (idempotent: existing venv/models are reused; first run downloads ~7 GB)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" -RuntimeHome "%HIKASHA_HOME%" %*
if errorlevel 1 goto :fail

echo.
echo [2/3] Frontend: installing Electron/Live2D dependencies...
pushd "%~dp0hikasha-frontend"
call npm.cmd ci --no-audit --no-fund
if errorlevel 1 (
  popd
  goto :fail
)
rem npm can restrict package lifecycle scripts (electron's postinstall downloads
rem the runtime). Make sure the Electron binary is actually present.
if not exist "node_modules\electron\dist\electron.exe" (
  echo       Electron runtime not downloaded by npm - fetching it now...
  node "node_modules\electron\install.js"
  if errorlevel 1 (
    popd
    goto :fail
  )
)
if not exist "node_modules\electron\dist\electron.exe" (
  echo ERROR: Electron runtime is still missing after install.js.
  popd
  goto :fail
)

echo.
echo [3/3] Frontend: building renderer...
call npm.cmd run build
if errorlevel 1 (
  popd
  goto :fail
)
popd

echo.
echo ============================================================
echo  Installation complete.
echo  Start everything with:  %~dp0start.bat
echo ============================================================
if /i "%NOPAUSE%"=="1" exit /b 0
pause
exit /b 0

:no_powershell
echo ERROR: Windows PowerShell was not found on PATH.
goto :fail

:no_node
echo ERROR: Node.js 22.12+ ^(with npm^) is required.
echo        Install it from https://nodejs.org and re-run install.bat.
goto :fail

:fail
echo.
echo Installation failed. See the messages above.
if /i "%NOPAUSE%"=="1" exit /b 1
pause
exit /b 1
