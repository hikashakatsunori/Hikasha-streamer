@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Hikasha AI - Start
cd /d "%~dp0"

if "%HIKASHA_HOME%"=="" set "HIKASHA_HOME=%USERPROFILE%\HikashaAI"
if "%HIKASHA_PORT%"=="" set "HIKASHA_PORT=8765"

if not exist "%HIKASHA_HOME%\venv\Scripts\python.exe" goto :need_install
if not exist "%~dp0hikasha-frontend\node_modules\electron\dist\electron.exe" goto :need_install
goto :deps_ready

:need_install
echo Dependencies are missing or incomplete - running the installer first...
echo.
call "%~dp0install.bat"
if errorlevel 1 (
  echo ERROR: installation did not complete. Fix the messages above and run start.bat again.
  if /i not "%NOPAUSE%"=="1" pause
  exit /b 1
)
if not exist "%HIKASHA_HOME%\venv\Scripts\python.exe" (
  echo ERROR: backend is still not installed at %HIKASHA_HOME%.
  if /i not "%NOPAUSE%"=="1" pause
  exit /b 1
)
if not exist "%~dp0hikasha-frontend\node_modules\electron\dist\electron.exe" (
  echo ERROR: frontend dependencies are still missing.
  if /i not "%NOPAUSE%"=="1" pause
  exit /b 1
)

:deps_ready

rem --- Backend: reuse a healthy instance so models are never loaded twice ---
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:%HIKASHA_PORT%/health' -TimeoutSec 2; $h = $r.Content | ConvertFrom-Json; if ($h.ready) { exit 0 } else { exit 2 } } catch { $code = 0; try { $code = [int]$_.Exception.Response.StatusCode } catch {}; if ($code -eq 503) { exit 2 } else { exit 1 } }"
set "BE_STATE=%ERRORLEVEL%"
if "%BE_STATE%"=="0" goto :backend_reuse
if "%BE_STATE%"=="2" goto :backend_wait

echo [1/3] Starting Hikasha backend ^(loads all models once, ~30-90 s^)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_backend.ps1" -RuntimeHome "%HIKASHA_HOME%" -Port %HIKASHA_PORT% -TimeoutSeconds 240
if errorlevel 1 (
  echo ERROR: backend failed to start. Check logs in %HIKASHA_HOME%\logs
  if /i not "%NOPAUSE%"=="1" pause
  exit /b 1
)
goto :backend_ready

:backend_wait
echo [1/3] Backend is running and still loading models - waiting up to 180 s...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$deadline=(Get-Date).AddSeconds(180); while((Get-Date) -lt $deadline){ try { $h=Invoke-RestMethod 'http://127.0.0.1:%HIKASHA_PORT%/health' -TimeoutSec 3; if($h.ready){ exit 0 } } catch {}; Start-Sleep -Seconds 2 }; exit 1"
if errorlevel 1 (
  echo ERROR: backend did not become ready in time. Check logs in %HIKASHA_HOME%\logs
  if /i not "%NOPAUSE%"=="1" pause
  exit /b 1
)
echo       Backend is ready now - reusing the already-loaded models.
goto :backend_ready

:backend_reuse
echo [1/3] Hikasha backend is already running - reusing it ^(no model reload^).

:backend_ready
echo.
if not exist "%~dp0hikasha-frontend\dist\renderer\index.html" goto :build_frontend
echo [2/3] Using existing frontend build.
goto :launch_frontend

:build_frontend
echo [2/3] Frontend build missing - building now...
pushd "%~dp0hikasha-frontend"
call npm.cmd run build
if errorlevel 1 (
  popd
  echo ERROR: frontend build failed.
  if /i not "%NOPAUSE%"=="1" pause
  exit /b 1
)
popd

:launch_frontend
echo [3/3] Launching Hikasha companion ^(overlay + chat panel^)...
echo       Backend: http://127.0.0.1:%HIKASHA_PORT%  -  close the app windows to exit.
pushd "%~dp0hikasha-frontend"
node electron\launch.js
set "RC=%ERRORLEVEL%"
popd
echo.
echo Stopping Hikasha backend ^(turning her fully off^)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\stop_backend.ps1" -Quiet
if not "%RC%"=="0" (
  echo.
  echo Hikasha exited with code %RC%. Backend has been stopped.
  if /i not "%NOPAUSE%"=="1" pause
)
exit /b %RC%
