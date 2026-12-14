@echo off
rem Film Grain Lab - start the local server and open the browser with one double-click.
rem Usage: run.bat [port] [nobrowser]   (default port 8777)
setlocal
cd /d "%~dp0"
title Film Grain Lab

set "PORT=%~1"
if "%PORT%"=="" set "PORT=8777"

rem "where python" is not enough: Windows ships a python.exe stub that only opens the Microsoft Store.
set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>nul && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3.8 or newer was not found on this PC.
  echo.
  echo Film Grain Lab needs Python to run locally ^(nothing else: no packages to install^).
  echo   1. Install Python 3 from https://www.python.org/downloads/
  echo      ^(in the installer, tick "Add python.exe to PATH"^)
  echo   2. Double-click run.bat again.
  echo.
  echo Without it you can still use the public page: https://tomosud.github.io/film_grain_emu/
  pause
  exit /b 1
)

if /i not "%~2"=="nobrowser" start "" "http://localhost:%PORT%/"
echo Film Grain Lab: http://localhost:%PORT%/  (Ctrl+C to stop)
%PY% -m http.server %PORT%
if errorlevel 1 (
  echo.
  pause
)
