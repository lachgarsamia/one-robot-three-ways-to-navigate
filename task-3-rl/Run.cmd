@echo off
cd /d "%~dp0"
set "PY=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PY%" set "PY=python"
if /i "%1"=="train" (
 "%PY%" train.py
 if errorlevel 1 goto finish
)
"%PY%" evaluate.py
if not errorlevel 1 start "" "Navigate.html"
:finish
pause
