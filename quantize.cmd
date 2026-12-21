@echo off
setlocal
set "interpreter=python"
if exist "%~dp0.venv-agent\Scripts\python.exe" set "interpreter=%~dp0.venv-agent\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "interpreter=%~dp0.venv\Scripts\python.exe"
"%interpreter%" "%~dp0quantize.py" %*
exit /b %errorlevel%
