@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo First run install.bat to install the application requirements.
  pause
  exit /b 1
)
.venv\Scripts\python.exe main.py
