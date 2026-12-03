@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe call install.bat
call .venv\Scripts\activate.bat
pip install pyinstaller
pyinstaller --noconfirm --clean --windowed --name "Daniyal Local Image Creator" --collect-all PySide6 main.py
if errorlevel 1 goto failed
echo.
echo Build complete: dist\Daniyal Local Image Creator\
pause
exit /b 0
:failed
echo Build failed. See the output above.
pause
exit /b 1
