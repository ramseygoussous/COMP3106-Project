@echo off
setlocal
rem Runs the dashboard from the submitted copy of the code.
cd /d "%~dp0..\final submission\Code"
rem Prefer the environment installed for this copy of the project.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -B src\demo.py
) else if exist "%LOCALAPPDATA%\comp3106-venv\Scripts\python.exe" (
    "%LOCALAPPDATA%\comp3106-venv\Scripts\python.exe" -B src\demo.py
) else (
    python -B src\demo.py
)
if errorlevel 1 (
    echo See Code\README.md for Python setup instructions.
    pause
    exit /b 1
)
