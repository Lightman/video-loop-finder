@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" "%~dp0app.py"
    goto :end
)
where py >nul 2>nul
if not errorlevel 1 (
    py -3 "%~dp0app.py"
    goto :end
)
where python >nul 2>nul
if not errorlevel 1 (
    python "%~dp0app.py"
    goto :end
)
echo Python 3.10+ was not found. Install Python and dependencies from requirements.txt.
pause
exit /b 1
:end
if errorlevel 1 pause
