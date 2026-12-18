@echo off
setlocal
cd /d "%~dp0"

where ffmpeg >nul 2>nul
if errorlevel 1 goto :no_ffmpeg
where ffprobe >nul 2>nul
if errorlevel 1 goto :no_ffmpeg

set "VENV_DIR=%~dp0.venv"
set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"
set "MARKER=%VENV_DIR%\.deps_installed"

if not exist "%VENV_DIR%" goto :create_venv
if not exist "%PYTHON_EXE%" goto :broken_venv
"%PYTHON_EXE%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.prefix != sys.base_prefix else 1)" >nul 2>nul
if not errorlevel 1 goto :check_deps

:broken_venv
echo Existing virtual environment in .venv is broken; recreating...

:create_venv
call :find_python
if errorlevel 1 goto :no_python
if not exist "%VENV_DIR%" goto :make_venv
rmdir /s /q "%VENV_DIR%"
if exist "%VENV_DIR%" goto :remove_venv_failed

:make_venv
echo Creating virtual environment in .venv...
%BASE_PY% -m venv "%VENV_DIR%"
if errorlevel 1 goto :setup_failed
goto :install_deps

:check_deps
if exist "%MARKER%" goto :run
"%PYTHON_EXE%" -c "import numpy, PySide6" >nul 2>nul
if not errorlevel 1 (
    type nul > "%MARKER%"
    goto :run
)

:install_deps
echo Installing dependencies from requirements.txt (this only happens once)...
"%PYTHON_EXE%" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt"
if errorlevel 1 goto :setup_failed
type nul > "%MARKER%"

:run
"%PYTHON_EXE%" "%~dp0app.py"
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%

:find_python
set "BASE_PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 (
    set "BASE_PY=py -3"
    exit /b 0
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 (
    set "BASE_PY=python"
    exit /b 0
)
exit /b 1

:no_python
echo Python 3.10 or newer was not found.
echo Install it in PowerShell or Command Prompt with:
echo   winget install Python.Python.3.12
echo Then close this window and double-click launch.bat again.
pause
exit /b 1

:no_ffmpeg
echo FFmpeg (ffmpeg and ffprobe) was not found on PATH.
echo Install it in PowerShell or Command Prompt with:
echo   winget install Gyan.FFmpeg
echo Then close this window and double-click launch.bat again.
pause
exit /b 1

:remove_venv_failed
echo.
echo Could not remove the broken .venv folder.
echo Close any running instances or delete .venv manually, then try running launch.bat again.
pause
exit /b 1

:setup_failed
echo.
echo Setup failed. Check the messages above, then try running launch.bat again.
pause
exit /b 1
