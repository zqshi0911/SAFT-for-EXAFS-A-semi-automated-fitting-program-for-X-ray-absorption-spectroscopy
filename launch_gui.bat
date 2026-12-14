@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_CMD="
where python >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set "PYTHON_CMD=python"
) else (
    where py >nul 2>&1
    if %ERRORLEVEL% EQU 0 (
        set "PYTHON_CMD=py -3"
    )
)

if "%PYTHON_CMD%"=="" (
    echo [ERROR] Python 3 was not found in PATH.
    echo Please install Python 3.9+ and ensure "python" is available on PATH, then try again.
    pause
    exit /b 1
)

echo Starting XAS AutoFit Interactive Web GUI...
%PYTHON_CMD% -m xas_autofit web --port 8765 %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] XAS AutoFit exited with code %EXIT_CODE%.
    pause
)
endlocal
