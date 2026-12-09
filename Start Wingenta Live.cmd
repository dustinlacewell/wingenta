@echo off
setlocal DisableDelayedExpansion
set "WINGENTA_EXE=%LOCALAPPDATA%\Wingenta\.venv\Scripts\wingenta.exe"
if not exist "%WINGENTA_EXE%" (
    echo Wingenta is missing from %LOCALAPPDATA%\Wingenta. See README.md for installation.
    pause
    exit /b 1
)
"%WINGENTA_EXE%" studio
if errorlevel 1 pause
