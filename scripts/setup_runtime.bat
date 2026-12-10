@echo off
setlocal
set "MODE=%~1"
if "%MODE%"=="" set "MODE=cuda"

echo ========================================================
echo   BS-RoFormer Infer Studio - AI Runtime Setup (%MODE%)
echo ========================================================
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_runtime.ps1" -Mode "%MODE%" -ProjectDir "%~dp0.."
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Runtime installation failed with exit code %ERRORLEVEL%.
    if /I not "%CI%"=="true" pause
    exit /b %ERRORLEVEL%
)

echo.
echo Done! You can now launch BS-RoFormer-Infer Studio.exe.
if /I not "%CI%"=="true" pause
