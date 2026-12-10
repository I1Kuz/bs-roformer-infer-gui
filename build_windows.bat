@echo off
setlocal

echo ========================================================
echo   Building BS-RoFormer Infer Studio Executable
echo ========================================================

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found.
    echo Please run install_windows.bat first.
    pause
    exit /b 1
)

where.exe uv >nul 2>nul
if %ERRORLEVEL% equ 0 (
    echo Syncing build dependencies via uv sync...
    uv sync
) else (
    echo Installing build dependencies...
    .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
)
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to install build dependencies.
    pause
    exit /b %ERRORLEVEL%
)

echo Running PyInstaller (thin GUI bundle; ML packages live in external runtime)...
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --onedir --windowed ^
    --name "BS-RoFormer-Infer Studio" ^
    --icon="resources\icons\app.ico" ^
    --paths src ^
    --add-data "resources;resources" ^
    --add-data "src\app;app" ^
    --exclude-module tkinter ^
    --exclude-module _tkinter ^
    --exclude-module sv_ttk ^
    --exclude-module pywinstyles ^
    --exclude-module torch ^
    --exclude-module torchaudio ^
    --exclude-module torchvision ^
    --exclude-module pymss ^
    --exclude-module pymss_core ^
    --exclude-module demucs_infer ^
    --exclude-module demucs ^
    --exclude-module soxr ^
    --exclude-module soundfile ^
    --exclude-module sounddevice ^
    --exclude-module numpy ^
    --exclude-module scipy ^
    --exclude-module librosa ^
    --exclude-module numba ^
    --exclude-module yaml ^
    --exclude-module requests ^
    src\app\main.py
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] PyInstaller build failed with exit code %ERRORLEVEL%.
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo Build finished! Output directory: dist\BS-RoFormer-Infer Studio
