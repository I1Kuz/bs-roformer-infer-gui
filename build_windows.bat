@echo off
setlocal

echo ========================================================
echo   Building BS-RoFormer Infer Studio Executable
echo ========================================================

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found.
    echo Please run install_windows.bat first.
    if /I not "%CI%"=="true" pause
    exit /b 1
)

where.exe uv >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] uv is required but could not be found.
    echo Please install uv: https://docs.astral.sh/uv/
    if /I not "%CI%"=="true" pause
    exit /b 1
)
echo Syncing build dependencies via uv sync...
uv sync
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to install build dependencies.
    if /I not "%CI%"=="true" pause
    exit /b %ERRORLEVEL%
)

set "DIST_APP=dist\BS-RoFormer-Infer Studio"
set "RUNTIME_KEEP=dist\_runtime_keep"
rem PyInstaller --noconfirm wipes the whole output folder; park an existing external runtime outside it.
if exist "%DIST_APP%\runtime" (
    if exist "%RUNTIME_KEEP%" (
        echo [ERROR] %RUNTIME_KEEP% already exists from an interrupted build. Move it back to "%DIST_APP%\runtime" first.
        if /I not "%CI%"=="true" pause
        exit /b 1
    )
    echo Preserving external runtime...
    move "%DIST_APP%\runtime" "%RUNTIME_KEEP%" >nul
    if errorlevel 1 (
        echo [ERROR] Could not move the runtime folder out of the build output.
        if /I not "%CI%"=="true" pause
        exit /b 1
    )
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
    --exclude-module matchering ^
    --exclude-module pedalboard ^
    --exclude-module audiosr ^
    --exclude-module diffusers ^
    --exclude-module transformers ^
    src\app\main.py
set "BUILD_RC=%ERRORLEVEL%"
if exist "%RUNTIME_KEEP%" (
    if not exist "%DIST_APP%" mkdir "%DIST_APP%"
    move "%RUNTIME_KEEP%" "%DIST_APP%\runtime" >nul
    if errorlevel 1 echo [WARNING] Runtime left in %RUNTIME_KEEP%; move it to "%DIST_APP%\runtime" manually.
)
if not "%BUILD_RC%"=="0" (
    echo.
    echo [ERROR] PyInstaller build failed with exit code %BUILD_RC%.
    if /I not "%CI%"=="true" pause
    exit /b %BUILD_RC%
)

rem Source tree is bundled as data; drop bytecode caches copied along with it.
for /d /r "%DIST_APP%\_internal\app" %%D in (__pycache__) do if exist "%%D" rd /s /q "%%D"

echo.
echo Build finished! Output directory: dist\BS-RoFormer-Infer Studio
