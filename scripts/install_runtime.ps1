param(
    [ValidateSet("cuda", "cpu")]
    [string]$Mode = "cuda",
    [string]$TargetDir = "",
    [string]$UvExe = "",
    [string]$ProjectDir = ""
)

$ErrorActionPreference = "Stop"

if (-not $ProjectDir) {
    $ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}
if (-not $TargetDir) {
    $localApp = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $HOME ".bsroformer_studio" }
    $TargetDir = Join-Path (Join-Path $localApp "BSRoFormer Studio") "runtime"
}

if (-not $UvExe -or -not (Test-Path -LiteralPath $UvExe)) {
    $siblingUv = Join-Path $ProjectDir "uv.exe"
    if (Test-Path -LiteralPath $siblingUv) {
        $UvExe = $siblingUv
    } else {
        $cmd = Get-Command uv -ErrorAction SilentlyContinue
        if ($cmd) {
            $UvExe = $cmd.Source
        }
    }
}

if (-not $UvExe -or -not (Test-Path -LiteralPath $UvExe)) {
    Write-Host "Installing uv package manager..."
    $uvInstallDir = Join-Path $env:TEMP "bsr_uv"
    New-Item -ItemType Directory -Force -Path $uvInstallDir | Out-Null
    $env:UV_INSTALL_DIR = $uvInstallDir
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    $UvExe = Join-Path $uvInstallDir "uv.exe"
    if (-not (Test-Path -LiteralPath $UvExe)) {
        throw "Could not locate or install uv.exe."
    }
}

Write-Host "Using uv: $UvExe"
Write-Host "Installing Python 3.12 and AI runtime ($Mode) into: $TargetDir"

& $UvExe python install 3.12
if ($LASTEXITCODE -ne 0) { throw "uv python install 3.12 failed ($LASTEXITCODE)" }

if (-not (Test-Path -LiteralPath $ProjectDir\pyproject.toml)) {
    throw "pyproject.toml not found in $ProjectDir"
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $TargetDir) | Out-Null
& $UvExe venv --python 3.12 --clear $TargetDir
if ($LASTEXITCODE -ne 0) { throw "uv venv failed ($LASTEXITCODE)" }

$PyExe = Join-Path (Join-Path $TargetDir "Scripts") "python.exe"
if (-not (Test-Path -LiteralPath $PyExe)) {
    throw "Runtime python.exe missing after venv creation: $PyExe"
}

if ($Mode -eq "cuda") {
    $env:UV_PROJECT_ENVIRONMENT = $TargetDir
    & $UvExe sync --locked --no-dev --no-install-project --project $ProjectDir
    if ($LASTEXITCODE -ne 0) { throw "uv sync (cuda) failed ($LASTEXITCODE)" }
} else {
    $reqFile = Join-Path $env:TEMP ("bsr-runtime-cpu-" + [guid]::NewGuid().ToString("N") + ".txt")
    try {
        & $UvExe export --locked --no-dev --no-hashes --no-emit-project --project $ProjectDir --output-file $reqFile
        if ($LASTEXITCODE -ne 0) { throw "uv export failed ($LASTEXITCODE)" }
        & $UvExe pip install --python $PyExe --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r $reqFile
        if ($LASTEXITCODE -ne 0) { throw "uv pip install (cpu) failed ($LASTEXITCODE)" }
    } finally {
        Remove-Item -LiteralPath $reqFile -ErrorAction SilentlyContinue
    }
}

& $PyExe -c "import torch, pymss, demucs_infer, soxr, soundfile; print('Runtime OK:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw "Runtime verification failed ($LASTEXITCODE)" }

Write-Host "AI Runtime ready at: $TargetDir"
