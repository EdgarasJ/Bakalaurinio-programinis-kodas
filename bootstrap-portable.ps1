param(
    [switch]$IncludeAI,
    [switch]$BuildWheelhouse,
    [switch]$DownloadAIModels,
    [string]$PythonCommand = "python"
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$RuntimeRoot = Join-Path $ProjectRoot ".portable-runtime"
$VenvRoot = Join-Path $RuntimeRoot "venv"
$WheelhouseRoot = Join-Path $ProjectRoot "wheelhouse"
$PortableRequirements = Join-Path $ProjectRoot "requirements-portable.txt"
$PortableAIRequirements = Join-Path $ProjectRoot "requirements-ai-portable.txt"

Write-Host "Project root: $ProjectRoot"

if (-not (Test-Path $VenvRoot)) {
    Write-Host "Creating local portable virtual environment..."
    & $PythonCommand -m venv $VenvRoot
}

$PythonExe = Join-Path $VenvRoot "Scripts\python.exe"
$PipExe = Join-Path $VenvRoot "Scripts\pip.exe"

Write-Host "Upgrading pip tooling..."
& $PythonExe -m pip install --upgrade pip setuptools wheel

if ($BuildWheelhouse) {
    New-Item -ItemType Directory -Force -Path $WheelhouseRoot | Out-Null
    Write-Host "Downloading wheelhouse for offline reuse..."
    & $PipExe download --dest $WheelhouseRoot -r $PortableRequirements
    if ($IncludeAI) {
        & $PipExe download --dest $WheelhouseRoot -r $PortableAIRequirements
    }
}

$UseWheelhouse = Test-Path $WheelhouseRoot
if ($UseWheelhouse) {
    Write-Host "Installing base requirements from wheelhouse..."
    & $PipExe install --no-index --find-links $WheelhouseRoot -r $PortableRequirements
} else {
    Write-Host "Installing base requirements from package index..."
    & $PipExe install -r $PortableRequirements
}

if ($IncludeAI) {
    if ($UseWheelhouse) {
        Write-Host "Installing AI requirements from wheelhouse..."
        & $PipExe install --no-index --find-links $WheelhouseRoot -r $PortableAIRequirements
    } else {
        Write-Host "Installing AI requirements from package index..."
        & $PipExe install -r $PortableAIRequirements
    }
}

Write-Host "Installing project into portable runtime..."
& $PipExe install -e $ProjectRoot

if ($IncludeAI -and $DownloadAIModels) {
    Write-Host "Downloading AI model weights into project cache..."
    $SettingsPath = Join-Path $ProjectRoot "settings.toml"
    & $PythonExe -m bakalaurinis_app.cli ai-download-models --settings $SettingsPath
}

Write-Host ""
Write-Host "Portable runtime is ready."
Write-Host "Run GUI with: .\run-gui.bat"
Write-Host "Run CLI with: .\run-cli.bat segment input_model.fbx output_scene.fbx"
