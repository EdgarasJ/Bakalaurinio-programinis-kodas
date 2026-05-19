param(
    [switch]$IncludeAI
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$DistRoot = Join-Path $ProjectRoot "portable-dist"
$RuntimeRoot = Join-Path $ProjectRoot ".portable-runtime"

if (-not (Test-Path $RuntimeRoot)) {
    throw "Portable runtime not found. Run .\bootstrap-portable.ps1 first."
}

if (Test-Path $DistRoot) {
    Remove-Item -Recurse -Force $DistRoot
}

New-Item -ItemType Directory -Force -Path $DistRoot | Out-Null

$ItemsToCopy = @(
    "src",
    ".portable-runtime",
    "settings.toml",
    "tools",
    "run-gui.bat",
    "run-cli.bat",
    "README.md"
)

foreach ($Item in $ItemsToCopy) {
    Copy-Item -Recurse -Force (Join-Path $ProjectRoot $Item) $DistRoot
}

if (Test-Path (Join-Path $ProjectRoot "wheelhouse")) {
    Copy-Item -Recurse -Force (Join-Path $ProjectRoot "wheelhouse") $DistRoot
}

if (Test-Path (Join-Path $ProjectRoot ".ai-cache")) {
    Copy-Item -Recurse -Force (Join-Path $ProjectRoot ".ai-cache") $DistRoot
}

Write-Host "Portable folder prepared at: $DistRoot"
if ($IncludeAI) {
    Write-Host "AI dependencies were expected to be installed already in .portable-runtime."
}
