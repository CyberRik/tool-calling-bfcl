# Windows equivalent of: make download-xlam
# Usage (from repo root):
#   .\scripts\download_xlam.ps1
#   .\scripts\download_xlam.ps1 -Force
#   .\scripts\download_xlam.ps1 -Limit 500

param(
    [string]$Config = "configs/base.yaml",
    [switch]$Force,
    [int]$Limit = 0
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Resolve-Python {
    if (Test-Path ".venv\Scripts\python.exe") { return (Resolve-Path ".venv\Scripts\python.exe").Path }
    if (Test-Path "venv\Scripts\python.exe") { return (Resolve-Path "venv\Scripts\python.exe").Path }
    $py = Get-Command python -ErrorAction SilentlyContinue
    if ($py) { return $py.Source }
    throw "Python not found. Install Python 3.11+ or create .venv in the repo root."
}

$Python = Resolve-Python
Write-Host "Using Python: $Python"

& $Python -c "from datasets import load_dataset" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing xLAM-only dependencies (requirements-xlam.txt) ..."
    & $Python -m pip install -r requirements-xlam.txt
    if ($LASTEXITCODE -ne 0) {
        throw "pip install failed. Try manually: python -m pip install -r requirements-xlam.txt"
    }
}

$Args = @("scripts/download_xlam.py", "--config", $Config)
if ($Force) { $Args += "--force" }
if ($Limit -gt 0) { $Args += "--limit"; $Args += "$Limit" }

& $Python @Args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
