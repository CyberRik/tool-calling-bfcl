# Windows equivalent of: make download-toolace
# Usage (from repo root):
#   .\scripts\download_toolace.ps1
#   .\scripts\download_toolace.ps1 -Force
#   .\scripts\download_toolace.ps1 -Limit 200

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
    if (Test-Path "venv\Scripts\python.exe")  { return (Resolve-Path "venv\Scripts\python.exe").Path }
    $py = Get-Command python -ErrorAction SilentlyContinue
    if ($py) { return $py.Source }
    throw "Python not found. Install Python 3.11+ or create .venv in the repo root."
}

$Python = Resolve-Python
Write-Host "Using Python: $Python"

& $Python -c "from huggingface_hub import hf_hub_download" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing xLAM/ToolACE deps (requirements-xlam.txt) ..."
    & $Python -m pip install -r requirements-xlam.txt
    if ($LASTEXITCODE -ne 0) { throw "pip install failed." }
}

$Args = @("scripts/download_toolace.py", "--config", $Config)
if ($Force)         { $Args += "--force" }
if ($Limit -gt 0)   { $Args += "--limit"; $Args += "$Limit" }

& $Python @Args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
