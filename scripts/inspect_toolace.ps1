# Windows equivalent of: make inspect-toolace
# Usage (from repo root):
#   .\scripts\inspect_toolace.ps1
#   .\scripts\inspect_toolace.ps1 -N 10
#   .\scripts\inspect_toolace.ps1 -StatsOnly
#   .\scripts\inspect_toolace.ps1 -Deep
#   .\scripts\inspect_toolace.ps1 -MinTurns 8

param(
    [int]$N = 5,
    [switch]$StatsOnly,
    [switch]$Deep,
    [int]$MinTurns = 0,
    [int]$MaxRows = 0,
    [string]$File = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Resolve-Python {
    if (Test-Path ".venv\Scripts\python.exe") { return (Resolve-Path ".venv\Scripts\python.exe").Path }
    if (Test-Path "venv\Scripts\python.exe")  { return (Resolve-Path "venv\Scripts\python.exe").Path }
    $py = Get-Command python -ErrorAction SilentlyContinue
    if ($py) { return $py.Source }
    throw "Python not found."
}

$Python = Resolve-Python

$Args = @("scripts/inspect_toolace.py", "--n", "$N")
if ($StatsOnly)       { $Args += "--stats-only" }
if ($Deep)            { $Args += "--deep" }
if ($MinTurns -gt 0)  { $Args += "--min-turns"; $Args += "$MinTurns" }
if ($MaxRows -gt 0)   { $Args += "--max-rows"; $Args += "$MaxRows" }
if ($File -ne "")     { $Args += "--file"; $Args += $File }

& $Python @Args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
