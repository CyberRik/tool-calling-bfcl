# Windows equivalent of: make inspect-xlam
# Usage (from repo root):
#   .\scripts\inspect_xlam.ps1
#   .\scripts\inspect_xlam.ps1 -N 10
#   .\scripts\inspect_xlam.ps1 -StatsOnly

param(
    [string]$Config = "configs/base.yaml",
    [int]$N = 5,
    [switch]$StatsOnly,
    [string]$Source = "jsonl"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Python = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" }
          elseif (Test-Path "venv\Scripts\python.exe") { "venv\Scripts\python.exe" }
          else { "python" }

$Args = @("scripts/inspect_xlam.py", "--n", "$N", "--source", $Source)
if ($StatsOnly) { $Args += "--stats-only" }

& $Python @Args
