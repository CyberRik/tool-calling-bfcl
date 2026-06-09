# Push-Dora: commit + push origin/dora + sync changed files to DGX Spark.
#
# One-time setup (from repo root, each new PowerShell session):
#   . .\scripts\push_dora.ps1
#
# Examples:
#   Push-Dora -Message "add bf16 dora docs"
#   Push-Dora -GpuOnly
#   Push-Dora -GitOnly -Message "docs only on github"
#   Push-Dora -FullSync
#
# GitHub "Repository not found":
#   - Repo is private/deleted, or Windows git is not logged into GitHub.
#   - Fix: git remote set-url origin https://github.com/YOUR_USER/ToolCallLM.git
#   - Then sign in via Git Credential Manager (browser) or use SSH:
#     git remote set-url origin git@github.com:YOUR_USER/ToolCallLM.git
#   GPU sync still runs even if GitHub push fails.

function Set-DoraOrigin {
    param([Parameter(Mandatory = $true)][string]$Url)
    git remote set-url origin $Url
    Write-Host "origin -> $Url"
    git remote -v
}

function Push-Dora {
    [CmdletBinding()]
    param(
        [Parameter()][string]$Message = "",
        [switch]$GpuOnly,
        [switch]$GitOnly,
        [switch]$FullSync
    )

    $RepoRoot = Split-Path -Parent $PSScriptRoot
    Push-Location $RepoRoot
    try {
        $branch = git rev-parse --abbrev-ref HEAD 2>$null
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Not a git repository: $RepoRoot"
            return
        }
        if ($branch -ne "dora") {
            Write-Error "Not on branch 'dora' (current: $branch). Run: git checkout dora"
            return
        }

        $gitPushFailed = $false

        if (-not $GpuOnly) {
            $status = git status --porcelain
            if ($status -and $Message) {
                git add -A
                git commit -m $Message
                if ($LASTEXITCODE -ne 0) { return }
            }
            elseif ($status -and -not $Message) {
                Write-Warning "Uncommitted changes. Use -Message '...' to commit, or -GpuOnly to sync without committing."
            }

            $ahead = git rev-list --count origin/dora..HEAD 2>$null
            if ($LASTEXITCODE -eq 0 -and [int]$ahead -gt 0) {
                Write-Host "Pushing to origin/dora ..."
                git push -u origin dora 2>&1 | ForEach-Object { Write-Host $_ }
                if ($LASTEXITCODE -ne 0) {
                    $gitPushFailed = $true
                    Write-Warning @"
GitHub push failed (commit is saved locally).
Common fixes:
  1. Set your fork URL:  Set-DoraOrigin 'https://github.com/YOUR_USER/ToolCallLM.git'
  2. Sign in when Git Credential Manager prompts (private repo access).
  3. Or use SSH:         Set-DoraOrigin 'git@github.com:YOUR_USER/ToolCallLM.git'
Continuing with GPU sync ...
"@
                }
            }
            elseif (-not $status) {
                Write-Host "Git: up to date with origin/dora (or nothing new to push)."
            }
        }

        if (-not $GitOnly) {
            $pushArgs = @("scripts/push_to_remote.py", "--branch", "dora")
            if ($FullSync) {
                $pushArgs += "--all"
            }
            python @pushArgs
            if ($gitPushFailed) {
                Write-Host "Local commit + GPU sync OK. GitHub push still pending."
            }
        }
    }
    finally {
        Pop-Location
    }
}

Write-Host "Push-Dora loaded. Branch: dora -> origin/dora + GPU sync."
Write-Host "  Push-Dora -Message 'your commit message'"
Write-Host "  Push-Dora -GpuOnly"
Write-Host "  Set-DoraOrigin 'https://github.com/YOUR_USER/ToolCallLM.git'"
