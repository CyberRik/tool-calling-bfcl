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
                git push -u origin dora
                if ($LASTEXITCODE -ne 0) { return }
            }
            elseif (-not $status) {
                Write-Host "Git: up to date with origin/dora"
            }
        }

        if (-not $GitOnly) {
            $pushArgs = @("scripts/push_to_remote.py", "--branch", "dora")
            if ($FullSync) {
                $pushArgs += "--all"
            }
            python @pushArgs
        }
    }
    finally {
        Pop-Location
    }
}

Write-Host "Push-Dora loaded. Branch: dora -> origin/dora + GPU sync."
Write-Host "  Push-Dora -Message 'your commit message'"
Write-Host "  Push-Dora -GpuOnly"
Write-Host "  Push-Dora -GitOnly -Message '...'"
