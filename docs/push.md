# Ritankar's Git Workflow (DGX + Fork Setup)

This document explains the daily Git workflow for working on ToolCallLM from the DGX machine.

---

# Repository Structure

We use:

```text
Upstream Repository
└── abhaychandra123/ToolCallLM

My Fork
└── CyberRik/ToolCallLM

My Development Branch
└── ritankar-dev

```

The DGX workspace is:

```text
~/Desktop/ritankar_clean/ToolCallLM

```

This is the only repository that should be modified.

Do NOT edit:

```text
~/Desktop/ToolCallLM_finetune
~/Desktop/ritankar

```

These are older workspaces.

---

# One-Time Setup

## Verify Remotes

Run:

```bash
git remote -v

```

Expected output:

```text
origin    git@github.com:CyberRik/ToolCallLM.git
upstream  git@github.com:abhaychandra123/ToolCallLM.git

```

Meaning:

- origin = my fork
- upstream = Abhay's repository

---

# Daily Workflow

Every time before starting work:

```bash
cd ~/Desktop/ritankar_clean/ToolCallLM

git fetch upstream

git checkout ritankar-dev

git merge upstream/dora

```

What this does:

1. Downloads the latest changes from Abhay's repository.
2. Switches to my development branch.
3. Updates my branch with the latest changes from `upstream/dora`.

This does NOT modify GitHub.

This only updates the local repository.

---

# Check Current Status

See current branch:

```bash
git branch

```

See detailed tracking information:

```bash
git branch -vv

```

See modified files:

```bash
git status

```

---

# Save My Work

After making changes:

```bash
git add .

git commit -m "describe what changed"

```

Example:

```bash
git commit -m "add BF16 DoRA support"

```

---

# Push Changes To My Fork

Push to GitHub:

```bash
git push

```

This updates:

```text
CyberRik/ToolCallLM
└── ritankar-dev

```

This does NOT modify Abhay's repository.

---

# See What I Added

Show commits that exist on my branch but not on upstream/dora:

```bash
git log --oneline ritankar-dev ^upstream/dora

```

---

# See What Abhay Added

Show commits that exist on upstream/dora but not on my branch:

```bash
git log --oneline upstream/dora ^ritankar-dev

```

---

# Sync With Latest Changes

If Abhay pushes new commits to dora:

```bash
git fetch upstream

git checkout ritankar-dev

git merge upstream/dora

```

Then push updated branch to my fork:

```bash
git push

```

---

# Create A New Feature Branch

For larger experiments:

```bash
git checkout ritankar-dev

git checkout -b feature-name

```

Example:

```bash
git checkout -b taubench-improvements

```

Push it:

```bash
git push -u origin taubench-improvements

```

---

# Open A Pull Request

When a feature is ready:

```text
CyberRik/ToolCallLM:ritankar-dev
        ↓
abhaychandra123/ToolCallLM:dora

```

Create a GitHub Pull Request.

This is the preferred way to contribute changes.

---

# Important Safety Rules

## Never Push Directly To Upstream

Do NOT run:

```bash
git push upstream dora

```

Always push to:

```bash
git push origin

```

---

## Always Work In ritankar-dev

Verify before committing:

```bash
git branch

```

Expected:

```text
* ritankar-dev

```

---

## Always Pull Updates Before Starting Work

Run:

```bash
git fetch upstream
git merge upstream/dora

```

before starting a new task.

This reduces merge conflicts.

---

# Quick Reference

Start work:

```bash
cd ~/Desktop/ritankar_clean/ToolCallLM
git fetch upstream
git checkout ritankar-dev
git merge upstream/dora

```

Save work:

```bash
git add .
git commit -m "message"
git push

```

Check status:

```bash
git status
git branch -vv

```

