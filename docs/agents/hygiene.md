# Project hygiene

Codex and Claude Code share the project-hygiene runner in bhg-skills. The project policy lives in [.hygiene/config.json](../../.hygiene/config.json). Follow the shared runner README for first-time installation, registration, preflight and recovery. Use the primary checkout for setup. Linked worktrees share its lock and checkpoint.

From this repository root, inspect pending tickets without publishing.

```powershell
python -I -B "$HOME/.agents/skills/project-hygiene/runner/hygiene.py" status
```

Startup or resume checks for five eligible completions. A sandboxed Codex worker reviews the recorded default-branch snapshot. The host files up to three findings. Set enabled to false to pause automatic dispatch. Preserve the Git common directory's project-hygiene state during repairs.
