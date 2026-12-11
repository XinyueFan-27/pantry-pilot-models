# Development Log

Raw notes for the report's coding-agent section. One entry per session: tool, task,
outcome, time, and what worked or failed.

| Date | Tool | Task | Outcome | Notes |
|---|---|---|---|---|
| 2026-12-10 | Terminal (manual) | Install Codex CLI and agy | OK after fixes | Pasting a block with `#` comments into zsh runs them as commands; Node was missing; global npm install hit EACCES, fixed by setting the npm prefix to `~/.npm-global`. |
| 2026-12-10 | Codex CLI | `codex exec "say hi"` | OK | Refuses to run outside a git repo unless `--skip-git-repo-check` is passed (safety default). About 4.3k tokens for a one-line reply. |
| 2026-12-10 | Claude Code + cc-suite | `/cc-suite:init`, `/cc-suite:diagnose` | OK | Diagnose flagged `plugin_hooks` missing; its auto-fix script edits `~/.codex/config.toml` safely (TOML-validated, atomic write). |

## Observations to expand in the report

- Setup friction across three CLIs (auth, PATH, trust prompts) took about an hour.
- Codex's trusted-directory check and agy's Auto mode take different default stances on
  safety.
