# Project Instructions

> pantry-pilot-models: post-train small open models to replace hosted LLM calls in the
> PantryPilot diet-planning agent. Individual final project for Deep Learning and AI
> (author: Xinyue Fan). Report and code due 2026-12-23.

**Before any task, read `STATUS.md` and `DECISIONS.md`.**

## Goals

1. **Intent parsing (SFT + GRPO).** Map a user chat message to a structured `ChatIntent`
   (action, date, meal, ...). Rewards come from deterministic validators, not an LLM.
2. **Coaching persona (SFT + DPO).** Reply to a meal log with a nutrition estimate, a
   humorous but kind comment, and one actionable suggestion.
3. Compare against baselines on quality, invalid-output rate, latency and cost, and ship a
   Gradio demo.

## Layout (planned; create folders only when a task needs them)

- `src/pantry_pilot_models/vendor/pantry_pilot/`: code copied from the PantryPilot team
  repo (schemas, validators). Keep the attribution header; edit only to fix imports.
- `src/pantry_pilot_models/harness/`: offline environment, reward functions, scoring.
- `src/pantry_pilot_models/data_gen/`: LLM data synthesis scripts.
- `src/pantry_pilot_models/baselines/`: rules, DistilBERT, zero-shot, hosted GLM.
- `src/pantry_pilot_models/eval/`: metrics, judge panel, judge calibration.
- `src/pantry_pilot_models/demo/`: Gradio app.
- `notebooks/`: Colab training notebooks (SFT, GRPO, DPO).
- `configs/`: YAML configs. `results/`: metrics as JSON, figures in `results/figures/`.
- `data/`: small samples only in git; large files are gitignored.
- `tests/`: pytest.

## Commands

- Install: `uv sync`
- Tests: `uv run pytest`
- Run a module: `uv run python -m pantry_pilot_models.<module>`

## Rules

- Python 3.12, PyTorch. Type hints on public functions. Keep functions small.
- Reward functions and harness code must be pure and deterministic, with unit tests.
- Data formats are contracts (see `DECISIONS.md`). Do not change a schema without adding a
  decision entry.
- Tests never call external APIs or download models; mock them.
- Secrets live only in `.env`. Never commit keys, model weights, checkpoints, `wandb/` or
  large data.
- Do not start GPU training locally; training runs on Colab.
- Training data and training labels come from one provider per sub-task: Claude for intent
  (D-010), Gemini for coaching data and DPO labels (D-015). Evaluation judges must come from
  other providers than that sub-task's label source and are never used for training labels.
- Coaching outputs must never shame body size or encourage extreme dieting.

## Agent workflow

- **Start:** read `STATUS.md`, `DECISIONS.md` and the last 5 commits; restate the task in
  three sentences before writing code.
- **Discuss first:** before each task, tell Melody what you will do, what it is for and
  your approach; start only after she confirms. When done, report results and the next
  step. Tasks delegated to Codex or agy were already discussed by the orchestrator, so the
  delegated agent runs them without asking again.
- **Scope:** touch only the files or folders named in the task. Work on a task branch.
- **Finish:** run `uv run pytest`; after every small task, update the record files it
  affects: `STATUS.md` (done / not done / pitfalls / next), plus `DECISIONS.md`, `PLAN.md`
  or `DEV_LOG.md` when relevant;
  reply with a summary of at most five lines. Delegated agents (Codex, agy) do not commit;
  the orchestrator reviews the diff and commits with a `[codex]` or `[agy]` prefix, and
  uses `[claude]` for its own work. A human merges into `main`.

## Shared Memory

**Always write new instructions, rules, and memory to `AGENTS.md` only.**

Never modify `CLAUDE.md` directly — it only imports `AGENTS.md`.
This keeps Claude Code, Codex CLI, and Antigravity CLI (`agy`) on the same
context; Codex and `agy` both read `AGENTS.md` natively.

## Project Structure

- `.claude/` — Claude Code skills, agents, rules, hooks, commands
- `.agents/skills/` — symlink to `.claude/skills/` (Codex skill scan path)
- `.codex/prompts/` — Codex slash-command prompts
- `.codex/hooks.json` / `.codex/config.toml` — Codex hooks/config (optional)
- `.mcp.json` — MCP server registrations (Claude Code + Codex)
