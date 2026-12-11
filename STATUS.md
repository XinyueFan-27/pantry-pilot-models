# Status

_Last updated: 2026-12-11 by Claude (intent rewards via Codex)_

## Current phase

`ChatIntent` schema and deterministic GRPO rewards are in place. The generation config is next.

## Done

- uv project with pytest; `.gitignore`; pushed to GitHub (private).
- Codex CLI, Antigravity CLI and the cc-suite bridge installed; `/cc-suite:diagnose` clean.
- Added deterministic GRPO intent rewards for JSON format, schema validity, action, and field matches, with unit tests.
- Added `scripts/check_env.py` to report Python version, PyTorch availability, and compute device (agy write delegation test).
- Delegation tests passed: agy read-only, Codex write, agy write.
- Added `PLAN.md`: local-first workflow, two-stream parallel rules, agent allocation, timeline.
- Instructor approved reusing the PantryPilot team project as prior work (D-009).
- Vendored `ChatIntent`, `StrictModel` and `parse_date` from PantryPilot `feature/v1` (commit d458ecc) into `src/pantry_pilot_models/vendor/pantry_pilot/`, with attribution headers; added `pydantic>=2.14` and 26 tests for valid and invalid intents.
- Intent JSONL format agreed (D-008); `data/intent/` gitignored.
- Colab confirmed: Google AI plan, 200 compute units (valid 90 days), background execution included.
- Local .env set up with HF_TOKEN and ZHIPU_API_KEY (gitignored); HF_TOKEN also stored in Colab Secrets.
- HaHackathon downloaded to data/external/hahackathon/ (gitignored, not redistributed).

## In progress

- None.

## Next

1. Generation config and prompts. Check `context.plan` against PantryPilot's LLM context.
2. Generate ~1,000 intent examples via Claude Code in batches and hand-review ~200 as the test split.

## Pitfalls

- `ChatIntent` requires `date`, `meal` and `recipe_id` keys even when null; a model output that omits them is invalid. Keep this in mind for the data format and rewards.
- The vendored `ChatIntent` has nine keys total, including `action`. The field reward uses the eight non-action keys. D-008's count of ten needs correction before dataset generation.
- The vendored `calendar.py` keeps only `parse_date`; timezone helpers were left out because `ChatIntent` does not use them.

## Blockers / open questions

- Coaching data and DPO preference labels: decide before 12/16 whether to use the Claude API
  or the Gemini API (paid with Google Cloud credits). If Gemini labels training data, the
  evaluation panel becomes GPT, Claude and an open model.
