# Status

_Last updated: 2026-12-11 by Claude (plan, reuse approval)_

## Current phase

`ChatIntent` schema vendored (PR #1 merged). Next: intent dataset format.

## Done

- uv project with pytest; `.gitignore`; pushed to GitHub (private).
- Codex CLI, Antigravity CLI and the cc-suite bridge installed; `/cc-suite:diagnose` clean.
- Added `format_reward` for JSON-object responses with three unit tests.
- Added `scripts/check_env.py` to report Python version, PyTorch availability, and compute device (agy write delegation test).
- Delegation tests passed: agy read-only, Codex write, agy write.
- Added `PLAN.md`: local-first workflow, two-stream parallel rules, agent allocation, timeline.
- Instructor approved reusing the PantryPilot team project as prior work (D-009).
- Vendored `ChatIntent`, `StrictModel` and `parse_date` from PantryPilot `feature/v1` (commit d458ecc) into `src/pantry_pilot_models/vendor/pantry_pilot/`, with attribution headers; added `pydantic>=2.14` and 26 tests for valid and invalid intents.

## In progress

- None.

## Next

1. Define the intent dataset JSONL format and record it in `DECISIONS.md`.
2. Write reward functions with unit tests.
3. Generate ~1,000 intent examples via Claude Code in batches of ~100 (D-010); hand-review
   ~200 as the test split (D-011).

## Pitfalls

- `ChatIntent` requires `date`, `meal` and `recipe_id` keys even when null; a model output that omits them is invalid. Keep this in mind for the data format and rewards.
- The vendored `calendar.py` keeps only `parse_date`; timezone helpers were left out because `ChatIntent` does not use them.

## Blockers / open questions

- Coaching data and DPO preference labels: decide before 12/17 whether to use the Claude API
  or the Gemini API (paid with Google Cloud credits). If Gemini labels training data, the
  evaluation panel becomes GPT, Claude and an open model.

## Resolved

- Colab compute (2026-12-11): Google AI plan active, 200 Colab compute units valid for
  90 days, background execution included.
- Reusing the team project: instructor approved (D-009).
