# Status

_Last updated: 2026-12-11 by Claude (vendor ChatIntent)_

## Current phase

`ChatIntent` schema vendored (PR open on `feat/vendor-chatintent`). Next: intent dataset format.

## Done

- uv project with pytest; `.gitignore`; pushed to GitHub (private).
- Codex CLI, Antigravity CLI and the cc-suite bridge installed; `/cc-suite:diagnose` clean.
- Added `format_reward` for JSON-object responses with three unit tests.
- Added `scripts/check_env.py` to report Python version, PyTorch availability, and compute device (agy write delegation test).
- Delegation tests passed: agy read-only, Codex write, agy write.
- Vendored `ChatIntent`, `StrictModel` and `parse_date` from PantryPilot `feature/v1` (commit d458ecc) into `src/pantry_pilot_models/vendor/pantry_pilot/`, with attribution headers; added `pydantic>=2.14` and 26 tests for valid and invalid intents.

## In progress

- None.

## Next

1. Define the intent dataset JSONL format and record it in `DECISIONS.md`.
2. Write reward functions with unit tests.
3. Generate ~1,000 intent examples; hand-review ~200.

## Pitfalls

- `ChatIntent` requires `date`, `meal` and `recipe_id` keys even when null; a model output that omits them is invalid. Keep this in mind for the data format and rewards.
- The vendored `calendar.py` keeps only `parse_date`; timezone helpers were left out because `ChatIntent` does not use them.

## Blockers / open questions

- Confirm that the Google AI Pro trial includes Colab compute units.
- Waiting for the instructor's reply about reusing the team project.
