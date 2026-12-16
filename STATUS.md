# Status

_Last updated: 2026-12-16 by Claude (merged main into the intent rewards branch)_

## Current phase

`ChatIntent` schema, deterministic GRPO rewards, the generation plan and the validator are in place. Batch 01 is done; the remaining intent batches are next.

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
- Intent context aligned with PantryPilot's real LLM input (D-013).
- Generation plan `configs/intent_generation.yaml` and first prompt `data_gen/prompts/batch_01.md`
  (with PantryPilot's verbatim system instruction; catalog in `data/samples/`).
- Added `data_gen/validate_intents.py`: per-record format checks (D-008, D-013), cross-batch dedup,
  mix report against the plan; writes `data/intent/clean/`. 18 tests; added `pyyaml`.
- Colab confirmed: Google AI plan, 200 compute units (valid 90 days), background execution included.
- Local .env set up with HF_TOKEN and ZHIPU_API_KEY (gitignored); HF_TOKEN also stored in Colab Secrets.
- Batch 01 generated locally (100 records in `data/intent/raw|clean/batch_01.jsonl`, gitignored);
  Melody spot-checked 10 and confirmed the labeling rules (2026-12-16).
- HaHackathon downloaded to data/external/hahackathon/ (gitignored, not redistributed).

## In progress

- None.

## Next

1. Generate the remaining ~900 intent examples via Claude Code (9 batches of ~100) with the
   same labeling rules; validate each batch with
   `uv run python -m pantry_pilot_models.data_gen.validate_intents data/intent/raw/batch_NN.jsonl`.
2. Hand-review ~200 examples as the test split.

## Pitfalls

- `ChatIntent` requires `date`, `meal` and `recipe_id` keys even when null; a model output that omits them is invalid. Keep this in mind for the data format and rewards.
- The vendored `ChatIntent` has nine keys total, including `action`. The field reward uses the eight non-action keys. D-008's count of ten needs correction before dataset generation.
- The vendored `calendar.py` keeps only `parse_date`; timezone helpers were left out because `ChatIntent` does not use them.

## Blockers / open questions

- Coaching data and DPO preference labels: decide before 12/16 whether to use the Claude API
  or the Gemini API (paid with Google Cloud credits). If Gemini labels training data, the
  evaluation panel becomes GPT, Claude and an open model.
