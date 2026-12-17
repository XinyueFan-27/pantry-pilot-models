# Decisions

Add an entry whenever a design choice is made. Do not reverse an entry without adding a
new one that explains why.

## D-001 Separate individual repository (2026-12-10)
All new work lives in `pantry-pilot-models`. PantryPilot (team project) is prior work;
copied code goes under `vendor/` with attribution.

## D-002 Two sub-tasks with different methods (2026-12-09)
Intent parsing uses SFT + GRPO because correctness is verifiable by the app's validators.
The coaching persona uses SFT + DPO because humor has no verifiable reward.

## D-003 Models (2026-12-09)
Qwen, about 1.5-2B for intent parsing and about 4B for coaching, trained with LoRA/QLoRA
(TRL/Unsloth) on Colab.

## D-004 Baselines (2026-12-09)
Keyword rules, fine-tuned DistilBERT, zero-shot Qwen, a prompted large LLM, and hosted
GLM-4.7-flash / flashx.

## D-005 Judges (2026-12-09)
Claude generates data and labels DPO preference pairs. The evaluation panel uses three
judges from other providers (Gemini, an OpenAI model if needed, an open model on Colab),
calibrated first against SemEval-2021 HaHackathon and SemEval-2020 Humicroedit human
ratings. Inter-judge agreement is reported with Fleiss' kappa.

## D-006 Language (2026-12-09)
Coaching replies are in English to match the app and the course audience.

## D-007 Coding agents (2026-12-10)
Claude Code orchestrates; Codex and Antigravity receive scoped tasks through cc-suite.
Each task runs on its own branch; a human reviews and merges.

## D-008 Intent dataset JSONL format (2026-12-11)
One JSON object per line:
`{"id", "split", "message", "context": {"today", "plan"}, "target", "meta": {"batch", "generator", "lang", "tags", "reviewed"}}`.
- `target` is a full `ChatIntent` with all 10 keys in schema order; absent values are `null`.
- `context.today` (YYYY-MM-DD) varies across examples so relative dates have one answer.
- `context.plan` lists the planned meals (`date`, `meal`, `recipe_id`) so `replace` can name
  a recipe. Its fields must match the context PantryPilot sends to its LLM; check this when
  writing the generator.
- `split` is `train`, `val` or `test`. Test comes from dedicated batches (~200, all
  human-reviewed, D-011); examples are deduplicated across splits.
- `meta.lang` is `en`, `zh` or `mixed`. Edge-case tags are defined in the generation config
  (D-010), not in this format.
- Full files live in `data/intent/{train,val,test}.jsonl` (gitignored); ~20 examples go to
  `data/samples/` in git. The chat format for SFT is produced by a script, not stored.

## D-009 Reuse approved (2026-12-10)
The instructor approved building on the PantryPilot team project as prior work; teammates
were informed. New contributions are individual and kept in this repository.

## D-010 Intent data generation via Claude Code (2026-12-10)
The ~1,000 intent examples are generated with Claude through Claude Code (subscription), not
the API. Generation follows a plan in a config file (counts per action, edge cases,
mixed-language share). Each batch of ~100 is generated with a saved prompt in
`data_gen/prompts/batch_XX.md`, validated against `ChatIntent`, and deduplicated by script.
The report will name the Claude model version and point to the saved prompts.

## D-011 Human-verified test set (2026-12-10)
The ~200 examples reviewed by hand form the test split; every test example is human-verified.
Train and validation splits use Claude-generated labels that passed automatic validation and
may contain some noise. The test split is never used for training or prompt tuning.

## D-012 Judge calibration data (2026-12-10)
HaHackathon dev.csv (1,000 rows, 632 humorous, all rated) is used only to tune judge prompts.
test.csv (1,000 rows, 615 humorous, all rated; offense_rating on all rows) is used once to
report final judge-human correlations. About 300 items are sampled from test, stratified
across the humor_rating range, plus high-offense items to check offense detection. train.csv
is not used. Raw data stays in data/external/ (gitignored).

## D-013 Intent context matches PantryPilot (2026-12-11)
Amends D-008 so training prompts match what PantryPilot sends to its LLM
(`yc4704/pantry-pilot` feature/v1 d458ecc, `app/chat.py:76-104`). `context` becomes:
`{"today", "context_date", "timezone", "plan_version", "current_meals", "catalog", "history"}`.
- `current_meals`: the planned meals of `context_date` only, each `{"meal", "recipe_id",
  "title"}`; `[]` and `plan_version: null` when there is no approved plan.
- `catalog`: every non-archived recipe as `{"id", "title"}` (about 64 base dishes plus the
  user's own dishes); `recipe_id` in `target` must come from it.
- `history`: up to 8 earlier messages `{"role", "content"}`; may be empty.
- `message` is the raw user text. Some examples carry the meal-card prefix
  `For my dinner on YYYY-MM-DD (now <title>): ...` and are tagged `card_prefix`.
The other D-008 rules (target, split, meta, file locations) are unchanged.
- Labeling: `target.date` is never null. Use the date the message states; else the date
  from earlier in the conversation; else `context_date`. (Online, a null date falls back to
  `context_date`, which already tracks the last date discussed.) Off-topic or unsupported
  requests are `clarify`. The app's system instruction is reused verbatim for generation
  and training prompts; the catalog is in `data/samples/pantrypilot_catalog.json`.

Correction to D-008: `ChatIntent` has 9 keys (`action` plus 8 fields), not 10, so
`target` holds 9 keys in schema order.

## D-014 GRPO rewards and data format (2026-12-17)

Sum four deterministic rewards with weights `[1.0, 1.0, 1.0, 1.0]` in this order:
existing total reward (up to 1.0), grounding (-0.5 for a valid intent with an
invented recipe ID), date (+0.2 for an exact date match), and recipe (+0.2 for an
exact recipe ID match, including null). The three added rewards give zero for
invalid intents. A perfect grounded answer scores 1.4.

Each GRPO JSONL row contains `id` (string), `prompt` (shared chat messages),
`target` (JSON string in ChatIntent field order with Unicode preserved),
`allowed_ids` (sorted unique IDs from the catalog and non-null current-meal
recipe IDs), and `action` (target action). Export train and validation only.
The test split is never exported for GRPO.

GRPO uses beta = 0 (no KL term): with a LoRA model TRL's reference is the adapter-disabled base model, so a KL term would pull the policy back toward the zero-shot base instead of the SFT model. A low learning rate (5e-6) and a 150-step budget limit drift.
