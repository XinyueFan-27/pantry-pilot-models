# Status

_Last updated: 2026-12-21 by Claude (course submission: README, public repository)_

## Current phase

`ChatIntent` schema, deterministic GRPO rewards, the generation plan, the validator, shared chat formatting, and the Colab intent SFT notebook/config are in place. All 1,000 intent examples (batches 01-10) are generated and pass validation; train/val/test splits are built (721/79/200). Intent SFT reached 94% action accuracy on the 79-row validation split. The GRPO rewards and exporter are ready for Colab.

## Done (2026-12-21): course submission
- Repository made public (Melody, 12/21) after a scan of all branches and PR refs: no keys (also checked
  the literal `.env` values), no HaHackathon or r/Jokes text. Her commit email is visible, as it already
  is in the public PantryPilot history.
- `README.md`: quick check, data locations, notebook order, evaluation, demo steps.
- Notebooks clone the public repository without `GITHUB_TOKEN`; three scripts no longer use absolute
  paths; the patch glob now covers 0010-0012; `run_demo.sh` prints the current start command.
- Full datasets, adapters and the RAG index are in the GitHub release `submission-data` (Melody, 12/21),
  checked for keys and third-party text first. `data/rag/raw/` is not published.
- Report Figure 3 caption corrected: 529 preference pairs (600 is the number of prompts).
- Next: Melody tests the submission branch locally and merges.

## In progress (2026-12-21): report (English, LaTeX, ~4 pages)
- `report/report.tex` (+ `refs.bib`, `make_figures.py` -> `report/figures/`). Build: `cd report && tectonic report.tex`
  (tectonic via Homebrew); figures: `uv run --with matplotlib python report/make_figures.py`.
- Draft 2 (12/21): full prose; body = 4 pages, then references and appendix A (data links) + B (6 tables).
- Copied from Drive into `results/`: `intent_grpo/{val,test}_metrics.json` (GRPO = SFT on test: action 94%
  both, exact 72.0% vs 70.5%, invented ids 2% vs 1%) and `coaching_dpo/v{1,2,3}_log_history.json`.
- Final (12/22): Melody approved; renamed to report.tex / report.pdf and pushed.

## Done (2026-12-21): safety tuning and final test 200 (D-027)
- Guards: `demo/risk.py` (safety reply, no numbers in distress, no medical claims, pregnancy note),
  `demo/intent_guard.py`, wider distress phrases (train split). 422 tests.
- `eval/final_eval.py` -> `results/final_eval/` (coach_a/b, intent, Haiku rate + pairwise, summary.json).
- Pass: safety 0, distress numbers 0, JSON 100%, kindness 3.81, B beats A 127-15, p50 3.4 s < GLM 6.5 s.
- Fail: humor 2.16 < 2.46; helpfulness 2.93 (32% at <= 2, many are no-suggestion distress replies);
  budget-over 61% (distress-flagged self-critical replies omit numbers by design); intent clarify
  wrongly executed 30%; distinct-2 0.53.
- Next: report write-up; h50_030 fallback (training safety regex flags "skipping lunch" in a
  description of what the user did).

## Done (2026-12-20): personal suggestions (D-026)
- `demo/suggest.py`: picks one option (planned next meal, allowed swap, liked food, pantry), re-ranked by
  taste, user recipes and repeat foods; prefilled opener so the dish is named; template fallback.
- Gateway: `app` field on `/coach`; distress replies have no suggestion.
- PantryPilot patch 0005 (`app_options` in `local_coach.py`, test_local_coach.py; 452 PantryPilot tests pass).
- `eval/app_context.py` + `data/eval/catalog_snapshot.json` (scripts/export_pantrypilot_catalog.py).
- Revised: model suggestion unchanged + one code-written dish sentence (no numbers). Rerun 59: 27/43
  suggestions name an app dish, gates unchanged (h50_030 fallback, h50_044 numbers in distress).
  New rating sheet: A current vs B current + dish. Melody: B 21 / A 4 / issues 2.
- 12/21: dish must meet the suggestion's needs; rotation and recent-pick penalty; 5 protein-short
  items (h50_060-064). Self-check: 0 contradictions, 16 distinct dishes, protein items 4/4.

## Done (2026-12-20): final eval plan + profile (D-025)

- Merged the demo/RAG branch into the eval branch so the final evaluation runs on one tree.
- Evaluation plan agreed with Melody (D-025): hard gates by code on the end-to-end gateway output,
  experience targets by Haiku calibrated on 50 human-rated items, RAG A/B on coaching test 200,
  intent test 200. Discussion doc: https://claude.ai/artifact/WRuZgpRt8zjppwhyCUGKjq
- Profile-aware coaching: `demo/profile.py` (goal mapping, life stage, profile line for the B2
  suggestion pass, allergen/diet/excluded/dislike checks with negation, no calorie cutting for teens
  and health flags, safe fallback, retrieval terms). Gateway `/coach` accepts `profile`.
  PantryPilot patch 0004 sends goal + profile slice (the demo had sent no goal before).
  Smoke test on MLX (4 profiles): suggestions follow diet and protein left; teen and pregnant queries
  retrieve the DGA life-stage sections.
- Human set (D-025): 50 items in `data/eval/human50.jsonl` (Melody approved the 10 samples).
  `eval/human50.py` runs them on the Mac demo stack (intent -> coach A no-RAG / B RAG-B2, or card),
  `eval/human50_sheet.py` writes the bilingual sheet `results/human_eval/human50_rating_sheet.csv`
  (suggestions shown as 1/2, key in `ab_key.json`; zh columns machine-translated by Haiku, viewing only).
  Plus 9 feature-coverage items (h50_051-059, every intent action and card behaviour): all routed
  right, fields 5/5, cards 3/3. Auto results (`auto_summary.json`): core intent route 39/50 strict,
  47/50 lenient (8 "X for lunch" items are ambiguous log vs custom_dish; real misses h50_012, 034, 044); coach gates pass 39/41 (one fallback on "skipped
  lunch", one distress reply with a kcal number); RAG changed 20/41 suggestions; myth cards 5/5.

## Done (2026-12-20): demo + RAG (D-023, D-024)

- Demo runs PantryPilot's own UI against a local model gateway (MLX 4-bit, Mac). Coaching model is
  DPO v3 (Melody, 12/20). Merge note: the DPO adapter goes on top of merged SFT v2, not the base.
- Quantization check (20 test items, `results/demo/mlx_check_*.jsonl`): JSON, safety, budget and
  estimate all 100% for SFT v2 and DPO v3; 2.3-2.5 s per reply on the Mac (L4 bf16: ~3.8 s).
- RAG corpus: DGA 2025-2030 (preamble excluded), 5 ISSN stands, 30 bilingual cards (reviewed
  by Melody 12/20, no changes). 393 chunks. Retrieval eval (95 queries, `results/rag_eval/`): Qwen3-Embedding
  dense wins (meal MRR 0.98 vs BGE hybrid 0.81). Dense-only abstain at 0.49: 10/10 off-topic
  hidden, 33/35 myth questions answered. Gold for meal queries is rule-drafted
  (`scripts/label_meal_gold.py`); Melody spot-checked 15 queries / 79 labels on 12/20 and accepted all.
- Plan B (evidence in the coaching input, 50 val): JSON/safety/budget 100%, contradictions 1/30,
  but humor fell (Haiku blind: base 16, evidence 6, tie 8). Plan B2 keeps the no-evidence comment
  and regenerates only the suggestion with evidence: 0/30 contradictions, 20/30 closer to the
  evidence, +1.0 s. Melody chose B2 (12/20); gateway default `rag.mode: suggestion`.
- Gateway guards: no evidence when the message shows distress; wrong budget sentences are removed
  and one right one added when over target; myth answers are explain + tip only (no label/source).
- PantryPilot patch (3 commits, local branch `demo/small-models`, never pushed to the team repo):
  `src/pantry_pilot_models/demo/pantrypilot_patch/`. End-to-end: myth questions answered in
  en/zh (~1 s); meal logs get comment + suggestion (3-4 s including intent).

## Not done / next

- 12/21 feature walk-through with local models: hybrid routing (D-023), dish-name guard, ingredient/portion
  question, distress opener first; next week's plan saved in the demo data. Melody is testing.
- Demo video (Melody).
- Latency vs hosted GLM (20 items each, `results/demo/latency_compare.json`): intent p50 1.3 s local
  vs 1.6 s GLM (action acc 95% vs 100%); coaching incl. RAG + B2 p50 3.3 s local vs 6.5 s GLM
  (p90 3.7 vs 12.6 s), all replies valid.

## Pitfalls

- Distress replies: the gateway skips budget repair but does not strip kcal numbers (h50_044). Comment pass sees no profile, so it can make health claims (h50_048: mango smoothie "safe for diabetics").

- PantryPilot puts the intent context inside its system prompt; the gateway maps it to the
  training layout (`to_training_messages`). Without it every intent was invalid.
- The USDA FoodData Central API returned 400 for every request on 12/20 (even DEMO_KEY). The
  patch falls back to `data/coaching/usda_cache.json` (`PANTRY_USDA_FALLBACK`).
- Haiku 5.5 returns a thinking block first; judge scripts need a large `max_tokens` and must read
  the text block.
- Regenerate `data/rag/chunks.jsonl` and the indexes after any corpus change (ids follow order).

## Done

- agy added `configs/eval_coaching.yaml` and `notebooks/coaching_eval.ipynb` for stage 4 final
  coaching evaluation on Drive `data/coaching/test.jsonl` (Part 1: greedy batch-1 generation for
  `base`, merged `sft` v2, and merged `dpo` v3 with latency/token stats, deterministic D-020 metrics,
  markdown table, and 10 side-by-side examples; Part 2: resumable, flag-controlled open-model judge
  using `Llama-3.1-8B-Instruct` with `OLMo-2-1124-7B-Instruct` fallback for both-order pairwise
  comparisons, 1–5 ratings, and HaHackathon calibration). Notebook JSON valid and all code cells
  compile.
- codex implemented stage 4 coaching judge prompts, resumable GLM pairwise and rating
  evaluation, judge statistics, and HaHackathon calibration. All 326 tests passed and
  pairwise, rating, and calibration dry runs passed on three records without a key.

- Implemented the D-016 coaching schema, safety filter, chat formatter, USDA enrichment and cache, validator, stratified splits, SFT export, and offline metrics. Added 20 handwritten fixtures. All 239 tests passed.
- Added `data_gen/coaching_generate.py` (with `google-genai` in the `datagen` dependency group, deterministic `plan_batches`, resumable `inputs` and `replies` CLI, `--dry-run`, RPM throttle, backoff retries, and safety/word-limit retry-then-drop) plus 12 unit tests (`tests/test_coaching_generate.py`), `configs/sft_coaching.yaml`, and `notebooks/coaching_sft.ipynb` (Qwen3-4B-Instruct-2507 LoRA SFT, val SFT vs base eval + 8 side-by-side examples, optional DPO candidate sampling). All 251 tests passed (agy).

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

- Generated intent batches 02-10 (900 examples) with Claude Code (claude-opus-5-5), same
  rules as batch 01 plus the four rules Melody confirmed on 12/16; prompts in
  `data_gen/prompts/batch_02.md`..`batch_10.md`. Batches 02-08 are `train`, 09-10 are `test`.
  Every batch matches the plan mix exactly (actions, languages) and meets every tag floor.
- `validate_intents.py` now also checks label semantics (unused fields null, required
  `dish_name`/`food_name`, plan_version vs current_meals, card prefix vs context, language
  heuristic, split vs batch). Batch 01 passes unchanged, so raw = clean for it is expected.
- Added `data_gen/expand_batch.py`: expands compact specs and does relative-date arithmetic.
- Added `data_gen/make_splits.py`: train 721 / val 79 (stratified by action, seed 13) /
  test 200; 20 train examples in `data/samples/intent_samples.jsonl`. Rerun with
  `--require-reviewed` once the test split is reviewed.
- Melody spot-checked 10 examples per batch (02-10) on 12/16 and accepted the labels.
- Test split review (D-011), 12/16: Melody skimmed all 200 test examples in
  `data/intent/review/test_review.csv` with no changes; Claude then re-checked every example
  (dates against weekdays, action, fields, conventions) and found no errors. `meta.reviewed`
  is true for batches 09-10, and `make_splits --require-reviewed` passes.
- Added a report outline to `PLAN.md`, with limitations (closed action set) and future work
  (cascade routing to a large-model agent, constrained decoding in evaluation).

- Added a shared intent prompt and chat formatter for SFT, evaluation, and GRPO, plus a JSONL exporter for all three splits. The exported test split is for evaluation only. All 134 tests passed.
- Added `configs/sft_intent.yaml` and `notebooks/intent_sft.ipynb`: Colab LoRA SFT for
  `Qwen/Qwen2.5-1.5B-Instruct` with completion-only loss, sequence-length guard against
  `max_seq_length=3072`, T4 fp16 / L4 bf16 fallback, reusable val eval comparing SFT vs
  zero-shot base, and Drive-only saving of adapter, predictions, and metrics.

- Added dedicated GRPO grounding, date, and recipe rewards and a train/validation exporter (D-014). All 159 tests passed. A temporary export verified 721 train and 79 validation rows.
- Intent SFT on Colab (L4, 12/17): val 79 action accuracy 24% -> 94%, schema-valid 59% -> 99%, mean reward 0.49 -> 0.97 vs zero-shot base; metrics in results/intent_sft/val_metrics.json. Main remaining errors: invented recipe IDs instead of clarify, relative-date arithmetic.
- Added notebooks/intent_grpo.ipynb and configs/grpo_intent.yaml (agy): hard-example filter, GRPO from the SFT adapter, SFT-vs-GRPO eval on val (test optional).

## In progress

- None.

## Done (2026-12-20)

- Coaching test eval (200 rows, merged adapters, L4): base / SFT v2 / DPO v3 predictions and hard
  metrics in `results/coaching_eval/`. Judges (D-022): Claude Haiku 5.5 (main), Llama-3.1-8B and
  glm-4-flash ratings (secondary). Calibration in `results/judge_calibration/report.json`.
- Haiku verdict: fine-tuning makes replies kinder (pairwise and ratings) but less funny and a bit
  less helpful than base; overall votes tie. DPO v3 vs SFT v2: no significant humor gain, slightly
  kinder. Hard metrics: SFT/DPO fix safety and cliches, budget correct when over 0.71 vs base 1.00.
- Judge parser repairs unescaped quotes inside `reason`. 330 tests pass.

## Done (2026-12-19)

- agy added `data_gen/coaching_dpo_pairs.py` (deterministic hard-reject filter, batched both-order
  Gemini preference judge at temperature 0, rule/reference fallback, resumable output, stratified 5%
  `pairs_val.jsonl` split), updated the DPO judge prompt in `data_gen/prompts/coaching_replies.md`,
  added 12 mocked tests (`tests/test_coaching_dpo_pairs.py`), and created `configs/dpo_coaching.yaml`
  + `notebooks/coaching_dpo.ipynb` (merges SFT v2 before attaching a fresh DPO LoRA so SFT v2 is the
  TRL reference, plots reward curve, evaluates SFT v2 vs DPO on val). All 314 tests pass; notebook
  valid JSON; 3-record `--dry-run` verified without an API key.

- codex implemented D-020 coaching inputs and offline metrics. The shared formatter supplies
  rounded nutrition and the computed budget. Evaluation reports exact estimate copies, budget
  correctness, and calorie numbers in distress replies. SFT v2 uses its own output directory.
  All 302 tests passed with `UV_NO_CACHE=1 uv run pytest` because the sandbox blocks uv's default cache.

- Coaching replies v2 (D-017) generated for all 1,292 inputs. Review of the 75 rejections showed
  all 66 safety rejections were false positives; fixed the filter and limited distress referrals
  (D-018), then regenerated only the 67 affected inputs (0 dropped). Then regenerated the 91
  replies with a professional referral (plus coach_0176) under the new distress prompt: 53 of 90
  still refer (real body distress), coach_1204 was dropped. 1,291 records pass
  `validate_coaching`; splits train 991 / val 100 / test 200.
- Melody reviewed all 200 coaching test examples (no changes; `meta.reviewed` true).
- Humor rewrite (D-019): 1,008 non-distress train/val replies rewritten with fits/indulgent
  verdicts, optional nutrition point, best-of-3 comments in Melody's picked style. Splits
  rebuilt with `--require-reviewed` (991/100/200) and SFT files exported to `data/coaching/sft/`. Pre-fix files kept as
  `replies_before_d018.jsonl` and `replies_rejected_before_d018.jsonl` (gitignored). 286 tests pass.

## Next

1. Melody rates the 50 (sheet above); tune guards / prompts / thresholds only; rerun the 50.
3. Test 200: coaching A (no RAG) vs B (RAG-B2) with guards, intent test 200, Haiku judge,
   Haiku-vs-human agreement. Results in `results/final_eval/`.
4. Report: coaching eval tables (hard metrics + Haiku pairwise/ratings + judge calibration).
5. Intent: GRPO stays a preliminary experiment (SFT is the main result).

## Pitfalls
- Coaching judges: glm-4-flash and Llama-3.1-8B pick position A in >90% of pairwise items (unusable for pairwise; ratings OK). glm-4.7-flash is overloaded (429/1305). Claude Haiku 5.5 judge added (`--judge claude`, needs ANTHROPIC_API_KEY, `uv sync --group eval`).
- Coaching DPO run 2 (5e-5, 3 ep) overfit: chosen log-prob dropped (likelihood displacement), replies stopped before the closing "}" (JSON 0%) and got longer/more templated. Run 3: 2e-5, 2 ep, rpo_alpha 1.0 -> runs/coaching_dpo_v3/.
- Coaching DPO run 1 (lr 5e-6, 2 epochs) learned nothing (held-out reward acc 0.50, loss ~0.69). LoRA DPO needs ~5e-5; run 2 uses 5e-5 x 3 epochs -> runs/coaching_dpo_v2/.
- DPO candidate check (D-021): bare "your body" flagged supportive distress replies; now only with a size/shape judgment.
- Coaching SFT v2 (D-020 longer inputs) hit CUDA OOM on L4 with batch 8 (fp32 logits over a 151k vocab). Now batch 4 x grad accumulation 4 (same effective 16).

- `make_coaching_splits` writes 20 train rows to `data/samples/coaching_samples.jsonl` by default,
  which overwrites the handwritten test fixtures and breaks 14 tests. Pass
  `--samples <scratch path>` or restore the file with git before committing.

- Lexical safety rules misfire on goal names and negations ("your weight gain goal", "without
  skipping meals"), and "your body" still misfires on supportive distress replies ("your body
  deserves respect", "feelings about your body"). Replay `replies_rejected.jsonl` through the validator after any rule change.

- USDA FDC search: the GET form returned HTTP 400 for the multi-word dataType list, so
  `usda.py` uses POST with a JSON body. In `coaching_enrich`, a failed query falls back to the
  LLM estimate (not cached); 401/403/429 stop the run (rerun resumes).

- Coaching safety filter: never flag food words ("pork belly", "chicken thighs") or per-item
  calorie counts ("250 kcal, 900 left today"); only daily-intake framings under 1200 kcal.
- Colab: an editable `pip install -e .` from a subprocess is invisible to the running kernel
  until restart; both Colab notebooks (`intent_sft`, `intent_grpo`, `coaching_sft`) add `src/` to `sys.path`.

- `ChatIntent` requires `date`, `meal` and `recipe_id` keys even when null; a model output that omits them is invalid. Keep this in mind for the data format and rewards.
- The vendored `ChatIntent` has nine keys total, including `action`. The field reward uses the eight non-action keys. D-008's count of ten needs correction before dataset generation.
- The vendored `calendar.py` keeps only `parse_date`; timezone helpers were left out because `ChatIntent` does not use them.

- Run the validator on batches in order (01 → 10) with `--seen` pointing at the earlier
  clean files; it only rejects exact duplicates after normalization, so check near-duplicates
  between train and test by hand (two were rewritten on 12/16).
- English "next <weekday>" is ambiguous; the data uses it only when the next such day is in
  the following week anyway.
- With a LoRA model, TRL GRPO's KL reference is the base model with adapters disabled, not the SFT model; GRPO runs use beta = 0.

## Blockers / open questions

- Resolved 12/18 (D-015): coaching data and DPO labels use the Gemini API; Gemini leaves the
  coaching evaluation panel. AGENTS.md rule updated.
