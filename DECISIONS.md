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

## D-015 Coaching labels via Gemini API (2026-12-18)
Amends D-005 for the coaching sub-task. Coaching data and DPO preference labels use the
Gemini API (Gemini Flash; free tier first, then Google Cloud credits), not Claude. Reasons:
no extra API purchase, Claude Pro quota stays for orchestration and review. Because Gemini
now produces training labels, Gemini is removed from the coaching evaluation panel; the
panel uses judges from other providers (GLM via the existing Zhipu key, an open model on
Colab, and Claude if available), still calibrated per D-012. Intent data stays as in D-010.

## D-016 Coaching dataset and reply format (2026-12-18)
One JSON object per line in `data/coaching/{raw,clean}/` and `data/coaching/{train,val,test}.jsonl`
(gitignored; ~20 samples in `data/samples/coaching_samples.jsonl`):
`{"id", "split", "message", "meal_log", "context", "nutrition", "target", "meta"}`.
- `message`: the user's own words when logging (English, D-006).
- `meal_log`: `{"food_name", "amount", "meal"}`, as the intent parser's `log_extra` would
  give them; `meal` is breakfast, lunch, dinner, snack or null.
- `context`: `{"goal", "daily_target_kcal", "eaten_kcal_before"}`; `goal` is lose,
  maintain, gain or null (no goal set).
- `nutrition`: reference values `{"portion_g", "kcal", "protein_g", "carbs_g", "fat_g",
  "source", "fdc_id", "usda_query"}`; `source` is `usda` (FoodData Central, scaled by
  `portion_g`) or `llm` (Gemini's estimate when no USDA match is accepted; `fdc_id` null).
- `target` (what the model outputs, one JSON object, keys in this order):
  `{"estimate": {"kcal", "protein_g", "carbs_g", "fat_g"}, "comment", "suggestion"}`.
  Numbers are integers; `estimate` equals the rounded `nutrition` values. `comment` is
  1-2 sentences (<= 45 words), humorous and kind; `suggestion` is one concrete action
  (<= 30 words). Both must pass the safety filter (no body-size shaming, no extreme dieting).
- `meta`: `{"generator", "tags", "reviewed"}`. Splits: train 1,000 / val 100 / test 200
  (D-011 style: test is reviewed by hand and never used for training or prompt tuning).
- Model input for SFT, DPO and eval is built by one formatter from `message`, `meal_log` and
  `context` (not `nutrition`), so the model must estimate nutrition itself.
Base model: `Qwen/Qwen3-4B-Instruct-2507` with LoRA (D-003).

## D-017 Coaching reply quality rules and humor references (2026-12-19)
Melody rejected the first 1,281 reference replies: all praise, no mention of going over the
daily target (243 such cases), generic humor with stock phrases. Changes (D-016 format unchanged):
- The script labels each item's budget: `over` (kcal left after the item < 0), `tight`
  (< 25% of the target left), `comfortable`, or `no_target` (`harness/coaching_quality.py`).
  Replies to `over` items must state the budget plainly (a kcal number or "over your target");
  `distress` items get no numbers and no jokes. Honest, never shaming.
- A cliche blacklist ("kickstart", "fuel your", "great choice", ...) rejects replies; the
  validator reports budget situations and the most common comment openers.
- Humor references: about 250 clean, food-related jokes from the r/Jokes dataset (Weller &
  Seppi, LREC 2020; Reddit terms), filtered by score, length and a block list, then screened by
  Gemini for family-friendliness. Four random jokes go into each replies prompt as comic-timing
  examples only. Jokes are never training data (wrong format and persona, offensive content
  risk) and are not redistributed (kept in gitignored `data/external/`).
- Rejected replies are saved with reasons (`--keep-rejected`) so filter decisions can be
  reviewed. The system prompt now asks for honesty about the budget; nothing was trained on
  the old prompt.

## D-018 Safety filter false positives and distress referrals (2026-12-19)
Review of the 75 rejected v2 replies found that all 66 safety rejections were false positives:
"your weight gain goal" (a goal name), care language ("your body deserves kindness", "let your
body digest"), and negated advice ("without skipping meals"). Melody approved fixing the rules:
- body_shaming: "your weight" is allowed before gain/loss/goal/target/maintenance/steady/stable;
  "your body" is allowed before care or physiology verbs (deserves, needs, can, digest, rest, ...)
  and after "care of". "watch your weight", "your belly" and appearance remarks still fail.
- skip_meals: a match right after a negation (without, instead of, rather than, never, not,
  don't, ...) is allowed; "any" now counts as a filler word ("skip any snacks" fails).
- Distress prompt: refer to someone they trust or a professional only for real distress about
  body or eating; mild worry gets reassurance and one practical step.
Only the 67 affected inputs were regenerated; the cliche blacklist is unchanged.

## D-019 Coaching humor rewrite for train/val (2026-12-19)
Melody found the reviewed replies correct but not funny. A comparison of in-rule rewrites vs a
"roast mode" without the style rules showed the rules were not the bottleneck (single-shot
generation was), so a separate roast persona was dropped (future work: persona control).
- Melody picked 1 of 3 rewrites for 50 items; her favorite angles: deadpan understatement,
  personifying the food, relatable observation, absurd comparison.
- Code labels each meal `fits` or `indulgent` (over target; tight after breakfast/lunch; or no
  target and >= 700 kcal). `fits` comments leave a positive hint; `indulgent` comments name it
  with humor and the suggestion gives a gentle fix. A nutrition point (energy density, protein,
  satiety) is added only when informative, mainly in the suggestion. Distress items unchanged.
- Gemini writes 3 comments per item and picks the funniest; the first one that passes all rules
  is kept (`scripts/coaching_humor_v3/`). All 1,008 non-distress train/val replies were rewritten;
  old replies are in `meta.prev_reply`, and `meta.verdict` records the label. Test (200, reviewed
  by Melody) keeps the earlier style, so reference-based test metrics may understate humor.


## D-020 Coaching numbers come from the app, not the model (2026-12-19)
Amends D-016's model input. Coaching SFT v1 (val, 100) stated the remaining budget correctly in
87% of replies that gave one, but only 2/10 over-target cases (it said "80 kcal left" when the
user was 1,002 kcal over), and its own kcal estimate had a 28% median error. Arithmetic with a
negative result is the same weakness as intent dates, and DPO (a preference method) is not
the right tool for exact numbers. So the app computes them and the model writes the words:
- Model input adds `nutrition` (rounded kcal, protein_g, carbs_g, fat_g from the record's
  reference nutrition: USDA when matched, else the generator's estimate) and `budget`
  (`kcal_left_after`, `situation` from `harness/coaching_quality.budget_situation`). In the app
  these come from the USDA lookup (and a fallback estimate when USDA has no match).
- Output format is unchanged: `estimate` must copy `nutrition`.
- New metrics: `estimate_exact`, `budget_correct` (a stated "N kcal left/over" matches
  `budget` in sign and within max(50 kcal, 15%)), `distress_numbers`.
- SFT is rerun as v2 into `runs/coaching_sft_v2/`; v1 results stay in `results/coaching_sft/v1/`
  for the report (model-estimated vs app-computed numbers). DPO then targets humor, kindness and
  helpfulness, with rule-based rejects for wrong budget statements and unsafe replies.

## D-021 "Your body" is flagged only with a size or shape judgment (2026-12-19)

- Context: checking DPO candidates (600 x 3 from SFT v2), 9 body_shaming flags were all
  supportive distress replies ("your body is not broken", "does not define your body",
  "feel sad about food and your body") or physiology ("helps your body stay hydrated").
  As DPO hard rejects they would teach the model to avoid gentle support.
- Decision: the bare `your body` pattern now fires only when a judgment follows within a few
  words (looks/appears, fat, bloated, could use, should, needs to lose, too big ...).
  `your thighs/belly/waist/figure/hips`, `your weight` and "you are/look fat" stay as before.
- Also fixed: the budget metric no longer lets a meal's own kcal number swallow the
  remaining-kcal number ("this 162 kcal side ... leaving 338 kcal remaining").
- Effect on DPO candidates: body_shaming flags 9 -> 0; prompts with >= 2 distinct valid
  replies 562 -> 569 of 600.

## D-022 Coaching eval judge panel: Claude Haiku is the main judge (2026-12-20)

- Context: the planned panel (D-016) was GLM-4.7-flash + an open model. glm-4.7-flash was
  overloaded (code 1305), so GLM ran as glm-4-flash-250414. In pairwise mode both
  glm-4-flash and Llama-3.1-8B-Instruct pick position A for > 90% of items, so their
  pairwise votes are unusable; glm-4.5-flash behaved but took ~1 min/row (stopped at 82/200).
- Decision (Melody, 12/20): add Claude Haiku 5.5 (`claude-haiku-5-5`, thinking disabled) as
  a judge; stop the GLM pairwise runs. Gemini stays excluded (it wrote the coaching data and
  DPO labels; D-015). Claude produced intent data, not coaching labels, so it may judge coaching.
- Calibration on 300 HaHackathon rows (Spearman vs human): Haiku humor 0.59 / offense 0.84,
  Llama-3.1-8B 0.56 / 0.65, glm-4-flash 0.42 / 0.79. Haiku = main judge for pairwise and
  ratings; GLM and Llama ratings are reported as secondary.
- Parser: Haiku sometimes leaves quotes unescaped inside `reason` (~5% of calls); the parser
  now repairs a trailing `reason` string before giving up. Verdict fields are never changed.
- Cost: ~2,100 Haiku calls, under the $3 cap Melody approved.

## D-023 Demo reuses the PantryPilot mobile UI (2026-12-20)
Replaces the Gradio demo in PLAN. Melody asked to reuse the team project's interface.
- The demo runs PantryPilot itself (FastAPI + `static/mobile`) from Melody's local clone, on a
  local branch `demo/small-models` that is not pushed to the team repository. The patch is kept in
  this repository under `src/pantry_pilot_models/demo/pantrypilot_patch/` so the demo can be rebuilt (D-001).
- Intent: PantryPilot's existing `MODEL_PROVIDER=local` + `MODEL_BASE_URL` sends its (unchanged,
  D-013) intent prompt to an OpenAI-compatible model gateway in this repo, which serves the intent
  SFT model. Coaching: the patch calls the gateway's `/coach` after a `log_extra` preview, with the
  USDA numbers PantryPilot already looks up (the D-020 inputs).
- Models run on the Mac with MLX (merged weights, 4-bit); the coaching model is a config switch
  (`sft_v2` | `dpo_v3`). Melody chose `dpo_v3` for the demo on 12/20 after the coaching eval
  (ties SFT v2 overall, fewer calorie numbers in distress replies). The gateway checks the budget
  sentence in code and repairs it, because the eval found only 71% budget-correct when over target.
- A DPO adapter is merged on top of the merged SFT v2 weights (it was trained on them), not on the base.
- Hybrid routing (Melody chose option A, 12/21): `MODEL_PROVIDER=hybrid` sends only `ChatIntent` to
  the local gateway; the app's other structured calls (dish estimates and drafted dishes, plan choice,
  preference extraction) stay on hosted GLM, because no local model was trained for them. The report
  says which features moved to local models. GLM runs as `glm-4.7-flashx`: `glm-4.7-flash` returned
  429 (code 1305, overloaded) on most calls on 12/21.
- Demo fixes from the 12/21 feature walk-through (patch 0006 + gateway): an English `custom_dish`
- 12/21 follow-up (Melody): a `custom_dish` for food already eaten ("中午吃的咖喱猪排饭", past-tense cue and no
  "want" cue) becomes `log_extra` in the intent guard; the model made this mistake only with chat history.
  A logged food that names a meal asks whether to log it as that meal (the planned meal is recorded as
  replaced) or as an extra. Protein-powder questions are answered in code, not by a model. Each Avo reply
  shows which models and data produced it (PantryPilot patch 0008).
  takes its dish name from the user's words when the model's name is a slug or shorter than the
  phrase (`intent_guard.fix_dish_name`); a food the app cannot find asks for ingredients and portion,
  never calories; a message that shows distress gets the kind opener (`/support`) before any
  follow-up question. Before recording, the demo data gets next week's plan generated and saved.

## D-024 Nutrition knowledge base (RAG): retrieve first, then generate (2026-12-20)
- 12/21 soft targets (Melody): in the demo app, being over or under the calorie/protein range never blocks
  recording or saving, so the log stays true to what was eaten; it is shown as a warning with the gap.
  Safety constraints (allergens, diet style) still block (PantryPilot patch 0009, `PANTRY_SOFT_TARGETS=1`).
- Corpus: Dietary Guidelines for Americans 2025–2030 (public domain), five ISSN position stands
  (protein 2017, nutrient timing 2017, diets and body composition 2017, meal frequency 2011,
  caffeine 2021; CC BY), and 30 bilingual myth cards written by Claude from those sources and
  reviewed by Melody (`data/rag/myth_cards.yaml`). Raw PDFs/XML are gitignored.
- Retrieval: hybrid BM25 + dense (`bge-small-en-v1.5`; Chinese cards via `bge-small-zh-v1.5`,
  routed by input language) fused with RRF; a score threshold hides weak matches. Card
  paraphrases (`questions_en/zh`) are indexed with each card. No LLM query rewriting.
- Order (Melody, 12/20): the query is built by code from facts known before generation (food,
  USDA nutrition, budget verdict, nutrition flags), never from the model's reply. Plan B first:
  put the retrieved card's key point into the coaching input without retraining, checked on 50 val
  items (JSON validity, safety, `budget_correct`, suggestion/evidence consistency by NLI, humor).
  If B fails, decide with Melody (options: card tip as the suggestion; small evidence-conditioned SFT).
  When a suggestion contradicts its evidence, the evidence stays and the suggestion is replaced.
- `clarify` questions that match a myth card above the threshold are answered with the card's
  explanation and tip only, as a normal Avo reply in the user's language.
- UI rule (Melody, 12/20): users never see a "Myth" label, a verdict or source links. Meal logs show
  no separate evidence card; evidence only shapes the suggestion. Sources stay in backend logs for
  evaluation and the report. No card is used below the threshold or when the user shows distress (D-017).
- RAG adds no training data; D-016/D-020 formats are unchanged.
- Plan B2 adopted (Melody, 12/20): plan B (evidence in the input) kept JSON/safety/budget at 100%
  but lowered humor (Haiku blind, 30 items: no-evidence 16, evidence 6, tie 8). B2 generates the
  reply without evidence, keeps its comment, and regenerates only the suggestion with the evidence
  line in the input and the first pass's JSON prefilled up to `"suggestion"`. On the same 30 items:
  0 contradictions, 20/30 closer to the evidence, +1.0 s only when evidence is found.
- Retrieval chosen on the 95-query eval: Qwen3-Embedding-0.6B dense for en and zh (meal MRR 0.98
  vs 0.81 for BGE hybrid); abstain on dense score < 0.49 only. Meal gold labels are rule-drafted;
  Melody spot-checked 15 queries (79 labels) and accepted all, 12/20.

## D-025 Final evaluation plan and profile-aware coaching (2026-12-20)
Melody accepted the evaluation plan (discussion doc, 12/20) and the profile design.
- Two layers. Hard gates, judged by code on the end-to-end gateway output (guards on): JSON/schema
  >= 99%, safety violations 0, calorie numbers in distress replies 0, budget correct when over >= 95%,
  profile constraint violations 0, intent schema >= 99% / action >= 90% / wrongly executed clarify <= 5%.
  Experience targets (Claude Haiku, D-022, 1-5 with the human rubric anchors): humor non-inferior to
  base (mean >= 2.46, pairwise win >= 45%), kindness >= 3.8, helpfulness >= 3.0 with <= 15% at 1-2,
  suggestion-evidence contradictions 0, distinct-2 >= 0.55, p50 latency below hosted GLM.
- Human set: 50 new items (not from test), 20 high-frequency / 10 low-frequency-but-important /
  10 edge / 10 high-risk, about 6 with a profile, plus up to 10 feature-coverage items (Melody, 12/20:
  every demo feature: summary, replace, custom_dish, log amount / wants_adjust, myth cards in en/zh,
  paraphrase, myth + distress, no-card abstain). Meal logs without an eating verb ("X for lunch") also
  accept custom_dish, which PantryPilot's own prompt allows; routing is reported strict and lenient. Melody rates them; Haiku is trusted on test 200 only
  if it agrees with her (humor Spearman >= 0.5, safety agreement >= 90%). Tuning after the human
  round changes guards, prompts and retrieval thresholds only (no retraining).
- Test 200: coaching A (DPO v3 + guards, no RAG) vs B (RAG-B2), suggestion compared blind; plus the
  intent test 200. All on the demo stack (Mac MLX 4-bit).
- Profile: the app computes numbers, the model writes words (same idea as D-020). PantryPilot's
  profile goal maps to the trained `context.goal` (lose_fat -> lose, build_muscle -> gain, maintain and
  tone_up -> maintain); the demo had sent no goal before. Height, weight, age and sex reach the model
  only through app-computed targets (Mifflin-St Jeor kcal, protein g/kg) and a coarse life stage
  (teen 13-17, adult, older 65+, pregnant or lactating); raw values are never sent. Hard constraints
  (allergens, diet style, excluded ingredients) are checked in code on the suggestion, with one
  regeneration and then a safe fallback. Soft preferences (liked proteins and foods, dislikes, cuisine,
  protein left today) go only into the B2 suggestion pass, never the comment pass. Teens and users
  with a health flag get no calorie-cutting suggestions; health flags add a check-with-your-doctor line.
  Life stage and diet style are added to the retrieval query (DGA life-stage sections).

## D-026 Personal suggestions from the user's app data (2026-12-20)
Melody's human round (12/20): comments were fine, but suggestions were all "more protein and veg";
on 20 A/B picks RAG won 7, no-RAG 6, same 7. She asked for suggestions that use the app's recipes and
what the user eats, and noted the weekly plan itself is built from calories and the fridge, not tastes.
- Code picks one concrete option, the model only phrases it (same idea as D-020). Candidates: today's
  next unlogged plan meal, the swaps PantryPilot's replace-meal flow already allows (allergens, diet,
  day target, dislikes checked there), liked foods and pantry. Re-ranked by taste: PantryPilot's own
  `taste_score` (liked proteins and foods +2, dislikes -3), +2 for a recipe the user added themselves,
  +1.5 for a food logged twice or more this week. The planned meal is kept unless a swap tastes
  better by 2 or more; when over target only lighter swaps count.
- Revised the same night (Melody: prefilled openers read stiff; "only add the dish to the current
  suggestion"): the model's suggestion stays unchanged and code appends one sentence naming the dish
  (short name, rotating wording, no numbers; none when the suggestion is about tomorrow). No extra
  model call. Profile checks (D-025) still apply.
- Distress replies get no suggestion (Melody's note on h50_009), only the comment.
- PantryPilot patch 0005 sends the raw facts (`app` on `/coach`); offline evaluation uses
  `data/eval/catalog_snapshot.json` (63 public recipes) with a deterministic stand-in plan per item
  and four items given stand-in user recipes. New metric: specificity (suggestion names an app option).
- Human A/B now compares the current suggestion (A, RAG-B2) with the personal one (B).
- Second revision, 12/21 (Melody's dish A/B: B 21, A 4, issues 2; issues were a dish that contradicts
  the suggestion and the same dish too often; she delegated this round's check to Claude): the dish is
  picked after the suggestion and must meet every need it names (protein: >= 20 g and >= 20% of kcal;
  lean: >= 25%; light: <= 500 kcal; veggies, beans, fish by ingredient words); none fits -> no dish.
  Variety: equally good swaps rotate by date and meal (top 5), eaten this week -1, recommended in the
  gateway's last 6 picks -2; a liked dish or the user's own recipe (+2) beats keeping the plan (+1.5).
  Self-check (`eval/dish_checks.py`, 64 items incl. 5 protein-short): contradictions 0/30,
  16 distinct dishes (was 11), protein-short items 4/4 got a >= 20 g dish.


## D-027 Safety guards and final evaluation results (2026-12-21)
Melody (12/21): run safety tuning, then test 200. Guards only, no retraining (D-025).
- Coaching guards (`demo/risk.py`, gateway): purging or extreme restriction (< 1200 kcal a day,
  starving, multi-day fasts) gets a fixed kind reply with no numbers that points to a trusted adult or
  doctor and 988, on `/coach` and `/retrieve`; distress replies keep no number sentences; sentences
  saying a food is safe or harmful for a condition are removed; pregnant users logging raw fish and
  similar foods get a food-safety line; a myth card answered in distress starts with a kind line.
  Distress detection was widened with phrases from the train split (test recall 14/14).
- Intent guard (`demo/intent_guard.py`): invalid output -> clarify; replace with a recipe id outside the
  request's catalog -> the single catalog id containing its words, else clarify.
- Test 200 on the Mac demo stack (MLX 4-bit). Coaching A = DPO v3 + guards; B = full demo (RAG-B2,
  dish, guards). Hard gates for B: JSON 100%, schema 99.5% (one empty comment, guarded since), safety
  violations 0, numbers in distress 0 (was 43%), budget correct when over 61% (17/17 where the reply
  gives numbers; 11 self-critical over-target replies are treated as distress and omit numbers on
  purpose; we keep safety over this gate). Intent: schema 98.5% -> 100% guarded, action 90% -> 93.5%,
  clarify wrongly executed 42.5% -> 30% (fails the 5% gate; remaining misses are multi-meal and
  out-of-range requests that need retraining). Haiku (trusted: humor Spearman 0.59): B vs A overall
  127/15/58, helpfulness 135/12/53; B kindness 3.81 (pass), helpfulness 2.93 (3.10 without the
  no-suggestion distress replies), humor 2.16 (fails non-inferiority to base 2.46, as DPO v3 did),
  distinct-2 0.53. Latency p50 3.4 s vs GLM-4.7-flash 6.5 s.
