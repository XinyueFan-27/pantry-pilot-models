# Project Plan

Individual final project for Deep Learning and AI. Due 2026-12-23.
`AGENTS.md` holds the rules, `STATUS.md` the current state, `DECISIONS.md` the choices made.
This file holds the timeline and where each kind of work runs.

## Where work runs

Default: **local first**. Write and run code on the Mac, check it with `uv run pytest`, and
push to GitHub only after it works locally. Colab is used only where a GPU is needed.

| Work | Runs in | Why |
|---|---|---|
| Code, tests, scripts (default for everything) | Local Mac (Claude Code) | Run and verify before pushing |
| Anything needing API keys (data generation, judges, GLM baseline) | Local Mac | `.env` exists only locally and is never pushed |
| Tasks delegated to Codex or Antigravity | Local Mac (Claude Code + cc-suite) | The CLIs and their logins are only on the Mac |
| Local data or Mac inference (DistilBERT baseline, demo) | Local Mac | Data and MPS are local |
| SFT / GRPO / DPO training, large-model inference | Google Colab | Only Colab has a GPU |
| Planning, explanations, reviews | Claude Projects main conversation | The hub |
| Side stream: pure-code modules that touch no main-stream files (e.g. reward functions + tests) | Cloud thread (Claude Projects) | Uses parallel time; lands through a PR that is pulled and tested locally before merge |

Rule of thumb: the Mac is the main stream and the final check, the cloud writes side modules,
Colab trains the models. Nothing is merged into `main` before it passes locally.

## Parallel work rules

1. At most two streams at once, split by module. One module belongs to one stream at a time.
2. **Main stream (local Mac):** work that needs API keys, data, or a human check, such as
   data generation, baselines and evaluation runs.
3. **Side stream (cloud thread):** pure code only, in modules the main stream is not
   touching. It opens a PR; pull the branch locally, run `uv run pytest`, then merge.
4. **While Colab trains:** use the local stream to write evaluation code or the next
   sub-task's code.
5. Every task gets its own branch from an up-to-date `main`. Verify locally before merging.
6. Sync ritual: start of day `git switch main && git pull`; push only verified work;
   `git pull` after merging any PR and before opening a Colab notebook.

## Agent allocation

Subscriptions: Claude Pro, Codex (ChatGPT Plus), Antigravity (Google AI Pro). Claude Code
assigns each task; Melody can override.

| Agent | Takes | Examples |
|---|---|---|
| Claude Code (orchestrator) | Planning, splitting tasks, reviewing every diff, hard or cross-module problems, commits | Data contracts, reward design, debugging training, final review |
| Codex | Well-specified code plus tests | Reward functions, harness, validators, metrics, eval runner |
| Antigravity (agy) | Large or long-running work | Data-generation scripts, Colab notebooks, plotting, demo gateway, docs and README drafts |

Rules:
1. Every delegated task uses the delegation template below and has a clear done-when check.
2. Claude Code keeps its own turns short (plan, delegate, review) to save Claude Pro usage.
3. If one agent hits its limit, the other delegated agent takes its tasks; Claude Code takes
   them only when both are limited.
4. Log each delegation in `DEV_LOG.md` (tool, task, outcome, limit hits) for the report.
5. Intent data is generated through Claude Code on the Claude Pro subscription (D-010), so
   it competes with orchestration for Claude Pro usage; schedule batches around its usage limits.
   Coaching data and DPO labels use the Claude API or the Gemini API (decide by 12/16; open question
   in `STATUS.md`).

## Timeline

Side-stream items are suggestions; any of them can move to the main stream.

| Date | Main stream: local Mac (keys, data, runs, checks) | Side stream: cloud thread (pure code, via PR) | Colab |
|---|---|---|---|
| 12/11 | Vendor ChatIntent (done, PR #1); define intent JSONL format; set up `.env`; check Colab units | Reward functions + tests; harness skeleton | |
| 12/12 | Generate intent data via Claude Code in batches (D-010); hand-review ~200 as the test split (D-011) | Rule baseline; metrics module | |
| 12/13 | Run baselines (DistilBERT via Codex, zero-shot Qwen, GLM) | Eval runner; Colab training notebooks | Smoke test |
| 12/14-16 | Pull results; run evaluation; start coaching data pipeline early if time allows; decide Claude API vs Gemini API for coaching labels (by 12/16) | Reward-ablation configs | Intent SFT then GRPO |
| 12/17 | Generate coaching data; download SemEval sets; calibrate judges | USDA lookup; safety filter; judge calibration code; labeling page | |
| 12/18-19 | Claude-judge preference pairs; human calibration labels | Plotting scripts | Coaching SFT then DPO; open-model judge |
| 12/20 | Judge-panel evaluation; objective metrics | Result figures | Large-model inference |
| 12/21 | Demo in the PantryPilot UI via a local MLX gateway (D-023, replaces Gradio); RAG evidence (D-024) | | |
| 12/22-23 | Fresh-clone run check; write the report (by hand); final push | README draft | |

Fallback: if GRPO is not working by 12/16, keep SFT as the main result and report GRPO as a
preliminary experiment.

## Report outline

Draft structure for the final report (written by hand, 12/22-23). Each item names the result
or file it draws on.

1. **Problem and setting**: PantryPilot is an LLM diet-planning agent; this project replaces two
   of its hosted-LLM calls (intent parsing, coaching reply) with post-trained small models.
   The agent's orchestration stays in PantryPilot's code.
2. **Data**: 1,000 intent examples (D-010, D-011, D-013; prompts in `data_gen/prompts/`),
   validation and dedup, test split reviewed by hand; coaching data and preference pairs.
3. **Methods**: SFT then GRPO with deterministic rewards (intent); SFT then DPO (coaching).
4. **Baselines and evaluation**: rules, DistilBERT, zero-shot, hosted GLM; quality,
   invalid-output rate, latency, cost; judge panel and its calibration (D-012). Report intent
   results with and without constrained decoding (JSON schema): without it shows what the
   model learned, with it shows deployed behavior.
5. **Results and error analysis**: per-action and per-tag accuracy; categorize the `clarify`
   cases in the test set by reason (off-topic, constraint change, multi-intent, not in catalog,
   long-ago history).
6. **Limitations**: closed action set. `ChatIntent` has no field for standing preferences
   such as "no turkey this week", so any model (large or small) drops them or asks back with
   `clarify`. Small models are less robust to out-of-distribution phrasing.
7. **Future work**:
   - Cascade / routing: the small model handles the five supported actions; `clarify`,
     validator failures or low confidence fall back to a large-model agent with open tool use.
     Estimate the fallback share from the test set and the resulting cost and latency savings.
   - Treat the `clarify` breakdown as a demand signal for new interfaces (for example an
     `exclude_ingredient` action), each needing a schema field, backend code and training data.
   - Multi-step tool use by small models is not attempted: errors compound across steps.
8. **Coding agents**: how Claude Code, Codex and agy were used (`DEV_LOG.md`).

## Delegation template

```
Read AGENTS.md first.
Task: <one sentence>
Scope: only <files or folders>, plus STATUS.md. Do not change other files, install
packages or commit.
Done when: `uv run pytest` passes.
```
