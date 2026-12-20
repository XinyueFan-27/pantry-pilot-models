# Development Log

Raw notes for the report's coding-agent section. One entry per session: tool, task,
outcome, time, and what worked or failed.

| Date | Tool | Task | Outcome | Notes |
|---|---|---|---|---|
| 2026-12-10 | Terminal (manual) | Install Codex CLI and agy | OK after fixes | Pasting a block with `#` comments into zsh runs them as commands; Node was missing; global npm install hit EACCES, fixed by setting the npm prefix to `~/.npm-global`. |
| 2026-12-10 | Codex CLI | `codex exec "say hi"` | OK | Refuses to run outside a git repo unless `--skip-git-repo-check` is passed (safety default). About 4.3k tokens for a one-line reply. |
| 2026-12-10 | Claude Code + cc-suite | `/cc-suite:init`, `/cc-suite:diagnose` | OK | Diagnose flagged `plugin_hooks` missing; its auto-fix script edits `~/.codex/config.toml` safely (TOML-validated, atomic write). |
| 2026-12-10 | agy (read-only) | Summarize project context | OK, 27s, Gemini 4 Neon (High) | Read AGENTS/STATUS/DECISIONS correctly; shared context works. |
| 2026-12-10 | Codex via cc-suite | `format_reward` + 3 tests | OK, gpt-6.2-sol medium | Sandbox blocks writes to `.git`, so the orchestrator committed; my task prompt contradicted itself; Codex chose a stricter JSON check (rejects NaN/Infinity). |
| 2026-12-10 | Claude Code | Edit AGENTS.md workflow | OK | Flagged two things my replacement text silently dropped (STATUS format, `[claude]` prefix) instead of applying it blindly. |
| 2026-12-10 | agy (workspace-write) | `scripts/check_env.py` | OK, Gemini 4 Neon (High) | Stayed in scope, did not install packages or commit; updated STATUS.md header but left stale In-progress items. |
| 2026-12-11 | Codex via cc-suite (workspace-write) | Intent reward functions + tests | OK, 64 tests pass, gpt-6.2-sol medium | Caught a spec error: `ChatIntent` has 9 keys, not 10, so field reward uses 8 non-action keys; flagged D-008's count. Sandbox hit a uv cache permission error, worked around with `UV_NO_CACHE`. Dropped the date from the STATUS header (fixed by orchestrator). cc-suite preflight needed `~/.npm-global/bin` on PATH. |
| 2026-12-16 | Claude Code (cloud thread, claude-opus-5-5) | Generate intent batches 02-10 (900 examples) | OK, 1,000/1,000 pass validation, 106 tests pass | Wrote compact specs and let a script expand the catalog and resolve relative dates, which removed weekday arithmetic errors. Added semantic checks to the validator; cross-batch dedup caught one duplicate ("嗯？" vs "嗯"), and a near-duplicate scan found two train/test pairs that were rewritten. The device VM has no Python 3.12, so tests ran in the cloud container. |
| 2026-12-16 | Claude Code (cloud thread, claude-opus-5-5) | Split script + report outline | OK, 111 tests pass | Melody's question about "no turkey this week" led to the limitations / future-work items (closed action set, cascade routing). |
| 2026-12-16 | Claude Code (cloud thread, claude-opus-5-5) | Re-check test split and mark reviewed | OK, 200/200 unchanged, 111 tests pass | Melody skimmed the review sheet; Claude re-checked every example. The review was a skim plus an AI re-check, not a line-by-line human edit; note this in the report. |
| 2026-12-17 | Claude Code (project thread) + Codex + agy | Intent SFT results, GRPO rewards and notebook | OK, SFT val action accuracy 24% -> 94% | Read SFT results from Drive. Delegated the GRPO rewards and exporter to Codex and the GRPO notebook/config to agy; reviewed both diffs. Review found that with a LoRA model TRL's KL reference is the adapter-disabled base, so beta was set to 0 (D-014). |

| 2026-12-18 | codex | Implement D-016 coaching data and evaluation pipeline | OK, 239 tests passed | USDA calls mocked, including cached misses and enrichment resume. Validator accepts the generator's null split before assignment. APE uses percent units and is undefined for zero reference kcal. |
| 2026-12-18 | agy | Gemini coaching generator (`coaching_generate.py`) + Colab coaching SFT notebook & config | OK, 251 tests passed, notebook valid JSON, `--dry-run` OK | Added `google-genai` under `datagen` group with lazy import. Used placeholder-safe template filling so literal JSON braces in prompt markdown stay intact; aligned D-016 records and metrics eval with Codex's parallel pipeline modules. |
| 2026-12-19 | codex | D-020 coaching inputs, budget metrics, and SFT v2 output path | OK, 302 tests passed | Reused the budget classifier and calorie-number detector. Ran pytest with `UV_NO_CACHE=1` because the default uv cache was inaccessible in the sandbox. |
| 2026-12-19 | agy | Coaching DPO preference-pair builder (`coaching_dpo_pairs.py`) + Colab DPO notebook & config | OK, 314 tests passed, notebook valid JSON, `--dry-run` OK | Reused `coaching_metrics.score_prediction`, safety, cliche, and Gemini helpers; ran forward and reversed judge batches in separate calls for position-bias checks; notebook merges SFT v2 before attaching a fresh DPO LoRA so SFT v2 serves as the TRL reference. |
| 2026-12-20 | codex | Stage 4 coaching judge panel and HaHackathon calibration | OK, 326 tests passed, three keyless CLI dry runs passed | Mocked GLM HTTP. Pairwise results save both position orders, and unparseable judge responses leave the item pending for resume. |
| 2026-12-20 | agy | Colab stage 4 coaching test-eval & open-model judge notebook (`notebooks/coaching_eval.ipynb`, `configs/eval_coaching.yaml`) | OK, 326 tests passed, notebook valid JSON, 12/12 code cells compile | Delete-and-reclone setup, merged `sft`/`dpo` batch-1 greedy test generation with p50/p95 latency and token stats, and resumable/flag-controlled open-model judge (`Llama-3.1-8B-Instruct` with `OLMo-2-1124-7B-Instruct` fallback) aligned with Codex's `judge_prompts` and CLI output schemas. |

## Observations to expand in the report

- Setup friction across three CLIs (auth, PATH, trust prompts) took about an hour.
- Codex's trusted-directory check and agy's Auto mode take different default stances on
  safety.
| 2026-12-16 | Claude Code (cloud thread, claude-opus-5-5) | Fix intent SFT notebook setup on Colab | OK, notebook JSON valid | First Colab run failed: private repo clone needed a token, and `pantry_pilot_models` was not importable after a subprocess editable install. Added secret instructions, a clear token error, `git pull` on rerun and a `sys.path` fix. |
| 2026-12-17 | Claude Code (cloud thread, claude-opus-5-5) | Port the Colab setup fix to `intent_grpo.ipynb` | 159 passed; all notebook code cells parse; GRPOConfig kwargs accepted by trl 0.23.1 | GRPO run hit the same `ModuleNotFoundError` as SFT. Added the `sys.path` fix, required `GITHUB_TOKEN` and `git pull` on rerun; includes the unmerged PR 9 commit for the SFT notebook. |
