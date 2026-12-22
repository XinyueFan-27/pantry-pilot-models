# pantry-pilot-models

Small post-trained models that replace two hosted LLM calls in PantryPilot, a diet-planning
agent. Individual final project for Deep Learning and AI, by Xinyue Fan.

**Report: [report/report.pdf](report/report.pdf)** (data sources and citations: Appendix A)

| Task | Model | Training |
|---|---|---|
| Intent parsing: chat message to structured `ChatIntent` JSON | Qwen2.5-1.5B-Instruct + LoRA | SFT, then GRPO with deterministic rewards |
| Meal coaching: a kind, funny comment and one suggestion | Qwen3-4B-Instruct-2507 + LoRA | SFT, then DPO |

The demo runs both models on a MacBook (MLX 4-bit) behind PantryPilot's own mobile UI, with
retrieval over nutrition guidelines and safety rules written in code.

## Quick check (no GPU, no API keys)

Needs [uv](https://docs.astral.sh/uv/); it installs Python 3.12 if missing.

```bash
git clone https://github.com/XinyueFan-27/pantry-pilot-models.git
cd pantry-pilot-models
uv sync
uv run pytest
```

The tests cover the schema, reward functions, data validators, metrics, safety guards and
retrieval. They use the samples in `data/samples/` and never call an API or download a model.
The demo gateway tests need extra packages and are skipped without them; to include them, run
`uv run --group demo pytest`.

## Repository layout

| Path | Contents |
|---|---|
| `src/pantry_pilot_models/data_gen/` | Data generation, validation, splits, exports; prompts in `prompts/` |
| `src/pantry_pilot_models/harness/` | Chat formats, reward functions, safety filter |
| `src/pantry_pilot_models/eval/` | Metrics, judges, judge calibration, final evaluation |
| `src/pantry_pilot_models/rag/` | Knowledge base, index and retrieval |
| `src/pantry_pilot_models/demo/` | Model gateway, guards, patches for the PantryPilot app |
| `src/pantry_pilot_models/vendor/` | Code copied from the PantryPilot team project, with attribution |
| `notebooks/`, `configs/` | Colab training notebooks and their YAML configs |
| `results/` | Metrics, predictions and judge outputs behind the report's tables |
| `report/` | LaTeX source and PDF |

## Data

The full datasets and trained adapters are not in git; the repository has samples that show the
exact format. To rerun training, evaluation or the demo, download them from the
[release](https://github.com/XinyueFan-27/pantry-pilot-models/releases/tag/submission-data)
(about 330 MB) and extract them in the repository root:

```bash
curl -LO https://github.com/XinyueFan-27/pantry-pilot-models/releases/download/submission-data/datasets.tar.gz
curl -LO https://github.com/XinyueFan-27/pantry-pilot-models/releases/download/submission-data/adapters.tar.gz
tar -xzf datasets.tar.gz
tar -xzf adapters.tar.gz
```

| Data | In this repository | Full version |
|---|---|---|
| Intent set (1,000, new) | `data/samples/intent_samples.jsonl` | release, `data/intent/` |
| Coaching set (1,291, new) and 529 DPO pairs | `data/samples/coaching_samples.jsonl` | release, `data/coaching/` |
| Human evaluation items and retrieval queries | `data/eval/`, `data/rag/eval_queries*.jsonl` | same |
| Knowledge base: DGA 2025-2030, five ISSN position stands | 30 cards in `data/rag/myth_cards.yaml` | release, `data/rag/` (chunks and index) |
| HaHackathon, r/Jokes | not redistributed | from their authors, into `data/external/` |

Links, licenses and citations for every source are in Appendix A of the
[report](report/report.pdf). The record formats are defined in [DECISIONS.md](DECISIONS.md)
(D-008 and D-013 for intent, D-016 and D-020 for coaching).

## Training (Google Colab)

Training ran on a Colab L4 GPU. Each notebook clones this repository, reads its config from
`configs/`, and reads data from and saves adapters to `MyDrive/pantry-pilot-models/` on Google
Drive. Add a Hugging Face read token as the Colab secret `HF_TOKEN`. The first cell of each
notebook lists the files it needs on Drive.

The release already has the exported training files. Upload `data/intent/` and `data/coaching/` to
that Drive folder. To export the files again from the splits:

```bash
uv run python -m pantry_pilot_models.data_gen.export_sft           # data/intent/sft/
uv run python -m pantry_pilot_models.data_gen.export_grpo          # data/intent/grpo/
uv run python -m pantry_pilot_models.data_gen.export_coaching_sft  # data/coaching/sft/
```

Run the notebooks in this order:

| Order | Notebook | Needs | Produces |
|---|---|---|---|
| 1 | `notebooks/intent_sft.ipynb` | `data/intent/sft/` | intent SFT adapter |
| 2 | `notebooks/intent_grpo.ipynb` | step 1, `data/intent/grpo/` | intent GRPO adapter |
| 3 | `notebooks/coaching_sft.ipynb` | `data/coaching/sft/` | coaching SFT adapter |
| 4 | `notebooks/coaching_dpo.ipynb` | step 3, `data/coaching/dpo/` | coaching DPO adapter |
| 5 | `notebooks/coaching_eval.ipynb` | steps 3 and 4, `data/coaching/test.jsonl` | test predictions and metrics |

The intent and coaching tracks are independent. The DPO pairs for step 4 come from
`pantry_pilot_models.data_gen.coaching_dpo_pairs`, which needs `GEMINI_API_KEY`.

## Evaluation

The saved outputs in `results/` are the ones used in the report. To rerun the end-to-end test
(Apple Silicon Mac, with the models and full data in place):

```bash
uv run --group demo --group rag python -m pantry_pilot_models.eval.final_eval run
```

The Claude and GLM judges (`pantry_pilot_models.eval.coaching_judge`) need `uv sync --group eval`
and `ANTHROPIC_API_KEY` or `ZHIPUAI_API_KEY` in `.env`.

## Run the demo

Needs an Apple Silicon Mac, about 40 GB of free disk, both release files (see Data), and a
BigModel (GLM) API key for the app's other model calls.

1. Merge each adapter and convert it to MLX 4-bit. The DPO adapter was trained on the merged SFT
   model, so its base is the merged folder from the previous command:

   ```bash
   uv run --group demo --group rag python scripts/convert_mlx.py --base Qwen/Qwen2.5-1.5B-Instruct --adapter models/adapters/intent_sft --out models/mlx/intent-sft-4bit
   uv run --group demo --group rag python scripts/convert_mlx.py --base Qwen/Qwen3-4B-Instruct-2507 --adapter models/adapters/coaching_sft_v2 --out models/mlx/coach-sft-v2-4bit
   uv run --group demo --group rag python scripts/convert_mlx.py --base models/mlx/coach-sft-v2-4bit-hf --adapter models/adapters/coaching_dpo_v3 --out models/mlx/coach-dpo-v3-4bit
   ```

2. Get PantryPilot and apply the demo patches, from the folder that contains this repository:

   ```bash
   git clone https://github.com/yc4704/pantry-pilot.git
   cd pantry-pilot
   git checkout -b demo/small-models 0b8bac1
   git am ../pantry-pilot-models/src/pantry_pilot_models/demo/pantrypilot_patch/0*.patch
   python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
   cp .env.example .env   # then set ZHIPU_API_KEY
   ```

3. Start the model gateway in this repository (port 8081):

   ```bash
   bash scripts/run_demo.sh
   ```

4. Start PantryPilot in a second terminal, in its folder:

   ```bash
   DEMO_DB=state/demo.db MODEL_PROVIDER=hybrid PANTRY_SOFT_TARGETS=1 GLM_TEXT_MODEL=glm-4.7-flashx PANTRY_LOCAL_COACH=1 .venv/bin/python -m uvicorn app.main:create_app --factory --port 8000
   ```

5. Open <http://127.0.0.1:8000/mobile> and switch to Demo data under Me.

What each patch changes is described in the
[patch notes](src/pantry_pilot_models/demo/pantrypilot_patch/README.md).

## Prior work

PantryPilot is an earlier [team project](https://github.com/yc4704/pantry-pilot), reused with the
instructor's approval. The models, datasets, evaluation and demo gateway here are individual work.
Coding agents were used throughout; see [DEV_LOG.md](DEV_LOG.md).
