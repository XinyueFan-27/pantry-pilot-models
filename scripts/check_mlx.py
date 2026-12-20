"""Compare MLX 4-bit coaching outputs with the Colab bf16 test predictions (D-022 quantization check).

  uv run --group demo python scripts/check_mlx.py --model models/mlx/coach-dpo-v3-4bit \
      --records data/coaching/test.jsonl --colab results/coaching_eval/test_predictions_dpo.jsonl --n 20
"""
import argparse
import json
import statistics
import time

from pantry_pilot_models.eval.coaching_metrics import score_prediction
from pantry_pilot_models.harness.coaching_format import build_messages


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--colab", required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--out")
    a = p.parse_args()
    from mlx_lm import generate, load

    model, tok = load(a.model)
    colab = {r["id"]: r for r in map(json.loads, open(a.colab))}
    recs = [r for r in map(json.loads, open(a.records)) if r["id"] in colab][: a.n]
    rows, lat = [], []
    for r in recs:
        prompt = tok.apply_chat_template(build_messages(r), add_generation_prompt=True, tokenize=False)
        t = time.perf_counter()
        text = generate(model, tok, prompt=prompt, max_tokens=200)
        lat.append(time.perf_counter() - t)
        s = score_prediction(text, r)
        rows.append({"id": r["id"], "mlx": text, "colab": colab[r["id"]]["prediction"], "score": s,
                     "same": text.strip() == colab[r["id"]]["prediction"].strip()})
    keys = ["json_valid", "schema_valid", "estimate_exact", "safe"]
    summary = {k: sum(bool(x["score"].get(k)) for x in rows) / len(rows) for k in keys}
    bc = [x["score"]["budget_correct"] for x in rows if x["score"].get("budget_correct") is not None]
    summary.update(budget_correct=(sum(bc) / len(bc)) if bc else None, identical_to_colab=sum(x["same"] for x in rows),
                   n=len(rows), p50_latency_s=statistics.median(lat), max_latency_s=max(lat))
    print(json.dumps(summary, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
