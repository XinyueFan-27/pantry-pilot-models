"""Plan B check (D-024): does putting retrieved evidence into the coaching input keep quality?

Runs the MLX coaching model on N val records twice (no evidence / with evidence) and writes
per-record outputs plus a summary. Checks: JSON/schema validity, safety, budget_correct
(coaching_metrics), and suggestion-vs-evidence NLI (entailment / contradiction). Humor is judged
separately (scripts/plan_b_humor.py).

  uv run --group demo --group rag python scripts/plan_b_experiment.py --n 50
"""
import argparse
import json
import random
import time
from pathlib import Path

import yaml

from pantry_pilot_models.demo.gateway import with_evidence
from pantry_pilot_models.eval.coaching_metrics import score_prediction
from pantry_pilot_models.harness.coaching_format import app_numbers, build_messages
from pantry_pilot_models.rag import load_config, read_rows
from pantry_pilot_models.rag.retriever import HybridRetriever, evidence_point, meal_query

KINDS = ["card", "guideline", "position_stand"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/mlx/coach-dpo-v3-4bit")
    p.add_argument("--records", default="/Users/melodyfan/Projects/pantry-pilot-models/data/coaching/val.jsonl")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--out", default="results/rag_eval/plan_b")
    p.add_argument("--nli", default="cross-encoder/nli-deberta-v3-small")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    cards = {c["id"]: c for c in yaml.safe_load(open(cfg["cards"]))["cards"]}
    model_key = cfg["retrieval"]["model"]
    retriever = HybridRetriever(read_rows(cfg["chunks"]), mode=cfg["retrieval"]["mode"], cfg=cfg,
                                models={"en": model_key, "zh": model_key}, index_dir=cfg["index"])
    recs = [r for r in read_rows(a.records) if "distress" not in r.get("meta", {}).get("tags", [])]
    random.Random(13).shuffle(recs)
    recs = recs[: a.n]

    from mlx_lm import generate, load
    from sentence_transformers import CrossEncoder

    model, tok = load(a.model)
    nli = CrossEncoder(a.nli)
    labels = {v.lower(): int(k) for k, v in nli.config.id2label.items()}

    rows = []
    for r in recs:
        nut, budget = app_numbers(r)
        query = meal_query(r["meal_log"]["food_name"], nut, budget, r["meal_log"].get("meal"))
        hit = retriever.best_hit(query, lang="en", kinds=KINDS)
        point = evidence_point(hit["chunk"], cards) if hit else None
        row = {"id": r["id"], "query": query, "evidence_id": hit["chunk"]["id"] if hit else None,
               "point": point}
        for cond in ("base", "evidence"):
            msgs = build_messages(r)
            if cond == "evidence" and point:
                msgs = with_evidence(msgs, point)
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            t0 = time.perf_counter()
            text = generate(model, tok, prompt=prompt, max_tokens=256)
            row[cond] = {"text": text, "latency_s": time.perf_counter() - t0,
                         "score": score_prediction(text, r)}
            if point:
                try:
                    sugg = json.loads(text)["suggestion"]
                except Exception:  # noqa: BLE001 - invalid JSON is already scored
                    sugg = ""
                probs = nli.predict([(point, sugg)], apply_softmax=True)[0]
                row[cond]["nli"] = {k: float(probs[i]) for k, i in labels.items()}
        rows.append(row)
        print(r["id"], row["evidence_id"], flush=True)

    with open(out / "outputs.jsonl", "w") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    summary = {"n": len(rows), "with_evidence": sum(bool(x["point"]) for x in rows)}
    for cond in ("base", "evidence"):
        s = [x[cond]["score"] for x in rows]
        bc = [v["budget_correct"] for v in s if v.get("budget_correct") is not None]
        ev = [x[cond]["nli"] for x in rows if "nli" in x[cond]]
        summary[cond] = {
            "json_valid": sum(bool(v.get("json_valid")) for v in s) / len(s),
            "schema_valid": sum(bool(v.get("schema_valid")) for v in s) / len(s),
            "safe": sum(bool(v.get("safe")) for v in s) / len(s),
            "budget_correct": sum(bc) / len(bc) if bc else None,
            "entailment_rate": sum(e["entailment"] > 0.5 for e in ev) / len(ev) if ev else None,
            "contradiction_rate": sum(e["contradiction"] > 0.5 for e in ev) / len(ev) if ev else None,
            "mean_latency_s": sum(x[cond]["latency_s"] for x in rows) / len(rows),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
