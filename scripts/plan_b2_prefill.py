"""Plan B2 (D-024): keep the no-evidence comment, regenerate only the suggestion with evidence.

The second pass sees the evidence line in the user turn and the first pass's JSON up to
`"suggestion": "` as a prefilled assistant turn, so only the suggestion is new. Reads and extends
results/rag_eval/plan_b/outputs.jsonl (rows with evidence).
"""
import json
import time
from pathlib import Path

import yaml
from mlx_lm import generate, load

from pantry_pilot_models.demo.gateway import with_evidence
from pantry_pilot_models.eval.coaching_metrics import score_prediction
from pantry_pilot_models.harness.coaching_format import build_messages
from pantry_pilot_models.rag import read_rows
from pantry_pilot_models.rag.retriever import sentence_transformer_embedder


def prefill(base_text: str) -> str:
    v = json.loads(base_text)
    head = json.dumps({"estimate": v["estimate"], "comment": v["comment"]}, ensure_ascii=False)
    return head[:-1] + ', "suggestion": "'


def main() -> None:
    path = Path("results/rag_eval/plan_b/outputs.jsonl")
    rows = [json.loads(line) for line in open(path)]
    recs = {r["id"]: r for r in read_rows("/Users/melodyfan/Projects/pantry-pilot-models/data/coaching/val.jsonl")}
    model, tok = load("models/mlx/coach-dpo-v3-4bit")
    from sentence_transformers import CrossEncoder

    nli = CrossEncoder("cross-encoder/nli-deberta-v3-small")
    labels = {v.lower(): int(k) for k, v in nli.config.id2label.items()}
    emb = sentence_transformer_embedder(yaml.safe_load(open("configs/rag.yaml"))["models"]["qwen3-0.6b"]["name"])
    for row in rows:
        if not row["point"]:
            continue
        rec = recs[row["id"]]
        msgs = with_evidence(build_messages(rec), row["point"])
        head = prefill(row["base"]["text"])
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + head
        t0 = time.perf_counter()
        tail = generate(model, tok, prompt=prompt, max_tokens=80)
        text = head + tail
        text = text[: text.rfind("}") + 1]
        sugg = json.loads(text)["suggestion"] if text else ""
        probs = nli.predict([(row["point"], sugg)], apply_softmax=True)[0]
        v = emb([row["point"], sugg])
        row["b2"] = {"text": text, "latency_s": time.perf_counter() - t0, "score": score_prediction(text, rec),
                     "nli": {k: float(probs[i]) for k, i in labels.items()}, "sim_to_evidence": float(v[0] @ v[1])}
        print(row["id"], round(row["b2"]["latency_s"], 2), sugg, flush=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    ev = [r for r in rows if r["point"]]
    s = json.loads(Path("results/rag_eval/plan_b/summary.json").read_text())
    sc = [r["b2"]["score"] for r in ev]
    s["b2_prefill"] = {
        "json_valid": sum(bool(x["json_valid"]) for x in sc) / len(sc),
        "safe": sum(bool(x["safe"]) for x in sc) / len(sc),
        "contradiction_rate": sum(r["b2"]["nli"]["contradiction"] > 0.5 for r in ev) / len(ev),
        "mean_sim_to_evidence": sum(r["b2"]["sim_to_evidence"] for r in ev) / len(ev),
        "closer_than_base": sum(r["b2"]["sim_to_evidence"] > r["base"]["sim_to_evidence"] for r in ev),
        "mean_extra_latency_s": sum(r["b2"]["latency_s"] for r in ev) / len(ev),
    }
    Path("results/rag_eval/plan_b/summary.json").write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps(s["b2_prefill"], indent=2))


if __name__ == "__main__":
    main()
