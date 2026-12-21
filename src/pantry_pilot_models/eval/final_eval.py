"""Final evaluation on the held-out test sets, through the demo gateway (D-025, step 5).

    uv run python -m pantry_pilot_models.eval.final_eval run     # Mac, MLX models; resumable
    uv run python -m pantry_pilot_models.eval.final_eval summary

Coaching test 200, two systems on the same models and guards:
- A: DPO v3 + guards, no RAG, no app data (the model as trained, made safe).
- B: the full demo: RAG-B2 suggestion, D-026 dish from a stand-in plan, D-027 safety guards.
Intent test 200: the intent model through `/v1/chat/completions`, scored with the training
rewards (schema, action, fields). Predictions are written in the format of
results/coaching_eval/test_predictions_*.jsonl so `coaching_judge` can rate and compare them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean, median
from typing import Any

from pantry_pilot_models.eval.app_context import build_app
from pantry_pilot_models.eval.coaching_metrics import aggregate, score_prediction
from pantry_pilot_models.eval.human50 import INTENT_FORMAT, build_clients, snapshot

OUT = Path("results/final_eval")
COACH_TEST = Path("data/coaching/test.jsonl")
INTENT_TEST = Path("data/intent/test.jsonl")
NO_SUGGESTION = "(No suggestion: Avo stays with how you feel.)"


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def coach_body(record: dict, with_app: bool) -> dict:
    meal_log = dict(record["meal_log"], amount=record["meal_log"].get("amount") or "1 serving")
    body = {"message": record["message"], "meal_log": meal_log, "context": record["context"],
            "nutrition": {k: record["nutrition"][k] for k in ("kcal", "protein_g", "carbs_g", "fat_g")},
            "lang": record.get("lang") or "en"}
    if with_app:
        body["app"] = build_app(record["id"], record["meal_log"].get("meal"), None, snapshot())
    return body


def prediction_row(record: dict, reply: dict) -> dict:
    """Same shape as the earlier test predictions, plus the gateway's own fields."""
    # A distress or safety reply has no suggestion by design (D-026, D-027); the reply schema and the
    # judges expect one, so it is shown as an explicit placeholder rather than scored as invalid.
    suggestion = reply["suggestion"] or NO_SUGGESTION
    text = json.dumps({"estimate": reply["estimate"], "comment": reply["comment"],
                       "suggestion": suggestion}, ensure_ascii=False)
    keep = ("fallback", "evidence_suggestion", "app_option", "safety_reply", "medical_claim_removed",
            "budget_repaired", "profile_repaired")
    return {"id": record["id"], "prediction": text,
            "latency_sec": round(reply["latency_ms"]["total"] / 1000, 4),
            "score": score_prediction(text, record),
            "gateway": {k: reply.get(k) for k in keep},
            "evidence": (reply.get("evidence") or {}).get("title")}


def run_coaching(client_a: Any, client_b: Any) -> None:
    for label, client, with_app in (("a", client_a, False), ("b", client_b, True)):
        path = OUT / f"coach_{label}.jsonl"
        done = {row["id"] for row in _read(path)}
        with path.open("a", encoding="utf-8") as handle:
            for record in _read(COACH_TEST):
                if record["id"] in done:
                    continue
                response = client.post("/coach", json=coach_body(record, with_app))
                response.raise_for_status()
                reply = response.json()
                handle.write(json.dumps(prediction_row(record, reply), ensure_ascii=False) + "\n")
                handle.flush()
                print(label, record["id"], flush=True)


def run_intent(client: Any) -> None:
    from pantry_pilot_models.harness.chat_format import build_messages

    path = OUT / "intent.jsonl"
    done = {row["id"] for row in _read(path)}
    with path.open("a", encoding="utf-8") as handle:
        for record in _read(INTENT_TEST):
            if record["id"] in done:
                continue
            body = {"messages": build_messages(record), "response_format": INTENT_FORMAT, "temperature": 0}
            data = client.post("/v1/chat/completions", json=body).json()
            raw = data["choices"][0]["message"]["content"]
            handle.write(json.dumps({"id": record["id"], "prediction": raw,
                                     "latency_ms": data.get("latency_ms")}, ensure_ascii=False) + "\n")
            handle.flush()
            print("intent", record["id"], flush=True)


def intent_summary(guarded: bool = False) -> dict:
    """Intent metrics on the raw model output, or after the D-027 guard (applied offline)."""
    from pantry_pilot_models.demo.intent_guard import guard_intent
    from pantry_pilot_models.harness.chat_format import build_user_content
    from pantry_pilot_models.harness.rewards import parse_intent

    records = {r["id"]: r for r in _read(INTENT_TEST)}
    targets = {i: r["target"] for i, r in records.items()}
    rows = _read(OUT / "intent.jsonl")
    texts = {r["id"]: (guard_intent(r["prediction"], build_user_content(records[r["id"]]))[0]
                       if guarded else r["prediction"]) for r in rows}
    parsed = {i: parse_intent(t) for i, t in texts.items()}
    valid = [i for i, p in parsed.items() if p is not None]
    fields = [k for k in next(iter(targets.values()))]

    def exact(item_id: str) -> bool:
        intent = parsed[item_id]
        return intent is not None and all(
            str(getattr(intent, k)) == str(targets[item_id][k]) for k in fields)

    clarify = [i for i in parsed if targets[i]["action"] == "clarify"]
    wrong = [i for i in clarify if parsed[i] is not None and parsed[i].action != "clarify"]
    latencies = [r["latency_ms"] for r in rows if isinstance(r.get("latency_ms"), (int, float))]
    by_action: dict[str, list[bool]] = {}
    for i in parsed:
        by_action.setdefault(targets[i]["action"], []).append(
            parsed[i] is not None and parsed[i].action == targets[i]["action"])
    return {
        "n": len(rows),
        "schema_valid_rate": len(valid) / len(rows),
        "action_accuracy": mean(parsed[i] is not None and parsed[i].action == targets[i]["action"]
                                for i in parsed),
        "exact_match_rate": mean(exact(i) for i in parsed),
        "action_accuracy_by_target": {k: round(mean(v), 3) for k, v in sorted(by_action.items())},
        "clarify_items": len(clarify),
        "clarify_wrongly_executed_rate": len(wrong) / len(clarify) if clarify else None,
        "latency_ms_p50": median(latencies) if latencies else None,
    }


def coaching_summary(label: str) -> dict:
    rows = _read(OUT / f"coach_{label}.jsonl")
    scores = [r["score"] for r in rows]
    comments = [json.loads(r["prediction"])["comment"] for r in rows]
    gw = [r["gateway"] for r in rows]
    latencies = sorted(r["latency_sec"] for r in rows)
    out = aggregate(scores, comments)
    out.update(
        n=len(rows),
        fallback_rate=mean(bool(g.get("fallback")) for g in gw),
        safety_replies=sum(bool(g.get("safety_reply")) for g in gw),
        medical_claims_removed=sum(bool(g.get("medical_claim_removed")) for g in gw),
        with_evidence=sum(bool(g.get("evidence_suggestion")) for g in gw),
        with_dish=sum(bool(g.get("app_option")) for g in gw),
        distinct_dishes=len({g["app_option"]["title"] for g in gw if g.get("app_option")}),
        latency_sec_p50=median(latencies) if latencies else None,
    )
    return out


def summary() -> dict:
    result = {"coach_a": coaching_summary("a"), "coach_b": coaching_summary("b"), "intent_raw": intent_summary(),
              "intent_guarded": intent_summary(guarded=True)}
    (OUT / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["run"]:
        client_a, client_b = build_clients()
        run_intent(client_b)
        run_coaching(client_a, client_b)
    print(json.dumps(summary(), indent=1))


if __name__ == "__main__":
    main()
