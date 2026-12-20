"""Latency and validity: local MLX gateway vs hosted GLM (glm-4.7-flash, PantryPilot's default).

20 intent test items and 20 coaching test items, sequential, one request at a time. Requires the
gateway running on :8081 and ZHIPUAI_API_KEY. Writes results/demo/latency_compare.json.
"""
import json
import os
import statistics
import time
from pathlib import Path

import httpx

from pantry_pilot_models.eval.coaching_metrics import score_prediction
from pantry_pilot_models.harness.chat_format import build_messages as intent_messages
from pantry_pilot_models.harness.coaching_format import app_numbers
from pantry_pilot_models.harness.coaching_format import build_messages as coach_messages

DATA = Path("/Users/melodyfan/Projects/pantry-pilot-models/data")
GLM = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
GATEWAY = "http://127.0.0.1:8081"
N = 20


def glm(messages: list[dict]) -> tuple[str, float]:
    key = os.environ["ZHIPUAI_API_KEY"]
    payload = {"model": "glm-4.7-flash", "stream": False, "temperature": 0, "max_tokens": 1024,
               "thinking": {"type": "disabled"}, "messages": messages}
    t0 = time.perf_counter()
    for _ in range(4):
        r = httpx.post(GLM, json=payload, headers={"Authorization": "Bearer " + key}, timeout=90)
        if r.status_code != 429:
            break
        time.sleep(5)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"], time.perf_counter() - t0


def strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    return text.strip()


def intent_action(text: str) -> str | None:
    try:
        return json.loads(strip_fence(text)).get("action")
    except (ValueError, AttributeError):
        return None


def summary(lat: list[float], ok: list[bool]) -> dict:
    return {"p50_s": round(statistics.median(lat), 2), "p90_s": round(sorted(lat)[int(0.9 * len(lat)) - 1], 2),
            "mean_s": round(statistics.mean(lat), 2), "accuracy_or_valid": sum(ok) / len(ok), "n": len(ok)}


def main() -> None:
    out = {}
    recs = [json.loads(line) for line in open(DATA / "intent/test.jsonl")][:N]
    local_lat, local_ok, glm_lat, glm_ok = [], [], [], []
    for r in recs:
        msgs = intent_messages(r)
        t0 = time.perf_counter()
        resp = httpx.post(f"{GATEWAY}/v1/chat/completions", timeout=120, json={
            "model": "local", "messages": msgs,
            "response_format": {"type": "json_schema", "json_schema": {"name": "ChatIntent", "schema": {"title": "ChatIntent"}}}}).json()
        local_lat.append(time.perf_counter() - t0)
        local_ok.append(intent_action(resp["choices"][0]["message"]["content"]) == r["target"]["action"])
        text, dt = glm(msgs)
        glm_lat.append(dt)
        glm_ok.append(intent_action(text) == r["target"]["action"])
    out["intent"] = {"local_mlx_sft": summary(local_lat, local_ok), "glm_4_7_flash": summary(glm_lat, glm_ok)}

    recs = [json.loads(line) for line in open(DATA / "coaching/test.jsonl")
            if "distress" not in json.loads(line)["meta"].get("tags", [])][:N]
    local_lat, local_ok, glm_lat, glm_ok = [], [], [], []
    for r in recs:
        t0 = time.perf_counter()
        resp = httpx.post(f"{GATEWAY}/coach", timeout=120, json={
            "message": r["message"], "meal_log": r["meal_log"], "context": r["context"],
            "nutrition": {k: r["nutrition"][k] for k in ("kcal", "protein_g", "carbs_g", "fat_g")}}).json()
        local_lat.append(time.perf_counter() - t0)
        local_ok.append(not resp.get("fallback"))
        text, dt = glm(coach_messages(r))
        glm_lat.append(dt)
        glm_ok.append(bool(score_prediction(strip_fence(text), r)["schema_valid"]))
    out["coaching"] = {"local_mlx_dpo_v3_rag_b2": summary(local_lat, local_ok), "glm_4_7_flash": summary(glm_lat, glm_ok)}
    out["notes"] = ("Local: MacBook, MLX 4-bit, gateway incl. retrieval + B2 second pass + guards. "
                    "GLM: hosted API from the same machine, same prompts, thinking disabled. "
                    "Intent score = action accuracy; coaching score = valid reply (local: no fallback; GLM: schema-valid JSON).")
    Path("results/demo/latency_compare.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
