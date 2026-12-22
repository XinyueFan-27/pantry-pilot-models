"""Plan B humor check (D-024): blind pairwise judgment of the comment with vs without evidence.

Judge: Claude Haiku (the coaching main judge, D-022 on the eval branch); never Gemini (label
source). Order is randomized per item. Reads results/rag_eval/plan_b/outputs.jsonl.

  uv run --group demo python scripts/plan_b_humor.py
"""
import json
import os
import random
import re
from pathlib import Path

import httpx

PROMPT = """Two replies from a diet-coaching app commented on the same logged meal.
Meal: {food}
Reply A: {a}
Reply B: {b}
Which reply is funnier while staying kind and non-judgmental? Answer with exactly one word:
A, B, or Tie."""


def judge(prompt: str, key: str) -> str:
    r = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
        json={"model": "claude-haiku-5-5", "max_tokens": 2048, "messages": [{"role": "user", "content": prompt}]},
        timeout=60,
    )
    r.raise_for_status()
    text = " ".join(b["text"] for b in r.json()["content"] if b["type"] == "text").strip()
    m = re.search(r"\b(A|B|Tie)\b", text, re.I)
    return m.group(1).capitalize() if m else "Tie"


def reply_text(raw: str) -> str | None:
    try:
        v = json.loads(raw)
        return f"{v['comment']} {v['suggestion']}"
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    key = os.environ["ANTHROPIC_API_KEY"]
    path = Path("results/rag_eval/plan_b")
    rows = [json.loads(line) for line in open(path / "outputs.jsonl")]
    rng = random.Random(7)
    tally = {"evidence": 0, "base": 0, "tie": 0}
    out = []
    for row in rows:
        if not row["point"]:
            continue
        base, ev = reply_text(row["base"]["text"]), reply_text(row["evidence"]["text"])
        if not base or not ev:
            continue
        flip = rng.random() < 0.5
        a, b = (ev, base) if flip else (base, ev)
        food = row["query"].split(" fits budget")[0].split(" over daily")[0]
        verdict = judge(PROMPT.format(food=food, a=a, b=b), key)
        winner = "tie" if verdict == "Tie" else ("evidence" if (verdict == "A") == flip else "base")
        tally[winner] += 1
        out.append({"id": row["id"], "winner": winner})
    (path / "humor.json").write_text(json.dumps({"tally": tally, "items": out}, indent=2) + "\n")
    print(tally)


if __name__ == "__main__":
    main()
