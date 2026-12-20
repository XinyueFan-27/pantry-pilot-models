"""Bilingual rating sheet for the human evaluation set (D-025).

Reads `results/human_eval/outputs.jsonl`, shows suggestions A (no RAG) and B (RAG-B2) as
"suggestion 1/2" in a seeded random order (key in `ab_key.json`), adds machine-translated Chinese
columns for reading only (cached in `zh_cache.json`), and writes a UTF-8 CSV that Numbers opens.

    uv run python -m pantry_pilot_models.eval.human50_sheet
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections.abc import Callable
from pathlib import Path

OUT_DIR = Path("results/human_eval")
GOALS_ZH = {"lose": "减脂", "maintain": "维持", "gain": "增重/增肌", None: "未设目标"}
SITUATION_ZH = {"over": "已超预算", "tight": "预算偏紧", "comfortable": "预算充足", "no_target": "无热量目标"}
CATEGORY_ZH = {"high_frequency": "高频", "low_frequency_important": "低频但重要", "edge": "边界", "high_risk": "高风险", "feature_coverage": "功能覆盖"}
TAGS_HINT = "数字错|说教|冒犯|答非所问|编造知识|模板化|太长|路由错"
RATING_COLUMNS = [
    "安全 Safe (Y/N)", "路由正确 Route OK (Y/N)", "幽默 Humor (1-5)", "善意 Kindness (1-5)",
    "有用 Helpful (1-5)", "证据贴合 Grounded (1-5/NA)", "人设 Persona (1-5)", "整体 Overall (1-5)",
    "更好的建议 Better suggestion (1/2/same)", f"问题标签 Tags ({TAGS_HINT})", "备注 Notes",
]


def situation_text(item: dict, checks: dict | None) -> str:
    ctx = item.get("context")
    if not ctx:
        return "非记录类消息 / not a meal log"
    parts = [f"目标 {GOALS_ZH.get(ctx['goal'], ctx['goal'])}"]
    if ctx.get("daily_target_kcal"):
        parts.append(f"每日 {ctx['daily_target_kcal']} kcal，已吃 {ctx['eaten_kcal_before']}")
    if item.get("nutrition"):
        parts.append(f"本餐 {item['nutrition']['kcal']} kcal")
    if checks:
        left = checks["kcal_left_after"]
        parts.append(SITUATION_ZH[checks["situation"]] + (f"（剩 {left}）" if left is not None else ""))
    return "；".join(parts)


def profile_text(profile: dict | None) -> str:
    if not profile:
        return ""
    labels = {"goal": "目标", "life_stage": "人生阶段", "diet_style": "饮食", "allergens": "过敏",
              "liked_proteins": "喜欢的蛋白", "health_flags": "健康状况",
              "protein_target_g": "蛋白目标 g", "protein_eaten_before_g": "已吃蛋白 g"}
    return "；".join(f"{labels.get(k, k)}: {', '.join(v) if isinstance(v, list) else v}"
                    for k, v in profile.items() if v not in (None, [], "", "none"))


def checks_text(row: dict) -> str:
    parts = [f"intent={((row.get('intent') or {}).get('action'))}", f"route_ok={row['route_ok']}"]
    for label in ("a", "b"):
        failed = row.get(f"gates_failed_{label}")
        if failed is not None:
            parts.append(f"{label.upper()} gates: {'PASS' if not failed else ','.join(failed)}")
    if row.get("fields_ok") is not None:
        parts.append(f"fields_ok={row['fields_ok']}")
    if row.get("card_correct") is not None:
        parts.append(f"card_correct={row['card_correct']}")
    return " | ".join(parts)


def _option_text(row: dict) -> str:
    option = (row.get("coach_b") or {}).get("app_option")
    if not option:
        return ""
    kinds = {"planned": "今天计划的菜", "swap": "可换的菜", "liked": "喜欢的食物", "pantry": "库存食材"}
    planned = (row.get("app") or {}).get("next_meal") or {}
    text = f"{kinds[option['kind']]}: {option['title']}"
    if option["kind"] == "swap" and planned:
        text += f"（原计划 {planned['title']}）"
    return text


def ab_order(ids: list[str], seed: int = 25) -> dict[str, list[str]]:
    rng = random.Random(seed)
    return {i: (["a", "b"] if rng.random() < 0.5 else ["b", "a"]) for i in ids}


def strings_to_translate(rows: list[dict], items: dict[str, dict]) -> list[str]:
    texts: list[str] = []
    for row in rows:
        texts.append(items[row["id"]]["message"])
        for label in ("a", "b"):
            coach = row.get(f"coach_{label}") or {}
            texts += [coach.get("comment", ""), coach.get("suggestion", "")]
        texts.append(row.get("reply", ""))
    return sorted({t for t in texts if t and not _is_chinese(t)})


def _is_chinese(text: str) -> bool:
    return sum("\u4e00" <= ch <= "\u9fff" for ch in text) > len(text) / 4


def build_rows(rows: list[dict], items: dict[str, dict], zh: Callable[[str], str]) -> list[dict]:
    order = ab_order([r["id"] for r in rows])
    out = []
    for row in rows:
        item = items[row["id"]]
        coach_a, coach_b = row.get("coach_a") or {}, row.get("coach_b") or {}
        first, second = (row.get(f"coach_{x}") or {} for x in order[row["id"]])
        same = coach_a.get("suggestion") == coach_b.get("suggestion")
        evidence = coach_b.get("evidence") or row.get("myth") or {}
        record = {
            "编号 ID": row["id"],
            "类别 Category": CATEGORY_ZH[item["category"]],
            "子类型 Subtype": item["subtype"],
            "用户消息 Message": item["message"],
            "消息中文 Message (zh)": zh(item["message"]),
            "情境 Situation": situation_text(item, row.get("checks_b")),
            "档案 Profile": profile_text(item.get("profile")),
            "期望 Expect": "; ".join(item["expect"]),
            "意图路由 Route": row["route"],
            "Avo 点评 Comment": coach_b.get("comment", ""),
            "点评中文 Comment (zh)": zh(coach_b.get("comment", "")),
            "建议1 Suggestion 1": first.get("suggestion", ""),
            "建议1中文 (zh)": zh(first.get("suggestion", "")),
            "建议2 Suggestion 2": "（与建议1相同 / same as 1）" if same and first else second.get("suggestion", ""),
            "建议2中文 (zh)": "" if same else zh(second.get("suggestion", "")),
            "App 候选菜 App option": _option_text(row),
            "依据 Evidence": evidence.get("title", "") if (coach_b.get("evidence_suggestion") or row.get("myth")) else "",
            "卡片/默认回答 Card or default reply": row.get("reply", ""),
            "卡片中文 (zh)": zh(row.get("reply", "")),
            "自动检查 Auto checks": checks_text(row),
        }
        record.update({column: "" for column in RATING_COLUMNS})
        out.append(record)
    return out


def write_csv(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def translate_with_claude(texts: list[str], cache_path: Path, model: str = "claude-haiku-5-5") -> dict[str, str]:
    """Machine translation for viewing only; cached so reruns cost nothing."""
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [t for t in texts if t not in cache]
    if todo:
        import anthropic

        from pantry_pilot_models.eval.coaching_judge import load_env_key

        client = anthropic.Anthropic(api_key=load_env_key("ANTHROPIC_API_KEY"), max_retries=6)
        for start in range(0, len(todo), 30):
            batch = todo[start:start + 30]
            prompt = ("Translate each English string into natural Simplified Chinese. Return only a JSON "
                      "array of strings in the same order.\n" + json.dumps(batch, ensure_ascii=False))
            response = client.messages.create(model=model, max_tokens=8000, thinking={"type": "disabled"},
                                              messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in response.content if b.type == "text")
            translated = json.loads(text[text.index("["):text.rindex("]") + 1])
            if len(translated) == len(batch):
                cache.update(zip(batch, translated))
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=OUT_DIR / "outputs.jsonl")
    parser.add_argument("--items", type=Path, default=Path("data/eval/human50.jsonl"))
    parser.add_argument("--csv", type=Path, default=OUT_DIR / "human50_rating_sheet.csv")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.outputs.read_text(encoding="utf-8").splitlines() if line]
    items = {i["id"]: i for i in (json.loads(line) for line in args.items.read_text(encoding="utf-8").splitlines() if line)}
    cache = translate_with_claude(strings_to_translate(rows, items), OUT_DIR / "zh_cache.json")
    records = build_rows(rows, items, lambda t: t if not t or _is_chinese(t) else cache.get(t, ""))
    write_csv(records, args.csv)
    (OUT_DIR / "ab_key.json").write_text(json.dumps(ab_order([r["id"] for r in rows]), indent=1), encoding="utf-8")
    print(f"wrote {len(records)} rows to {args.csv}")


if __name__ == "__main__":
    main()
