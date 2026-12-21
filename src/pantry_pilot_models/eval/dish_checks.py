"""Self-check of the D-026 dish sentence: contradictions, variety, protein items (Melody, 12/21).

    uv run python -m pantry_pilot_models.eval.dish_checks

Reads results/human_eval/outputs.jsonl. A dish contradicts the suggestion when it fails a need the
suggestion names (protein >= 20 g, light <= 500 kcal, veggies, beans, fish); recomputed from the
app data sent with each item, independent of the code that picked the dish.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pantry_pilot_models.demo.profile import DOCTOR_LINE
from pantry_pilot_models.demo.risk import PREGNANCY_NOTE
from pantry_pilot_models.demo.suggest import Choice, MealOption, dish_sentence, meets, needs_of
from pantry_pilot_models.eval.human50 import load_items

OUTPUTS = Path("results/human_eval/outputs.jsonl")


def _option(row: dict, title: str) -> MealOption | None:
    app = row.get("app") or {}
    for raw in [app.get("next_meal")] + list(app.get("swaps", [])):
        if raw and raw["title"] == title:
            return MealOption(**raw)
    return None


def check(rows: list[dict], sets: dict[str, str]) -> dict:
    coached = [r for r in rows if r.get("coach_b") and not r["coach_b"].get("fallback")]
    with_dish = [r for r in coached if r["coach_b"].get("app_option")]
    contradictions, protein_ok = [], []
    for row in with_dish:
        title = row["coach_b"]["app_option"]["title"]
        option = _option(row, title)
        # The suggestion the dish was picked for: B's own text without the appended dish sentence.
        base = row["coach_b"]["suggestion"].replace(dish_sentence(Choice(**row["coach_b"]["app_option"])), "")
        for added in (*PREGNANCY_NOTE.values(), DOCTOR_LINE):  # guard lines added after the pick
            base = base.replace(added, "")
        if option is not None and not meets(option, needs_of(base)):
            contradictions.append(row["id"])
        if sets.get(row["id"]) == "protein_short":
            protein_ok.append(bool(option and option.protein_g >= 20))
    titles = Counter(r["coach_b"]["app_option"]["title"] for r in with_dish)
    return {
        "coached": len(coached),
        "with_dish": len(with_dish),
        "kinds": dict(Counter(r["coach_b"]["app_option"]["kind"] for r in with_dish)),
        "contradictions": contradictions,
        "distinct_dishes": len(titles),
        "most_common": titles.most_common(3),
        "protein_short_items_with_20g_dish": f"{sum(protein_ok)}/{len(protein_ok)}",
    }


def main() -> None:
    rows = [json.loads(line) for line in OUTPUTS.read_text(encoding="utf-8").splitlines()]
    sets = {i["id"]: i["set"] for i in load_items()}
    print(json.dumps(check(rows, sets), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
