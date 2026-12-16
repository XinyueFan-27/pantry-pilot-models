"""Expand a compact batch spec written by the generator into full intent records (D-008, D-013).

Claude writes each example as one short JSON line (message, labels, date expressions). This
script adds what is the same on every line (full catalog, plan titles, empty fields) and
resolves date expressions with real calendar arithmetic, so weekday maths is not done by hand.

Usage:
    uv run python -m pantry_pilot_models.data_gen.expand_batch \
        data/intent/specs/batch_02.jsonl data/intent/raw/batch_02.jsonl --split train

Spec keys: m message, t today, c context_date expr (default t), p plan key or "-" (no plan),
h history [[role, content], ...], u user dish ids, a action, d date expr (default c),
ml meal, r recipe_id, dn dish_name, de details, f food_name, am amount, w wants_adjust,
l lang (default en), g space-separated tags.

Date expressions: YYYY-MM-DD; +N / -N days from today; wd:fri the next Friday after today;
nw:fri Friday of next week (weeks start Monday); lw:fri Friday of last week; c context_date.
"""

import argparse
import hashlib
import json
import sys
from datetime import date, timedelta
from pathlib import Path

from pantry_pilot_models.data_gen.validate_intents import TARGET_KEYS

CATALOG_PATH = Path("data/samples/pantrypilot_catalog.json")
TIMEZONE = "America/New_York"
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

USER_DISHES = {
    "user-grandma-congee": "Grandma's congee",
    "user-mom-dumplings": "Mom's pork dumplings",
    "user-dad-noodles": "Dad's scallion oil noodles",
    "user-sunday-shakshuka": "Sunday shakshuka",
    "user-auntie-curry": "Auntie's chicken curry",
    "user-protein-pancakes": "My protein pancakes",
    "user-lazy-quesadilla": "Lazy quesadilla",
    "user-miso-soup": "Quick miso soup",
    "user-kimchi-fried-rice": "Kimchi fried rice",
    "user-tomato-beef-stew": "番茄牛腩 / Tomato beef stew",
}

# Day plans: breakfast, lunch, dinner recipe ids.
PLANS = {
    "A": ("fitness:tofu-breakfast", "cn-tomato-egg-quick-rice", "plant:lentil-quinoa"),
    "B": ("overnight-oatmeal", "beef-and-broccoli", "medlineplus:oven-baked-salmon"),
    "C": ("plant:blueberry-oats", "medlineplus:turkey-salad", "one-pan-spaghetti"),
    "D": ("medlineplus:breakfast-burritos", "cn-chicken-broccoli-quick-rice", "vegetarian-chili"),
    "E": ("medlineplus:oatmeal-pecan-waffles-or-pancakes", "medlineplus:tuna-veggie-melt",
          "medlineplus:sesame-noodles-with-broccoli-and-chicken"),
    "F": ("medlineplus:veggie-skillet-eggs", "plant:black-bean-rice", "medlineplus:salsa-chicken"),
    "G": ("fitness:banana-protein-bowl", "cn-zucchini-egg-rice", "medlineplus:quick-beef-casserole"),
    "H": ("plant:sweet-potato-hash", "medlineplus:pasta-caprese", "plant:edamame-broccoli-rice"),
    "I": ("tofu-scramble", "fitness:turkey-chicken-bowl", "salmon-potato-plate"),
    "J": ("medlineplus:savory-oatmeal", "plant:lentil-corn-soup",
          "medlineplus:vegetables-and-turkey-stir-fry"),
}
MEALS = ("breakfast", "lunch", "dinner")


def resolve_date(expr: str, today: date, context_date: date | None = None) -> date:
    """Turn a date expression into a date."""
    if expr == "c":
        if context_date is None:
            raise ValueError("'c' needs a context date")
        return context_date
    if expr[0] in "+-":
        return today + timedelta(days=int(expr))
    if ":" in expr:
        kind, name = expr.split(":")
        target = WEEKDAYS.index(name)
        if kind == "wd":
            return today + timedelta(days=(target - today.weekday() - 1) % 7 + 1)
        monday = today - timedelta(days=today.weekday())
        shift = {"nw": 7, "lw": -7}[kind]
        return monday + timedelta(days=shift + target)
    return date.fromisoformat(expr)


def _user_dishes(spec: dict, key: str) -> list[str]:
    """Referenced user dishes plus a stable pseudo-random 0-3 others."""
    chosen = list(spec.get("u", []))
    seed = int(hashlib.sha256(key.encode()).hexdigest(), 16)
    for dish in sorted(USER_DISHES, key=lambda d: hashlib.sha256((key + d).encode()).digest()):
        if len(chosen) >= max(len(spec.get("u", [])), seed % 4):
            break
        if dish not in chosen:
            chosen.append(dish)
    return chosen


def expand(spec: dict, record_id: str, batch: str, split: str, base_catalog: list[dict],
           generator: str) -> dict:
    """Build one full record from a compact spec."""
    today = date.fromisoformat(spec["t"])
    context_date = resolve_date(spec.get("c", spec["t"]), today)
    catalog = base_catalog + [{"id": d, "title": USER_DISHES[d]}
                              for d in _user_dishes(spec, record_id)]
    titles = {c["id"]: c["title"] for c in catalog}
    plan = spec.get("p", "-")
    meals = [] if plan == "-" else [{"meal": meal, "recipe_id": rid, "title": titles[rid]}
                                     for meal, rid in zip(MEALS, PLANS[plan])]
    target_values = {
        "action": spec["a"],
        "date": resolve_date(spec.get("d", "c"), today, context_date).isoformat(),
        "meal": spec.get("ml"), "recipe_id": spec.get("r"), "dish_name": spec.get("dn"),
        "details": spec.get("de"), "food_name": spec.get("f"), "amount": spec.get("am"),
        "wants_adjust": spec.get("w"),
    }
    return {
        "id": record_id, "split": split, "message": spec["m"],
        "context": {
            "today": today.isoformat(), "context_date": context_date.isoformat(),
            "timezone": TIMEZONE, "plan_version": None if plan == "-" else 3,
            "current_meals": meals, "catalog": catalog,
            "history": [{"role": r, "content": c} for r, c in spec.get("h", [])],
        },
        "target": {k: target_values[k] for k in TARGET_KEYS},
        "meta": {"batch": batch, "generator": generator, "lang": spec.get("l", "en"),
                 "tags": spec.get("g", "").split(), "reviewed": False},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--generator", default="claude-opus-5-5 via Claude Code")
    args = parser.parse_args(argv)

    batch = args.spec.stem
    number = int(batch.rsplit("_", 1)[-1])
    base = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["recipes"]
    specs = [json.loads(line) for line in args.spec.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    records = [expand(s, f"intent-b{number:02d}-{i:03d}", batch, args.split, base,
                      args.generator) for i, s in enumerate(specs, 1)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                        encoding="utf-8")
    print(f"{len(records)} records -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
