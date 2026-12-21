"""Deterministic stand-in for the PantryPilot plan and swap list in offline evaluation (D-026).

Test items have no real plan, so each gets one: the next planned meal is picked by a hash of the item
id among catalog recipes that pass the user's allergens and diet (as PantryPilot's planner does,
ignoring tastes on purpose), and the swap list is every other recipe for that slot that passes them.
Recipe facts come from `data/eval/catalog_snapshot.json` (scripts/export_pantrypilot_catalog.py).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pantry_pilot_models.demo.suggest import NEXT_SLOT

SNAPSHOT = Path("data/eval/catalog_snapshot.json")
# Stand-ins for recipes a user adds in the app (PantryPilot source == "user"); given to a fixed subset.
USER_DISHES = [
    {"id": "user-tomato-egg-noodles", "title": "Tomato egg noodles", "kcal": 520, "protein_g": 24,
     "allergens": ["egg", "wheat"], "diet_ok": ["none", "vegetarian", "pescatarian", "no_pork", "halal"],
     "protein_tags": ["eggs"], "cuisine": "chinese", "meal_types": ["lunch", "dinner"]},
    {"id": "user-chicken-rice-bowl", "title": "Teriyaki chicken rice bowl", "kcal": 560, "protein_g": 38,
     "allergens": ["soy", "wheat"], "diet_ok": ["none", "no_pork"], "protein_tags": ["chicken"],
     "cuisine": "japanese", "meal_types": ["lunch", "dinner"]},
    {"id": "user-greek-yogurt-bowl", "title": "Greek yogurt berry bowl", "kcal": 330, "protein_g": 22,
     "allergens": ["milk"], "diet_ok": ["none", "vegetarian", "pescatarian", "no_pork", "halal"],
     "protein_tags": ["dairy"], "cuisine": "", "meal_types": ["breakfast", "lunch"]},
]
USER_DISH_ITEMS = {"h50_003", "h50_018", "h50_027", "h50_040"}


def load_snapshot(path: Path = SNAPSHOT) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _servings(kcal_per_serving: float) -> float:
    """Portion PantryPilot would plan: about 450 kcal per meal, in half servings, 1 to 4."""
    if kcal_per_serving <= 0:
        return 1.0
    return min(4.0, max(1.0, round(450 / kcal_per_serving * 2) / 2))


def _option(recipe: dict, slot: str) -> dict:
    servings = 1.0 if recipe.get("mine") else _servings(recipe["kcal"])
    title = recipe["title"].split(" / ")[-1]  # bilingual catalog titles: keep the English part
    return {"title": title, "mine": bool(recipe.get("mine")), "recipe_id": recipe["id"], "meal": slot,
            "kcal": round(recipe["kcal"] * servings), "protein_g": round(recipe["protein_g"] * servings),
            "protein_tags": recipe["protein_tags"], "cuisine": recipe["cuisine"],
            "ingredient_words": recipe.get("ingredient_words", [])}


def _passes(recipe: dict, profile: dict | None) -> bool:
    profile = profile or {}
    if set(recipe["allergens"]) & set(profile.get("allergens", [])):
        return False
    return profile.get("diet_style", "none") in recipe["diet_ok"]


def build_app(item_id: str, logged_meal: str | None, profile: dict | None, snapshot: list[dict]) -> dict | None:
    """App context for one item, or None when no meal is left today (after dinner)."""
    slot = NEXT_SLOT.get(logged_meal)
    if slot is None:
        return None
    pool = sorted((r for r in snapshot if slot in r["meal_types"] and _passes(r, profile)), key=lambda r: r["id"])
    mine = [dict(r, mine=True) for r in USER_DISHES
            if item_id in USER_DISH_ITEMS and slot in r["meal_types"] and _passes(r, profile)]
    if not pool:
        return None
    index = int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % len(pool)
    planned = pool[index]
    return {"next_meal": _option(planned, slot),
            "swaps": [_option(r, slot) for r in pool + mine if r["id"] != planned["id"]],
            "pantry": [], "recent_foods": {}, "rotate_key": item_id}
