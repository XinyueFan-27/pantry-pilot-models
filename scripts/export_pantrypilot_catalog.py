"""Export a compact recipe snapshot from a PantryPilot checkout for offline evaluation (D-026).

    python scripts/export_pantrypilot_catalog.py ~/pantry-pilot/pantry-pilot data/eval/catalog_snapshot.json

Run with an interpreter that has PantryPilot's requirements. Writes only public catalog facts.
"""

import json
import sys
from pathlib import Path

root, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2])
sys.path.insert(0, str(root))

from app.core import load_catalog, recipe_allergens, restriction_errors  # noqa: E402
from app.diet import _data, ingredient_words  # noqa: E402
from app.schemas import Profile  # noqa: E402

catalog = load_catalog(root / "data")
tags = _data()["protein_tags"]
styles = ["none", "vegetarian", "vegan", "pescatarian", "no_pork", "halal"]
rows = []
for recipe in catalog["recipes"]:
    if recipe.get("archived") or recipe.get("quantities_complete") is False:
        continue
    ids = {row["ingredient_id"] for row in recipe["ingredients"]}
    nutrition = recipe["nutrition_per_serving"]
    rows.append({
        "id": recipe["id"],
        "title": recipe["title"],
        "cuisine": recipe.get("cuisine", ""),
        "meal_types": recipe.get("meal_types", ["breakfast", "lunch", "dinner"]),
        "kcal": round(nutrition["kcal"]),
        "protein_g": round(nutrition["protein_g"]),
        "allergens": sorted(recipe_allergens(recipe, catalog)),
        "protein_tags": sorted(t for t, members in tags.items() if ids & set(members)),
        "diet_ok": [s for s in styles if not restriction_errors(recipe, Profile(diet_style=s), catalog)],
        "ingredient_words": sorted({w for i in ids for w in ingredient_words(i, catalog)}),
    })
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
print(f"{len(rows)} recipes -> {out}")
