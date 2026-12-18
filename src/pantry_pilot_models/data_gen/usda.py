"""FoodData Central search, scaling, and persistent query cache."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from pantry_pilot_models.harness.coaching_schema import ESTIMATE_KEYS

_NUTRIENTS = {
    "kcal": ("208", "1008", "2047", "2048"),
    "protein_g": ("203", "1003"),
    "carbs_g": ("205", "1005"),
    "fat_g": ("204", "1004"),
}


def _fetch(url: str) -> dict:
    with urlopen(url, timeout=20) as response:
        return json.load(response)


def _per100g(food: dict) -> dict:
    values = {}
    for row in food.get("foodNutrients", []):
        nutrient = row.get("nutrient", {})
        value = row.get("value", row.get("amount"))
        if type(value) in (int, float) and math.isfinite(value) and value >= 0:
            for key in ("nutrientNumber", "nutrientId"):
                if key in row:
                    values.setdefault(str(row[key]), value)
            for key in ("number", "id"):
                if key in nutrient:
                    values.setdefault(str(nutrient[key]), value)
    return {
        name: next((values[code] for code in codes if code in values), None)
        for name, codes in _NUTRIENTS.items()
    }


def search_food(query: str, api_key: str, *, fetch=None) -> dict | None:
    params = urlencode({
        "query": query,
        "api_key": api_key,
        "dataType": "Foundation,SR Legacy,Survey (FNDDS)",
        "pageSize": 5,
    })
    try:
        response = (fetch or _fetch)(f"https://api.nal.usda.gov/fdc/v1/foods/search?{params}")
    except HTTPError as error:
        status = error.code
        raise RuntimeError(f"USDA search failed (HTTP {status})") from None
    except Exception:
        raise RuntimeError("USDA search failed") from None
    for food in response["foods"]:
        per100g = _per100g(food)
        if all(value is not None for value in per100g.values()):
            if type(food.get("fdcId")) is int and isinstance(food.get("description"), str):
                return {"fdc_id": food["fdcId"], "description": food["description"], "per100g": per100g}
    return None


def scale(per100g: dict, portion_g: float) -> dict:
    return {key: round(per100g[key] * portion_g / 100) for key in ESTIMATE_KEYS}


class FoodCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    @staticmethod
    def normalize(query: str) -> str:
        return " ".join(query.casefold().split())

    def search(self, query: str, api_key: str, *, fetch=None) -> dict | None:
        key = self.normalize(query)
        if key not in self.entries:
            result = search_food(key, api_key, fetch=fetch)
            entries = {**self.entries, key: result}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                   delete=False) as temporary:
                temp_path = Path(temporary.name)
                try:
                    json.dump(entries, temporary, ensure_ascii=False, indent=2)
                    temporary.close()
                    temp_path.replace(self.path)
                finally:
                    temp_path.unlink(missing_ok=True)
            self.entries = entries
        return self.entries[key]
