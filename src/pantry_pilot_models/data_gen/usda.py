"""FoodData Central search, scaling, and persistent query cache."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from pantry_pilot_models.harness.coaching_schema import ESTIMATE_KEYS

_NUTRIENTS = {
    "kcal": ("208", "1008", "2047", "2048"),
    "protein_g": ("203", "1003"),
    "carbs_g": ("205", "1005"),
    "fat_g": ("204", "1004"),
}


SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"
DATA_TYPES = ["Foundation", "SR Legacy", "Survey (FNDDS)"]


class USDAError(RuntimeError):
    """A failed FoodData Central request; `status` is the HTTP code or None."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _fetch(url: str, payload: dict) -> dict:
    # POST with a JSON body: the GET form rejects multi-word dataType values (HTTP 400).
    request = Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=20) as response:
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
    url = f"{SEARCH_URL}?{urlencode({'api_key': api_key})}"
    payload = {"query": query, "dataType": DATA_TYPES, "pageSize": 5}
    try:
        response = (fetch or _fetch)(url, payload)
    except HTTPError as error:
        try:
            detail = error.read().decode("utf-8", "replace")[:200]
        except Exception:
            detail = ""
        detail = detail.replace(api_key, "***") if api_key else detail
        raise USDAError(f"USDA search failed (HTTP {error.code}) {detail}".strip(),
                        error.code) from None
    except Exception:
        raise USDAError("USDA search failed") from None
    for food in response.get("foods", []):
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
