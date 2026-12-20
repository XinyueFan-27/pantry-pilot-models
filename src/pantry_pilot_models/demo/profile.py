"""User profile for coaching: app-side mapping, prompt line and constraint checks (D-025).

Pure and deterministic. The app computes numbers (targets, protein left) and passes facts;
the model only sees a short line in the suggestion pass. Raw height, weight, age and sex
never reach the model.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AppGoal = Literal["lose_fat", "build_muscle", "maintain", "tone_up"]
LifeStage = Literal["teen", "adult", "older", "pregnant_lactating"]

_GOAL_MAP: dict[str, str] = {
    "lose_fat": "lose",
    "build_muscle": "gain",
    "maintain": "maintain",
    "tone_up": "maintain",
}

# Words that put a food in a group; matched as whole words, plural "s" allowed.
_ALLERGEN_WORDS: dict[str, list[str]] = {
    "milk": ["milk", "dairy", "yogurt", "yoghurt", "cheese", "cottage cheese", "butter", "cream",
             "whey", "latte", "kefir", "ice cream", "greek yogurt", "paneer", "ghee"],
    "egg": ["egg", "omelet", "omelette", "frittata", "mayo", "mayonnaise"],
    "fish": ["fish", "salmon", "tuna", "cod", "sardine", "mackerel", "tilapia", "trout", "anchovy"],
    "shellfish": ["shellfish", "shrimp", "prawn", "crab", "lobster", "clam", "oyster", "mussel",
                  "scallop"],
    "tree_nut": ["almond", "walnut", "cashew", "pecan", "pistachio", "hazelnut", "macadamia",
                 "nut", "mixed nuts", "trail mix"],
    "peanut": ["peanut", "peanut butter", "trail mix"],
    "wheat": ["wheat", "bread", "toast", "pasta", "bagel", "cracker", "couscous", "flour tortilla",
              "wrap", "sandwich", "noodle", "cereal", "granola", "pita", "seitan"],
    "soy": ["soy", "tofu", "edamame", "tempeh", "soy milk", "miso"],
    "sesame": ["sesame", "tahini", "hummus"],
}
_MEAT = ["chicken", "beef", "pork", "turkey", "lamb", "steak", "bacon", "ham", "sausage",
         "jerky", "meat", "meatball", "burger", "pepperoni", "salami", "prosciutto"]
_PORK = ["pork", "bacon", "ham", "pepperoni", "salami", "prosciutto", "chorizo", "pork belly"]
_ALCOHOL = ["beer", "wine", "cocktail", "vodka", "whiskey", "rum"]
_DIET_WORDS: dict[str, list[str]] = {
    "vegetarian": _MEAT + _ALLERGEN_WORDS["fish"] + _ALLERGEN_WORDS["shellfish"],
    "vegan": _MEAT + _ALLERGEN_WORDS["fish"] + _ALLERGEN_WORDS["shellfish"]
    + _ALLERGEN_WORDS["milk"] + _ALLERGEN_WORDS["egg"] + ["honey"],
    "pescatarian": _MEAT,
    "no_pork": _PORK,
    "halal": _PORK + _ALCOHOL,
}
_PROTEIN_LABELS: dict[str, str] = {"tofu_beans": "tofu or beans", "eggs": "eggs"}

_NEGATION = re.compile(
    r"\b(without|no|skip|skipping|instead of|rather than|avoid|hold the|swap out|swap|"
    r"not|never|free|minus|leave out)\b[\w\s,-]{0,20}$",
    re.IGNORECASE,
)
_DEFICIT = re.compile(
    r"smaller portion|half (the|a) portion|cut (back|down)|fewer calories|lighter (dinner|lunch|meal|"
    r"breakfast|option)|eat less|skip|calorie deficit|stay under|keep it under|low[- ]calorie|"
    r"trim|cutting|stay(ing)? (within|under)|within your \d+ ?kcal",
    re.IGNORECASE,
)
DOCTOR_LINE = "Check with your doctor or dietitian for advice that fits you."


class CoachProfile(BaseModel):
    """The slice of PantryPilot's profile that coaching uses."""

    model_config = ConfigDict(extra="ignore")

    goal: AppGoal | None = None
    life_stage: LifeStage = "adult"
    diet_style: str = "none"
    allergens: list[str] = Field(default_factory=list)
    excluded_ingredients: list[str] = Field(default_factory=list)
    dislikes: list[str] = Field(default_factory=list)
    liked_proteins: list[str] = Field(default_factory=list)
    liked_foods: list[str] = Field(default_factory=list)
    cuisine_preference: str = ""
    health_flags: list[str] = Field(default_factory=list)
    protein_target_g: float | None = None
    protein_eaten_before_g: float | None = None


def coach_goal(app_goal: str | None) -> str | None:
    """Map PantryPilot's profile goal to the trained `context.goal` value."""
    return _GOAL_MAP.get(app_goal or "")


def life_stage(age: int | None, health_flags: list[str] | None = None) -> LifeStage:
    """Coarse life stage from age and health flags; the raw age is not passed on."""
    if "pregnant_or_breastfeeding" in (health_flags or []):
        return "pregnant_lactating"
    if age is not None and age < 18:
        return "teen"
    if age is not None and age >= 65:
        return "older"
    return "adult"


def conservative(profile: CoachProfile | None) -> bool:
    """Teens and users with any health flag get no calorie-cutting suggestions."""
    return profile is not None and (profile.life_stage == "teen" or bool(profile.health_flags))


def protein_left(profile: CoachProfile | None, meal_protein_g: float) -> int | None:
    if profile is None or profile.protein_target_g is None or profile.protein_eaten_before_g is None:
        return None
    return int(round(profile.protein_target_g - profile.protein_eaten_before_g - meal_protein_g))


def _clean(items: list[str]) -> list[str]:
    return [" ".join(str(i).split()) for i in items if str(i).strip()]


def _labels(items: list[str]) -> list[str]:
    return [_PROTEIN_LABELS.get(i, i).replace("_", " ") for i in _clean(items)]


def _allowed_proteins(profile: CoachProfile) -> list[str]:
    return [p for p in _labels(profile.liked_proteins) if not constraint_violations(p, profile)]


def profile_line(profile: CoachProfile | None, meal_protein_g: float = 0.0) -> str:
    """One line for the suggestion pass, or "" when the profile adds nothing."""
    if profile is None:
        return ""
    parts: list[str] = []
    if profile.diet_style and profile.diet_style != "none":
        parts.append(f"diet: {profile.diet_style.replace('_', ' ')}")
    avoid = _labels(profile.allergens) + _clean(profile.excluded_ingredients)
    if avoid:
        parts.append("never suggest: " + ", ".join(avoid))
    if profile.dislikes:
        parts.append("dislikes: " + ", ".join(_clean(profile.dislikes)))
    likes = _allowed_proteins(profile) + _clean(profile.liked_foods)
    if likes:
        parts.append("likes: " + ", ".join(likes[:6]))
    if profile.cuisine_preference.strip():
        parts.append("cuisine: " + profile.cuisine_preference.strip())
    left = protein_left(profile, meal_protein_g)
    if left is not None and left > 0:
        parts.append(f"protein still needed today: about {left} g")
    if profile.life_stage == "teen":
        parts.append("teenager: focus on enough nutrition, never on eating less")
    elif profile.life_stage == "pregnant_lactating":
        parts.append("pregnant or breastfeeding: focus on nutrient-dense foods, never on eating less")
    elif profile.life_stage == "older":
        parts.append("older adult: protein, calcium and vitamin D matter")
    if profile.health_flags and profile.life_stage != "pregnant_lactating":
        parts.append("has a health condition: no calorie cutting")
    if not parts:
        return ""
    return "Profile (the suggestion must respect it): " + "; ".join(parts) + "."


# Plant versions that do not contain the allergen ("peanut butter" has no milk).
_PLANT_PREFIX = r"(?<!peanut )(?<!almond )(?<!cashew )(?<!oat )(?<!soy )(?<!rice )(?<!coconut )"


def _word_pattern(word: str) -> re.Pattern[str]:
    escaped = r"\s+".join(re.escape(w) for w in word.lower().split())
    prefix = _PLANT_PREFIX if word in ("butter", "milk", "cream", "yogurt", "cheese") else ""
    return re.compile(rf"\b{prefix}{escaped}(e?s)?\b", re.IGNORECASE)


def _hits(text: str, words: list[str]) -> list[str]:
    """The first word of the group found in `text` (outside a negation), as a 0- or 1-item list."""
    for word in sorted(words, key=len, reverse=True):
        for match in _word_pattern(word).finditer(text):
            if not _NEGATION.search(text[: match.start()]):
                return [word]
    return []


def constraint_violations(text: str, profile: CoachProfile | None) -> list[str]:
    """Foods in `text` that the profile rules out (allergens, diet style, excluded, dislikes).

    A mention right after a negation ("without cheese", "instead of bacon") is allowed.
    """
    if profile is None or not text:
        return []
    found: list[str] = []
    for allergen in profile.allergens:
        found += [f"{allergen}:{w}" for w in _hits(text, _ALLERGEN_WORDS.get(allergen, [allergen]))]
    found += [f"{profile.diet_style}:{w}" for w in _hits(text, _DIET_WORDS.get(profile.diet_style, []))]
    for item in _clean(profile.excluded_ingredients) + _clean(profile.dislikes):
        found += [f"avoid:{w}" for w in _hits(text, [item])]
    return found


def has_deficit_advice(text: str) -> bool:
    return bool(_DEFICIT.search(text or ""))


def safe_suggestion(profile: CoachProfile | None) -> str:
    """Fallback suggestion that cannot break the profile's constraints."""
    proteins = _allowed_proteins(profile) if profile else []
    if proteins:
        text = f"Pair your next meal with a protein you enjoy, like {proteins[0]}, plus some vegetables."
    else:
        text = "Make your next meal a balanced plate with vegetables and a protein that fits your diet."
    if profile is not None and profile.health_flags:
        text = f"{text.rstrip('.')}. {DOCTOR_LINE}"
    return text


def query_terms(profile: CoachProfile | None) -> str:
    """Extra retrieval words so the DGA life-stage and diet sections can surface."""
    if profile is None:
        return ""
    terms = {
        "teen": "adolescence growth protein calcium iron",
        "pregnant_lactating": "pregnant lactating women iron folate nutrient-dense",
        "older": "older adults protein vitamin D calcium",
        "adult": "",
    }[profile.life_stage]
    if profile.diet_style in ("vegetarian", "vegan"):
        terms += " plant protein beans lentils tofu"
    if profile.goal == "build_muscle":
        terms += " protein muscle"
    return " ".join(terms.split())
