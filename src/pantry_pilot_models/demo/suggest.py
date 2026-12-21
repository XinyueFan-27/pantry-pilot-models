"""Personal dish recommendations from the user's app data (D-026).

Pure and deterministic. The app sends candidates (today's next planned meal, catalog swaps that
already pass its own restrictions, liked foods, pantry, foods eaten this week). After the model has
written its suggestion, code picks one dish that meets what the suggestion asked for (protein,
light, veggies, beans, fish), ranked by the user's tastes and rotated for variety, and appends one
sentence naming it (`with_dish`). The model's own words are never changed.
"""

from __future__ import annotations

import hashlib
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from pantry_pilot_models.demo.profile import CoachProfile, constraint_violations

NEXT_SLOT = {"breakfast": "lunch", "lunch": "dinner", "snack": "dinner", None: "dinner"}
LIKED_PROTEIN_BOOST = 2.0  # same weights as PantryPilot's diet.taste_score
LIKED_FOOD_BOOST = 2.0
DISLIKE_PENALTY = 3.0
MINE_BOOST = 2.0  # a dish the user added to the app themselves is an explicit preference  # a food logged twice or more this week counts as a revealed preference
_STOP = {"with", "and", "the", "a", "of", "in", "on", "style", "quick", "easy", "bowl"}


class MealOption(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str
    kcal: float
    protein_g: float = 0.0
    recipe_id: str | None = None
    meal: str | None = None
    protein_tags: list[str] = Field(default_factory=list)
    cuisine: str = ""
    taste: float | None = None  # PantryPilot's taste_score when the app sends it
    ingredient_words: list[str] = Field(default_factory=list)
    mine: bool = False  # the user's own recipe (PantryPilot source == 'user')


class AppContext(BaseModel):
    """What the PantryPilot patch sends about the user's plan and food (raw facts, no ranking)."""

    model_config = ConfigDict(extra="ignore")

    next_meal: MealOption | None = None
    swaps: list[MealOption] = Field(default_factory=list)
    pantry: list[str] = Field(default_factory=list)
    recent_foods: dict[str, int] = Field(default_factory=dict)
    rotate_key: str = ""  # date and meal in the app, item id in evaluation


class Choice(BaseModel):
    kind: Literal["planned", "swap", "liked", "pantry"]
    title: str
    line: str = ""
    planned_title: str | None = None
    slot: str | None = None
    why: Literal["mine", "liked", "protein", "lighter", ""] = ""


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOP and len(w) > 2}


def taste(option: MealOption, profile: CoachProfile | None, recent: dict[str, int]) -> float:
    """Taste score: the app's own score if sent, else the same weights here; plus repeat foods."""
    if option.taste is not None:
        score = option.taste
    else:
        score = 0.0
        if profile is not None:
            score += LIKED_PROTEIN_BOOST * len(set(profile.liked_proteins) & set(option.protein_tags))
            for food in profile.liked_foods:
                if _words(food) and (_words(food) <= _words(option.title) or food.lower() == option.cuisine.lower()):
                    score += LIKED_FOOD_BOOST
            for item in profile.dislikes:
                if _words(item) and _words(item) <= _words(option.title):
                    score -= DISLIKE_PENALTY
    if option.mine:
        score += MINE_BOOST
    return score


def _allowed(option: MealOption, profile: CoachProfile | None) -> bool:
    return not constraint_violations(option.title, profile)


NEEDS = {
    "protein": r"\bprotein",
    "lean": r"\blean\b",
    "light": r"\blight(er)?\b|\bsmaller\b|\bsmall portion",
    "veg": r"\bveg(gie|gies|etable|etables)?\b|\bgreens\b|\bfib(er|re)\b|\bsalad\b",
    "beans": r"\bbeans?\b|\blentils?\b|\blegumes?\b|\btofu\b|\bchickpeas?\b",
    "fish": r"\bfish\b|\bsalmon\b|\bomega",
}
VEG_WORDS = {"broccoli", "spinach", "carrot", "carrots", "zucchini", "kale", "lettuce",
             "cabbage", "mushroom", "mushrooms", "cucumber", "peas", "cauliflower", "eggplant", "squash",
             "asparagus", "celery", "parsnip", "parsnips", "greens", "salad", "vegetable", "vegetables",
             "veggie", "veggies", "bok", "choy", "arugula", "chard"}
BEAN_WORDS = {"bean", "beans", "lentil", "lentils", "tofu", "chickpea", "chickpeas", "edamame"}
FISH_WORDS = {"fish", "salmon", "tuna", "cod", "shrimp", "tilapia", "sardines"}
LIGHT_KCAL = 500
PROTEIN_G = 20
PROTEIN_SHARE = 0.20  # protein kcal / dish kcal: pasta and rice dishes with a little meat fall short
LEAN_SHARE = 0.25
PLANNED_BONUS = 1.5  # keep the plan unless a liked dish or the user's own recipe is on offer
EATEN_PENALTY = 1.0
ROTATE_TOP = 5  # equally good swaps rotate by date and meal
RECENT_PICKS = 6  # the gateway remembers this many recommended dishes
PICKED_PENALTY = 2.0  # recommended lately: try something else unless it is clearly the best fit  # eaten this week: rotate to something else


def needs_of(suggestion: str) -> set[str]:
    """What the model's own suggestion asked for, so the dish never contradicts it (Melody, 12/21)."""
    return {need for need, pattern in NEEDS.items() if re.search(pattern, suggestion, re.I)}


def _all_words(option: MealOption) -> set[str]:
    return set(re.findall(r"[a-z]+", option.title.lower())) | set(option.ingredient_words)


def meets(option: MealOption, needs: set[str]) -> bool:
    words = _all_words(option)
    share = 4 * option.protein_g / option.kcal if option.kcal > 0 else 0.0
    checks = {
        "protein": option.protein_g >= PROTEIN_G and share >= PROTEIN_SHARE,
        "lean": option.protein_g >= PROTEIN_G and share >= LEAN_SHARE,
        "light": option.kcal <= LIGHT_KCAL,
        "veg": bool(words & VEG_WORDS),
        "beans": bool(words & BEAN_WORDS) or "tofu_beans" in option.protein_tags,
        "fish": bool(words & FISH_WORDS) or "fish" in option.protein_tags,
    }
    return all(checks[n] for n in needs)


def _eaten(option: MealOption, recent: dict[str, int]) -> bool:
    return any(_words(food) and _words(food) <= _words(option.title) for food in recent)


def _rotate(items: list, key: str) -> object:
    return items[int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(items)]


def choose(
    app: AppContext | None,
    profile: CoachProfile | None,
    kcal_left: int | None,
    protein_left: int | None,
    logged_meal: str | None,
    suggestion: str = "",
    recently_picked: list[str] | None = None,
) -> Choice | None:
    """Pick at most one concrete dish that matches what the suggestion asked for, or None.

    Candidates: the next planned meal and the app's allowed swaps, then liked foods and pantry.
    Score: taste (+2 for keeping the plan, -1 if eaten this week); the top five rotate by
    `app.rotate_key` (date and meal in the app), so the same dish does not come back every time.
    """
    if app is None or re.search(r"\btomorrow\b", suggestion, re.I):
        return None
    needs = needs_of(suggestion)
    if (protein_left or 0) > 15:
        needs.add("protein")
    slot = NEXT_SLOT.get(logged_meal)
    over = kcal_left is not None and kcal_left < 0
    planned = app.next_meal if app.next_meal and _allowed(app.next_meal, profile) else None
    if slot and (planned or app.swaps):
        room = None if kcal_left is None or over else kcal_left
        ceiling = (planned.kcal - 150 if planned else LIGHT_KCAL) if over else None
        pool = [s for s in app.swaps if _allowed(s, profile) and (room is None or s.kcal <= room)
                and (ceiling is None or s.kcal <= ceiling) and meets(s, needs)]
        if planned is not None and not over and (room is None or planned.kcal <= room) and meets(planned, needs):
            pool.append(planned)

        def score(option: MealOption) -> float:
            value = taste(option, profile, app.recent_foods)
            value += PLANNED_BONUS if option is planned else 0.0
            value -= EATEN_PENALTY if _eaten(option, app.recent_foods) else 0.0
            return value - PICKED_PENALTY * (recently_picked or []).count(option.title)

        ranked = sorted(pool, key=lambda o: (-score(o), o.title))
        if ranked:
            best = ranked[0] if ranked[0] is planned else _rotate(
                [o for o in ranked[:ROTATE_TOP] if o is not planned and score(o) >= score(ranked[0]) - 0.5],
                app.rotate_key)
            kind = "planned" if best is planned else "swap"
            return Choice(kind=kind, title=best.title, slot=slot,
                          planned_title=planned.title if planned and kind == "swap" else None,
                          why=_why(best, profile, protein_left, over))
    if needs - {"protein"}:
        return None
    foods = [f for f in (profile.liked_foods if profile else []) if not constraint_violations(f, profile)]
    pantry = [f for f in app.pantry if not constraint_violations(f, profile)]
    if (protein_left or 0) > 15 and (foods or pantry):
        kind, food = ("liked", foods[0]) if foods else ("pantry", pantry[0])
        return Choice(kind=kind, title=food, why="protein")
    return None


def _pick(options: list[str], title: str, kcal_left: int | None) -> str:
    """Deterministic variety: the same situation always gets the same wording."""
    return options[sum(map(ord, f"{title}{kcal_left}")) % len(options)]


def _why(option: MealOption, profile: CoachProfile | None, protein_left: int | None, over: bool) -> str:
    if over:
        return "lighter"
    if option.mine:
        return "mine"
    if profile and set(profile.liked_proteins) & set(option.protein_tags):
        return "liked"
    if (protein_left or 0) > 0 and option.protein_g >= 20:
        return "protein"
    return ""


def short_name(title: str) -> str:
    """A dish name that reads well mid-sentence: English part, before "with" or a comma, lower case."""
    name = re.sub(r"^howtocook\s+", "", title.split(" / ")[-1], flags=re.I)
    head = re.split(r"\s+with\s+", name)[0].strip()
    if len(head.split()) >= 2:  # "Salmon with mashed parsnips" -> salmon; "Rice with Chicken" stays whole
        name = head
    elif len(re.split(r"\s+with\s+", name)) > 1 and len(head.split()) == 1:
        name = name if len(name.split()) <= 6 else " ".join(name.split()[:6])
    if "," in name and len(name.split(",")[0].split()) >= 2:
        name = name.split(",")[0]
    words = name.split()
    if len(words) > 6:
        name = " ".join(words[:5])
    return name.lower().replace(" & ", " and ")


PLANNED_SENTENCES = [
    "The {name} already on your {slot} plan fits that nicely{tail}.",
    "Your planned {slot}, {name}, works well for this{tail}.",
    "Sticking with the {name} planned for {slot} keeps you on track{tail}.",
]
SWAP_SENTENCES = [
    "If you fancy a change, {name} is an easy {slot} swap in the app{tail}.",
    "One idea: switch {slot} to {name}{tail}.",
    "{Name} would make a good {slot} swap{tail}.",
]
TAILS = {"liked": ", and it has a protein you like", "protein": ", with plenty of protein",
         "mine": "", "lighter": "", "": ""}


def dish_sentence(choice: Choice) -> str:
    """One sentence that names the chosen dish, appended after the model's own suggestion (D-026).

    Deterministic, no numbers, so it adds no facts the model could get wrong.
    """
    name, slot = short_name(choice.title), choice.slot or "your next meal"
    tail = TAILS[choice.why]
    if choice.kind == "planned":
        text = _pick(PLANNED_SENTENCES, choice.title, None)
    elif choice.kind == "swap" and choice.why == "mine":
        text = "Your own {name} recipe would be a great pick for {slot}{tail}."
    elif choice.kind == "swap" and choice.why == "lighter":
        text = "For {slot}, swapping to the lighter {name} in the app helps balance the day."
    elif choice.kind == "swap":
        text = _pick(SWAP_SENTENCES, choice.title, None)
    else:
        text = "Some {name} would be an easy way to add protein."
    return text.format(name=name, Name=name[:1].upper() + name[1:], slot=slot, tail=tail)


def with_dish(suggestion: str, choice: Choice) -> str:
    """The model's suggestion, unchanged, plus the dish sentence (none when it talks about tomorrow)."""
    base = suggestion.strip()
    if re.search(r"\btomorrow\b", base, re.I):
        return base
    if base and base[-1] not in ".!?":
        base += "."
    return f"{base} {dish_sentence(choice)}".strip()


def mentions_option(suggestion: str, choice: Choice) -> bool:
    """True when the suggestion names the chosen dish or food (most of its content words)."""
    words = _words(choice.title)
    if not words:
        return choice.title.lower() in suggestion.lower()
    hit = len(words & _words(suggestion))
    return hit >= max(1, round(0.6 * len(words)))


def template(choice: Choice) -> str:
    """Fallback sentence when the model does not name the option."""
    if choice.kind == "planned":
        return f"Your planned {choice.title} is a good fit for your next meal."
    if choice.kind == "swap":
        tail = f" instead of {choice.planned_title}" if choice.planned_title else ""
        return f"For your next meal, try {choice.title}{tail}; you can swap it in the app."
    return f"Add some {choice.title} to your next meal for protein."
