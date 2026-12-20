"""Personal suggestion options from the user's app data (D-026).

Pure and deterministic. The app sends candidates (today's next planned meal, catalog swaps that
already pass its own restrictions, liked foods, pantry, foods logged this week); code picks one,
re-ranked by the user's tastes, and writes one line for the B2 suggestion pass. The model only
phrases it, and `mentions_option` checks that it did.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from pantry_pilot_models.demo.profile import CoachProfile, constraint_violations

NEXT_SLOT = {"breakfast": "lunch", "lunch": "dinner", "snack": "dinner", None: "dinner"}
LIKED_PROTEIN_BOOST = 2.0  # same weights as PantryPilot's diet.taste_score
LIKED_FOOD_BOOST = 2.0
DISLIKE_PENALTY = 3.0
RECENT_BOOST = 1.5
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
    mine: bool = False  # the user's own recipe (PantryPilot source == 'user')


class AppContext(BaseModel):
    """What the PantryPilot patch sends about the user's plan and food (raw facts, no ranking)."""

    model_config = ConfigDict(extra="ignore")

    next_meal: MealOption | None = None
    swaps: list[MealOption] = Field(default_factory=list)
    pantry: list[str] = Field(default_factory=list)
    recent_foods: dict[str, int] = Field(default_factory=dict)


class Choice(BaseModel):
    kind: Literal["planned", "swap", "liked", "pantry"]
    title: str
    line: str
    opener: str = ""  # prefilled start of the suggestion, so the dish is always named
    planned_title: str | None = None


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
    for food, count in recent.items():
        if count >= 2 and _words(food) and _words(food) <= _words(option.title):
            score += RECENT_BOOST
    return score


def _allowed(option: MealOption, profile: CoachProfile | None) -> bool:
    return not constraint_violations(option.title, profile)


def choose(
    app: AppContext | None,
    profile: CoachProfile | None,
    kcal_left: int | None,
    protein_left: int | None,
    logged_meal: str | None,
) -> Choice | None:
    """Pick at most one concrete option for the next suggestion, or None."""
    if app is None:
        return None
    slot = NEXT_SLOT.get(logged_meal)
    over = kcal_left is not None and kcal_left < 0
    # Over target the next meal still happens: look for a lighter one instead of one that "fits".
    room = None if kcal_left is None or over else kcal_left
    planned = app.next_meal if app.next_meal and _allowed(app.next_meal, profile) else None
    if slot and (planned or app.swaps):
        swaps = [s for s in app.swaps if _allowed(s, profile) and (room is None or s.kcal <= room)]
        if over:
            ceiling = planned.kcal - 150 if planned else 500
            swaps = [s for s in swaps if s.kcal <= ceiling]
        planned_ok = planned is not None and not over and (room is None or planned.kcal <= room)
        ideal = 500.0 if kcal_left is None or over else min(0.6 * kcal_left, 650.0)
        best_swap = max(
            swaps,
            key=lambda s: (taste(s, profile, app.recent_foods),
                           -s.kcal if over else -abs(s.kcal - ideal) // 100,
                           s.protein_g if (protein_left or 0) > 0 else 0, s.title),
            default=None,
        )
        planned_taste = taste(planned, profile, app.recent_foods) if planned else None
        if planned_ok and planned_taste is not None and planned_taste >= 0 and (
            best_swap is None or taste(best_swap, profile, app.recent_foods) < planned_taste + 2
        ):
            return Choice(kind="planned", title=planned.title,
                          line=_planned_line(planned, slot, profile, protein_left),
                          opener=_pick(PLANNED_OPENERS, planned.title, kcal_left).format(slot=slot, title=planned.title))
        if best_swap is not None:
            opener = (_pick(SWAP_OPENERS, best_swap.title, kcal_left) if planned
                      else "For {slot}, try {title}").format(slot=slot, title=best_swap.title)
            return Choice(kind="swap", title=best_swap.title, planned_title=planned.title if planned else None,
                          line=_swap_line(best_swap, planned, slot, profile, app, kcal_left), opener=opener)
    foods = [f for f in (profile.liked_foods if profile else []) if not constraint_violations(f, profile)]
    pantry = [f for f in app.pantry if not constraint_violations(f, profile)]
    if (protein_left or 0) > 15 and (foods or pantry):
        kind, food = ("liked", foods[0]) if foods else ("pantry", pantry[0])
        where = "a food they like" if kind == "liked" else "already in their kitchen"
        return Choice(kind=kind, title=food, opener=f"Add some {food}",
                      line=f"App option (the suggestion starts with it; finish with why it helps): {food}, {where}; about {protein_left} g protein still needed today.")
    return None


PLANNED_OPENERS = [
    "Your planned {slot}, {title},",
    "{title} is already on your {slot} plan, and it",
    "Stick with the {title} planned for {slot}:",
]
SWAP_OPENERS = [
    "Swap your planned {slot} for {title}",
    "Trade today's {slot} for {title}",
    "Try {title} for {slot} instead",
]
_FINISH = ("the suggestion starts with it; finish with one light, specific reason in under 15 words, "
           "not the kcal left")


def _pick(options: list[str], title: str, kcal_left: int | None) -> str:
    """Deterministic variety: the same situation always gets the same wording."""
    return options[sum(map(ord, f"{title}{kcal_left}")) % len(options)]


def _reasons(option: MealOption, profile: CoachProfile | None, protein_left: int | None) -> list[str]:
    why = []
    if protein_left and protein_left > 0 and option.protein_g >= 15:
        why.append(f"{round(option.protein_g)} g protein toward the {protein_left} g still needed")
    elif option.protein_g >= 25:
        why.append(f"{round(option.protein_g)} g protein")
    if option.mine:
        why.append("a recipe they added to the app themselves")
    liked = sorted(set(profile.liked_proteins) & set(option.protein_tags)) if profile else []
    if liked:
        why.append("made with " + ", ".join(t.replace("_", " or ") for t in liked) + ", which they like")
    if option.cuisine and profile and option.cuisine.lower() in profile.cuisine_preference.lower():
        why.append(f"{option.cuisine} food, their favourite")
    return why


def _planned_line(planned: MealOption, slot: str, profile: CoachProfile | None, protein_left: int | None) -> str:
    why = _reasons(planned, profile, protein_left) or ["a balanced plate"]
    return (f"App option ({_FINISH}): their planned {slot} today is {planned.title} "
            f"({round(planned.kcal)} kcal); reasons: " + "; ".join(why) + ".")


def _swap_line(swap: MealOption, planned: MealOption | None, slot: str, profile: CoachProfile | None,
               app: AppContext, kcal_left: int | None) -> str:
    why = []
    if planned is not None:
        why.append(f"instead of the planned {planned.title} ({round(planned.kcal)} kcal)")
    if kcal_left is not None and kcal_left < 0:
        why.append("lighter, since they are over target today")
    why += _reasons(swap, profile, None)
    return (f"App option ({_FINISH}; the app can swap it in): {swap.title} for {slot} "
            f"({round(swap.kcal)} kcal); reasons: " + "; ".join(why) + ".")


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
