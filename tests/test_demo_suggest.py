"""Personal suggestion options from app data (D-026)."""

from pantry_pilot_models.demo.profile import CoachProfile
from pantry_pilot_models.demo.suggest import (
    AppContext,
    MealOption,
    choose,
    mentions_option,
    short_name,
    taste,
    template,
    with_dish,
)

PLANNED = MealOption(title="Lemon Lentil Quinoa Bowl", kcal=480, protein_g=22, protein_tags=["tofu_beans"])
SALMON = MealOption(title="Oven-Baked Salmon", kcal=420, protein_g=35, protein_tags=["fish"])
CHILI = MealOption(title="Vegetarian Chili", kcal=380, protein_g=18, protein_tags=["tofu_beans"])
BEEF = MealOption(title="Beef and Broccoli", kcal=520, protein_g=38, protein_tags=["beef"])


def test_planned_meal_kept_when_it_fits_and_is_liked_enough() -> None:
    app = AppContext(next_meal=PLANNED, swaps=[CHILI])
    choice = choose(app, None, kcal_left=700, protein_left=None, logged_meal="lunch")
    assert choice.kind == "planned" and "planned dinner" in choice.line
    assert "Lemon Lentil Quinoa Bowl" in choice.opener


def test_liked_swap_beats_planned_meal() -> None:
    profile = CoachProfile(liked_proteins=["fish"])
    app = AppContext(next_meal=PLANNED, swaps=[CHILI, SALMON])
    choice = choose(app, profile, kcal_left=700, protein_left=30, logged_meal="lunch")
    assert choice.kind == "swap" and choice.title == "Oven-Baked Salmon"
    assert "fish, which they like" in choice.line and "instead of the planned" in choice.line


def test_over_target_needs_a_lighter_swap() -> None:
    heavy = MealOption(title="Skillet Mac and Cheese", kcal=700, protein_g=25)
    app = AppContext(next_meal=heavy, swaps=[CHILI, SALMON])
    choice = choose(app, None, kcal_left=-200, protein_left=None, logged_meal="snack")
    assert choice.kind == "swap" and choice.title == "Vegetarian Chili"
    assert "over target" in choice.line and "Vegetarian Chili" in choice.opener


def test_recent_foods_and_dislikes_shift_taste() -> None:
    profile = CoachProfile(dislikes=["broccoli"])
    assert taste(BEEF, profile, {}) < 0
    assert taste(SALMON, None, {"salmon": 3}) == 1.5
    assert taste(MealOption(title="x", kcal=1, taste=4), None, {}) == 4


def test_constraints_filter_options() -> None:
    profile = CoachProfile(diet_style="vegetarian")
    app = AppContext(next_meal=BEEF, swaps=[SALMON, CHILI])
    choice = choose(app, profile, kcal_left=800, protein_left=None, logged_meal="lunch")
    assert choice.title == "Vegetarian Chili"


def test_liked_food_when_no_meal_slot_left() -> None:
    profile = CoachProfile(liked_foods=["greek yogurt"])
    app = AppContext(next_meal=None, swaps=[])
    choice = choose(app, profile, kcal_left=300, protein_left=40, logged_meal="dinner")
    assert choice.kind == "liked" and "greek yogurt" in choice.line
    assert choose(AppContext(), None, 300, None, "dinner") is None
    assert choose(None, profile, 300, 40, "lunch") is None


def test_mentions_and_template() -> None:
    choice = choose(AppContext(next_meal=PLANNED), None, 700, None, "lunch")
    assert mentions_option("Your lemon lentil quinoa bowl tonight covers it.", choice)
    assert not mentions_option("Add lean protein and veggies.", choice)
    assert mentions_option(template(choice), choice)


def test_users_own_recipe_wins_ties() -> None:
    mine = MealOption(title="Grandma's Tomato Egg Noodles", kcal=450, protein_g=20, mine=True)
    app = AppContext(next_meal=PLANNED, swaps=[CHILI, mine])
    choice = choose(app, None, kcal_left=700, protein_left=None, logged_meal="lunch")
    assert choice.title == "Grandma's Tomato Egg Noodles" and "added to the app themselves" in choice.line


def test_dish_sentence_follows_the_suggestion() -> None:
    choice = choose(AppContext(next_meal=PLANNED), None, 700, 30, "lunch")
    out = with_dish("A lighter dinner with lean protein keeps things balanced", choice)
    assert out.startswith("A lighter dinner with lean protein keeps things balanced. ")
    assert "lemon lentil quinoa bowl" in out and not any(c.isdigit() for c in out)
    assert with_dish("Plan a lighter dinner tomorrow.", choice) == "Plan a lighter dinner tomorrow."
    assert short_name("Salmon with mashed parsnips and potatoes") == "salmon"
    assert short_name("西葫芦炒蛋饭 / Zucchini egg rice") == "zucchini egg rice"
