"""Personal dish recommendations from app data (D-026)."""

from pantry_pilot_models.demo.profile import CoachProfile
from pantry_pilot_models.demo.suggest import (
    AppContext,
    MealOption,
    choose,
    meets,
    needs_of,
    short_name,
    taste,
    with_dish,
)

PLANNED = MealOption(title="Lemon Lentil Quinoa Bowl with carrots", kcal=480, protein_g=22,
                     protein_tags=["tofu_beans"])
SALMON = MealOption(title="Oven-Baked Salmon with broccoli", kcal=420, protein_g=35, protein_tags=["fish"])
CHILI = MealOption(title="Vegetarian Chili", kcal=380, protein_g=18, protein_tags=["tofu_beans"],
                   ingredient_words=["beans", "spinach", "onion"])
BEEF = MealOption(title="Beef and Broccoli", kcal=520, protein_g=38, protein_tags=["beef"])
PASTA = MealOption(title="One-Pan Spaghetti", kcal=480, protein_g=13, protein_tags=["beef"])
LEAN_VEG = "A lighter dinner with lean protein and veggies keeps things balanced."


def test_needs_are_read_from_the_suggestion() -> None:
    assert needs_of(LEAN_VEG) == {"light", "lean", "protein", "veg"}
    assert needs_of("Pair it with some beans or tofu later.") == {"beans"}
    assert needs_of("Enjoy it!") == set()


def test_dish_must_meet_every_need() -> None:
    assert meets(SALMON, {"light", "protein", "veg"})
    assert not meets(PASTA, {"protein"})  # 13 g: the h50_022 pasta problem
    assert not meets(MealOption(title="Spaghetti", kcal=300, protein_g=10, ingredient_words=["tomatoes"]), {"veg"})
    assert meets(CHILI, {"beans", "veg"}) and not meets(CHILI, {"fish"})


def test_planned_meal_kept_when_it_meets_the_needs() -> None:
    app = AppContext(next_meal=PLANNED, swaps=[CHILI])
    choice = choose(app, None, 700, None, "lunch", "Add some fiber at dinner.")
    assert choice.kind == "planned" and choice.slot == "dinner"


def test_swap_replaces_a_planned_meal_that_contradicts_the_suggestion() -> None:
    app = AppContext(next_meal=PASTA, swaps=[SALMON, CHILI])
    choice = choose(app, None, 700, None, "lunch", LEAN_VEG)
    assert choice.kind == "swap" and choice.title == SALMON.title


def test_no_dish_when_nothing_meets_the_needs_or_suggestion_is_about_tomorrow() -> None:
    app = AppContext(next_meal=PASTA, swaps=[CHILI])
    assert choose(app, None, 700, None, "lunch", "Have some fish tonight.") is None
    assert choose(AppContext(next_meal=PLANNED), None, 700, None, "lunch", "Eat lighter tomorrow.") is None


def test_liked_swap_beats_planned_meal() -> None:
    profile = CoachProfile(liked_proteins=["fish"])
    app = AppContext(next_meal=PLANNED, swaps=[CHILI, SALMON])
    choice = choose(app, profile, 700, None, "lunch", "")
    assert choice.title == SALMON.title and choice.why == "liked"


def test_over_target_needs_a_lighter_swap() -> None:
    heavy = MealOption(title="Skillet Mac and Cheese", kcal=700, protein_g=25)
    app = AppContext(next_meal=heavy, swaps=[CHILI, MealOption(title="Lasagna", kcal=650, protein_g=30)])
    choice = choose(app, None, -200, None, "snack", "")
    assert choice.kind == "swap" and choice.title == "Vegetarian Chili" and choice.why == "lighter"


def test_rotation_and_eaten_this_week_spread_the_picks() -> None:
    swaps = [SALMON, BEEF, MealOption(title="Turkey Salad", kcal=400, protein_g=27)]
    picks = {choose(AppContext(swaps=swaps, rotate_key=k), None, 900, None, "lunch", "").title
             for k in ("a", "b", "c", "d", "e", "f")}
    assert len(picks) >= 2
    app = AppContext(next_meal=BEEF, swaps=[SALMON], recent_foods={"beef and broccoli": 2})
    assert choose(app, None, 900, None, "lunch", "").kind == "planned"  # plan bonus 1.5 still beats the 1.0 penalty
    app = AppContext(next_meal=BEEF, swaps=[SALMON], recent_foods={"beef and broccoli": 2})
    assert taste(BEEF, CoachProfile(dislikes=["broccoli"]), {}) < 0


def test_users_own_recipe_wins() -> None:
    mine = MealOption(title="Grandma's Tomato Egg Noodles", kcal=450, protein_g=20, mine=True)
    choice = choose(AppContext(next_meal=PASTA, swaps=[CHILI, mine]), None, 700, None, "lunch", "")
    assert choice.title == mine.title and choice.why == "mine"


def test_liked_food_when_no_meal_slot_left() -> None:
    profile = CoachProfile(liked_foods=["greek yogurt"])
    choice = choose(AppContext(), profile, 300, 40, "dinner", "Add protein later.")
    assert choice.kind == "liked" and choice.title == "greek yogurt"
    assert choose(AppContext(), profile, 300, 40, "dinner", "Add some veggies.") is None
    assert choose(None, profile, 300, 40, "lunch", "") is None


def test_dish_sentence_follows_the_suggestion() -> None:
    choice = choose(AppContext(next_meal=PLANNED), None, 700, None, "lunch", "")
    out = with_dish("A lighter dinner keeps things balanced", choice)
    assert out.startswith("A lighter dinner keeps things balanced. ")
    assert "lemon lentil quinoa bowl" in out and not any(c.isdigit() for c in out)
    assert short_name("Salmon with mashed parsnips and potatoes") == "salmon with mashed parsnips and potatoes"
    assert short_name("Lemon lentil and quinoa bowl with carrots") == "lemon lentil and quinoa bowl"
    assert meets(BEEF, {"lean"}) and not meets(MealOption(title="Spaghetti", kcal=480, protein_g=26), {"lean"})
    assert short_name("西葫芦炒蛋饭 / Zucchini egg rice") == "zucchini egg rice"


def test_recently_recommended_dishes_rank_lower() -> None:
    swaps = [SALMON, BEEF]
    first = choose(AppContext(swaps=swaps), None, 900, None, "lunch", "")
    second = choose(AppContext(swaps=swaps), None, 900, None, "lunch", "", [first.title])
    assert second.title != first.title
