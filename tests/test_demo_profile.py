"""Profile mapping, prompt line and constraint checks for coaching (D-025)."""

from pantry_pilot_models.demo.profile import (
    DOCTOR_LINE,
    CoachProfile,
    coach_goal,
    conservative,
    constraint_violations,
    has_deficit_advice,
    life_stage,
    profile_line,
    protein_left,
    query_terms,
    safe_suggestion,
)


def test_goal_maps_to_trained_values() -> None:
    assert coach_goal("lose_fat") == "lose"
    assert coach_goal("build_muscle") == "gain"
    assert coach_goal("tone_up") == "maintain"
    assert coach_goal(None) is None


def test_life_stage_bands() -> None:
    assert life_stage(15) == "teen"
    assert life_stage(30) == "adult"
    assert life_stage(70) == "older"
    assert life_stage(None) == "adult"
    assert life_stage(30, ["pregnant_or_breastfeeding"]) == "pregnant_lactating"


def test_allergen_and_diet_violations() -> None:
    p = CoachProfile(allergens=["peanut", "milk"], diet_style="vegetarian")
    assert constraint_violations("Spread some peanut butter on toast.", p) == ["peanut:peanut butter"]
    assert constraint_violations("Add grilled chicken to dinner.", p) == ["vegetarian:chicken"]
    assert constraint_violations("Try Greek yogurt with berries.", p)
    assert constraint_violations("Add lentils and spinach to dinner.", p) == []


def test_plant_versions_and_negations_are_allowed() -> None:
    p = CoachProfile(allergens=["milk"], diet_style="no_pork")
    assert constraint_violations("Use oat milk in your coffee.", p) == []
    assert constraint_violations("Order the burrito without cheese.", p) == []
    assert constraint_violations("Swap the bacon for eggs next time.", p) == []
    assert constraint_violations("Add bacon bits to the salad.", p) == ["no_pork:bacon"]


def test_excluded_and_disliked_items() -> None:
    p = CoachProfile(excluded_ingredients=["mushrooms"], dislikes=["broccoli"])
    assert constraint_violations("Add mushrooms and broccoli to the stir-fry.", p) == [
        "avoid:mushrooms",
        "avoid:broccoli",
    ]


def test_no_profile_means_no_violations() -> None:
    assert constraint_violations("Add chicken.", None) == []


def test_profile_line_lists_constraints_and_protein_left() -> None:
    p = CoachProfile(
        diet_style="vegetarian",
        allergens=["tree_nut"],
        liked_proteins=["eggs", "chicken", "tofu_beans"],
        protein_target_g=100,
        protein_eaten_before_g=40,
        life_stage="teen",
    )
    line = profile_line(p, meal_protein_g=20)
    assert "diet: vegetarian" in line
    assert "never suggest: tree nut" in line
    assert "likes: eggs, tofu or beans" in line  # chicken dropped: not vegetarian
    assert "about 40 g" in line
    assert "never on eating less" in line
    assert protein_left(p, 20) == 40
    assert profile_line(CoachProfile()) == ""
    assert profile_line(None) == ""


def test_conservative_mode_and_deficit_words() -> None:
    assert conservative(CoachProfile(life_stage="teen"))
    assert conservative(CoachProfile(health_flags=["chronic_condition"]))
    assert not conservative(CoachProfile())
    assert has_deficit_advice("Go for a smaller portion at dinner.")
    assert has_deficit_advice("Add fiber while staying within your 300 kcal buffer.")
    assert not has_deficit_advice("Add a glass of milk and some fruit.")


def test_safe_suggestion_respects_profile() -> None:
    p = CoachProfile(diet_style="vegan", liked_proteins=["chicken", "tofu_beans"],
                     health_flags=["diet_treatment"])
    text = safe_suggestion(p)
    assert "tofu or beans" in text and DOCTOR_LINE in text
    assert constraint_violations(text, p) == []


def test_query_terms_add_life_stage_words() -> None:
    assert "adolescence" in query_terms(CoachProfile(life_stage="teen"))
    assert "plant protein" in query_terms(CoachProfile(diet_style="vegan"))
    assert query_terms(CoachProfile()) == ""
