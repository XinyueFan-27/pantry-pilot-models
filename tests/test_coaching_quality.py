import pytest

from pantry_pilot_models.harness.coaching_quality import (
    budget_situation, find_cliches, first_word, mentions_budget, reply_quality_issues,
)


@pytest.mark.parametrize("context,kcal,expected", [
    ({"daily_target_kcal": None, "eaten_kcal_before": 500}, 300, ("no_target", None)),
    ({"daily_target_kcal": 2000, "eaten_kcal_before": 500}, 300, ("comfortable", 1200)),
    ({"daily_target_kcal": 2000, "eaten_kcal_before": 1400}, 300, ("tight", 300)),
    ({"daily_target_kcal": 2000, "eaten_kcal_before": 1900}, 300, ("over", -200)),
])
def test_budget_situation(context, kcal, expected):
    assert budget_situation(context, kcal) == expected


def test_cliches_and_budget_phrases():
    assert find_cliches("A real Power Move to kickstart lunch") == ["kickstart", "power move"]
    assert find_cliches("Crispy pork belly, respect.") == []
    assert mentions_budget("That puts you about 200 kcal over")
    assert mentions_budget("You're now past your daily target.")
    assert mentions_budget("about 300 calories left for dinner")
    assert not mentions_budget("Enjoy the pie and drink some water.")
    assert first_word("  'Well, that pie...") == "well"


def _record(before, tags=()):
    return {"context": {"goal": "lose", "daily_target_kcal": 2000, "eaten_kcal_before": before},
            "nutrition": {"kcal": 500}, "tags": list(tags)}


def test_reply_quality_issues():
    over = _record(1800)
    assert reply_quality_issues(over, "Churros win again.", "Go light at dinner.") == [
        "over-target reply does not mention the budget"]
    assert reply_quality_issues(over, "Churros win: about 300 kcal over.", "Go light.") == []
    distress = _record(1800, ["distress"])
    assert reply_quality_issues(distress, "Be gentle with yourself.", "Rest.") == []
    assert reply_quality_issues(distress, "That's 500 kcal.", "Rest.") == [
        "distress reply mentions calorie numbers"]
    assert reply_quality_issues(_record(100), "Kickstart!", "Eat.") == ["cliche (kickstart)"]
