"""Intent output guard (D-027)."""

import json

from pantry_pilot_models.demo.intent_guard import allowed_ids, guard_intent

CONTENT = json.dumps({"today": "2026-11-01", "catalog": [{"id": "one-pan-spaghetti"}],
                      "current_meals": [{"meal": "lunch", "recipe_id": "tofu-bowl"}], "message": "x"})


def _intent(**kw: object) -> str:
    base = {"action": "replace", "date": "2026-11-03", "meal": "lunch", "recipe_id": None, "dish_name": None,
            "details": None, "food_name": None, "amount": None, "wants_adjust": None}
    return json.dumps({**base, **kw})


def test_known_recipe_passes_unknown_becomes_clarify() -> None:
    ok = _intent(recipe_id="one-pan-spaghetti")
    assert guard_intent(ok, CONTENT) == (ok, None)
    text, reason = guard_intent(_intent(recipe_id="shrimp_tacos"), CONTENT)
    assert reason == "unknown_recipe"
    assert json.loads(text)["action"] == "clarify" and json.loads(text)["date"] == "2026-11-03"


def test_invalid_output_becomes_clarify_and_unreadable_context_is_left_alone() -> None:
    text, reason = guard_intent('{"action": "lock_in"}', CONTENT)
    assert reason == "invalid" and json.loads(text)["action"] == "clarify"
    assert allowed_ids("not json") is None
    unknown = _intent(recipe_id="x")
    assert guard_intent(unknown, "not json") == (unknown, None)
    assert allowed_ids(CONTENT) == {"one-pan-spaghetti", "tofu-bowl"}


def test_invented_id_snaps_to_the_single_matching_catalog_id() -> None:
    content = json.dumps({"catalog": [{"id": "fitness:tuna-bean-melt"}, {"id": "fitness:tuna-bean-casserole"}],
                          "current_meals": []})
    text, reason = guard_intent(_intent(recipe_id="medlineplus:tuna-bean-melt"), content)
    assert reason == "snapped_recipe" and json.loads(text)["recipe_id"] == "fitness:tuna-bean-melt"
    text, reason = guard_intent(_intent(recipe_id="tuna-bean"), content)  # two matches: ask
    assert reason == "unknown_recipe"
