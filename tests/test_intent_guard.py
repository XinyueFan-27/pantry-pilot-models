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


def test_custom_dish_name_comes_from_message():
    from pantry_pilot_models.demo.intent_guard import fix_dish_name

    assert fix_dish_name("stir-fried-beef-and-potatoes", "I want tomato egg stir-fry for dinner tonight") == "tomato egg stir-fry"
    assert fix_dish_name("stir fry", "I want tomato and egg stir fry tonight") == "tomato and egg stir fry"
    assert fix_dish_name("beef wellington", "Can I have beef wellington for dinner tonight?") is None
    assert fix_dish_name("番茄炒蛋", "今晚想吃番茄炒蛋") is None
    assert fix_dish_name("salmon", "Swap dinner for salmon") is None


def test_guard_rewrites_custom_dish_name():
    import json

    from pantry_pilot_models.demo.intent_guard import guard_intent

    out = {"action": "custom_dish", "date": "2026-12-20", "meal": "dinner", "recipe_id": None,
           "dish_name": "stir fry", "details": None, "food_name": None, "amount": None, "wants_adjust": None}
    content = json.dumps({"message": "I want tomato and egg stir fry tonight", "catalog": []})
    text, reason = guard_intent(json.dumps(out), content)
    assert reason == "dish_from_message"
    assert json.loads(text)["dish_name"] == "tomato and egg stir fry"


def test_custom_dish_for_food_already_eaten_becomes_a_log():
    import json

    from pantry_pilot_models.demo.intent_guard import already_eaten, guard_intent

    assert already_eaten("中午吃的咖喱猪排饭") and already_eaten("I had pad thai for lunch")
    assert not already_eaten("晚上想吃紫菜蛋花面 两个鸡蛋 帮我看看我还需要补多少蛋白粉")
    assert not already_eaten("Can I have beef wellington for dinner tonight?")
    out = {"action": "custom_dish", "date": "2026-12-20", "meal": "lunch", "recipe_id": None,
           "dish_name": "咖喱猪排饭", "details": None, "food_name": None, "amount": None, "wants_adjust": None}
    text, reason = guard_intent(json.dumps(out), json.dumps({"message": "中午吃的咖喱猪排饭", "catalog": []}))
    fixed = json.loads(text)
    assert reason == "eaten_not_wanted"
    assert fixed["action"] == "log_extra" and fixed["food_name"] == "咖喱猪排饭" and fixed["dish_name"] is None


def test_clarify_for_food_already_eaten_becomes_a_log():
    import json

    from pantry_pilot_models.demo.intent_guard import eaten_food, guard_intent

    assert eaten_food("中午吃了咖喱猪排饭") == "咖喱猪排饭"
    assert eaten_food("我刚吃了一碗牛肉面") == "牛肉面"
    assert eaten_food("I had pad thai for lunch") == "pad thai"
    assert eaten_food("晚上想吃紫菜蛋花面") is None
    out = {"action": "clarify", "date": None, "meal": None, "recipe_id": None}
    text, reason = guard_intent(json.dumps(out), json.dumps({"message": "中午吃了咖喱猪排饭", "catalog": []}))
    fixed = json.loads(text)
    assert reason == "eaten_food_from_message" and fixed["action"] == "log_extra" and fixed["food_name"] == "咖喱猪排饭"
