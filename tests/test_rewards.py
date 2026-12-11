import json

import pytest

from pantry_pilot_models.harness.rewards import (
    action_reward,
    fields_reward,
    format_reward,
    parse_intent,
    schema_reward,
    total_reward,
)


TARGET = {
    "action": "replace",
    "date": "2026-12-12",
    "meal": "dinner",
    "recipe_id": "r_123",
    "dish_name": None,
    "details": None,
    "food_name": None,
    "amount": None,
    "wants_adjust": None,
}


def test_format_reward_json_object() -> None:
    assert format_reward('{"action": "log_meal"}') == 0.2


def test_format_reward_invalid_string() -> None:
    assert format_reward("not JSON") == 0.0


def test_format_reward_json_array() -> None:
    assert format_reward('[{"action": "log_meal"}]') == 0.0


def test_exact_match() -> None:
    text = json.dumps(TARGET)
    intent = parse_intent(text)
    assert intent is not None
    assert intent.model_dump() == TARGET
    assert format_reward(text) == 0.2
    assert schema_reward(text) == 0.3
    assert action_reward(text, TARGET) == 0.2
    assert fields_reward(text, TARGET) == 0.3
    assert total_reward(text, TARGET) == 1.0


def test_omitted_optional_fields_match_nulls() -> None:
    text = '{"action":"replace","date":"2026-12-12","meal":"dinner","recipe_id":"r_123"}'
    assert total_reward(text, TARGET) == 1.0


@pytest.mark.parametrize(
    "text", ["not JSON", "[]", '{"action": NaN}', '{"action": Infinity}', '{"action": -Infinity}']
)
def test_invalid_format_earns_zero(text: str) -> None:
    assert format_reward(text) == 0.0
    assert parse_intent(text) is None
    assert schema_reward(text) == 0.0
    assert action_reward(text, TARGET) == 0.0
    assert fields_reward(text, TARGET) == 0.0
    assert total_reward(text, TARGET) == 0.0


@pytest.mark.parametrize(
    "payload",
    [
        {key: value for key, value in TARGET.items() if key != "meal"},
        {**TARGET, "date": "2026-02-30"},
        {**TARGET, "mood": "happy"},
        {**TARGET, "recipe_id": 123},
    ],
)
def test_invalid_schema_earns_format_only(payload: dict) -> None:
    text = json.dumps(payload)
    assert parse_intent(text) is None
    assert schema_reward(text) == 0.0
    assert action_reward(text, TARGET) == 0.0
    assert fields_reward(text, TARGET) == 0.0
    assert total_reward(text, TARGET) == 0.2


def test_format_reward_accepts_large_json_integer() -> None:
    text = '{"recipe_id": ' + "9" * 5000 + "}"
    assert format_reward(text) == 0.2
    assert total_reward(text, TARGET) == 0.2


def test_wrong_action_keeps_field_reward() -> None:
    text = json.dumps({**TARGET, "action": "summary"})
    assert action_reward(text, TARGET) == 0.0
    assert fields_reward(text, TARGET) == 0.3
    assert total_reward(text, TARGET) == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("date", "2026-12-13"),
        ("meal", "lunch"),
        ("recipe_id", "r_456"),
        ("wants_adjust", False),
    ],
)
def test_structured_fields_must_match_exactly(field: str, value: object) -> None:
    text = json.dumps({**TARGET, field: value})
    assert fields_reward(text, TARGET) == pytest.approx(0.3 * 7 / 8)


@pytest.mark.parametrize("field", ["dish_name", "details", "food_name", "amount"])
@pytest.mark.parametrize(
    ("actual", "expected", "matches"),
    [(None, None, 8), ("", "other text", 8), (None, "text", 7), ("text", None, 7)],
)
def test_free_text_fields_match_by_presence(
    field: str, actual: str | None, expected: str | None, matches: int
) -> None:
    text = json.dumps({**TARGET, field: actual})
    target = {**TARGET, field: expected}
    assert fields_reward(text, target) == pytest.approx(0.3 * matches / 8)


def test_partial_reward_is_deterministic() -> None:
    text = json.dumps({**TARGET, "date": None, "meal": None, "details": "less salt"})
    expected = 0.2 + 0.3 + 0.2 + 0.3 * 5 / 8
    scores = [total_reward(text, TARGET) for _ in range(5)]
    assert scores[0] == pytest.approx(expected)
    assert all(score == scores[0] for score in scores)
