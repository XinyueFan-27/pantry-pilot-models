"""Tests for the vendored PantryPilot ChatIntent schema: valid and invalid intents."""

import pytest
from pydantic import ValidationError

from pantry_pilot_models.vendor.pantry_pilot import ChatIntent, parse_date

BASE = {"date": None, "meal": None, "recipe_id": None}


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "summary", "date": "2026-12-11", "meal": None, "recipe_id": None},
        {"action": "replace", "date": "2026-12-12", "meal": "dinner", "recipe_id": "r_123"},
        {"action": "clarify", **BASE},
        {
            "action": "custom_dish",
            "date": "2026-12-11",
            "meal": "lunch",
            "recipe_id": None,
            "dish_name": "mapo tofu",
            "details": "less oil",
        },
        {
            "action": "log_extra",
            **BASE,
            "food_name": "pizza",
            "amount": "2 slices",
            "wants_adjust": True,
        },
    ],
)
def test_valid_intents(payload: dict) -> None:
    intent = ChatIntent.model_validate(payload)
    assert intent.action == payload["action"]


def test_valid_intent_from_json() -> None:
    raw = '{"action": "replace", "date": null, "meal": "breakfast", "recipe_id": null}'
    assert ChatIntent.model_validate_json(raw).meal == "breakfast"


def test_optional_fields_default_to_none() -> None:
    intent = ChatIntent.model_validate({"action": "summary", **BASE})
    assert intent.dish_name is None and intent.wants_adjust is None


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "log_meal", **BASE},  # unknown action
        {**BASE, "meal": "snack", "action": "replace"},  # unknown meal
        {"action": "summary", **BASE, "mood": "happy"},  # extra field forbidden
        {"action": "summary", "meal": None, "recipe_id": None},  # date is required
        {"action": "summary", "date": None, "meal": None},  # recipe_id is required
        {"action": "summary", **BASE, "date": "12/11/2026"},  # wrong date format
        {"action": "summary", **BASE, "date": "2026-02-30"},  # impossible date
        {"action": "summary", **BASE, "date": "2026-1-5"},  # not zero-padded
        {"action": "summary", **BASE, "recipe_id": "x" * 121},  # too long
        {"action": "custom_dish", **BASE, "dish_name": "x" * 81},
        {"action": "custom_dish", **BASE, "details": "x" * 301},
        {"action": "log_extra", **BASE, "food_name": "x" * 81},
        {"action": "log_extra", **BASE, "amount": "x" * 41},
        {"action": "log_extra", **BASE, "wants_adjust": "maybe"},
    ],
)
def test_invalid_intents(payload: dict) -> None:
    with pytest.raises(ValidationError):
        ChatIntent.model_validate(payload)


def test_invalid_json_rejected() -> None:
    with pytest.raises(ValidationError):
        ChatIntent.model_validate_json('{"action": "summary"')


@pytest.mark.parametrize("value", ["2026/12/11", "", "tomorrow", 20261211])
def test_parse_date_rejects_bad_input(value: object) -> None:
    with pytest.raises(ValueError):
        parse_date(value)
