import json
from collections.abc import Callable
from decimal import Decimal
from typing import NoReturn

from pydantic import ValidationError

from pantry_pilot_models.vendor.pantry_pilot import ChatIntent

_FORMAT_WEIGHT = 0.2
_SCHEMA_WEIGHT = 0.3
_ACTION_WEIGHT = 0.2
_FIELDS_WEIGHT = 0.3

_STRUCTURED_FIELDS = ("date", "meal", "recipe_id", "wants_adjust")
_FREE_TEXT_FIELDS = ("dish_name", "details", "food_name", "amount")


def _reject_constant(value: str) -> NoReturn:
    raise ValueError(f"Invalid JSON constant: {value}")


def _load_json_object(
    text: str, *, parse_int: Callable[[str], object]
) -> dict | None:
    try:
        value = json.loads(text, parse_constant=_reject_constant, parse_int=parse_int)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def format_reward(text: str) -> float:
    """Reward text that parses as a JSON object."""
    # Only the top-level type matters, so integers need no conversion.
    return _FORMAT_WEIGHT if _load_json_object(text, parse_int=str) is not None else 0.0


def parse_intent(text: str) -> ChatIntent | None:
    """Validate a JSON object against the vendored intent schema."""
    # Preserve numeric types without imposing Python's integer digit limit on JSON.
    payload = _load_json_object(text, parse_int=Decimal)
    if payload is None:
        return None
    try:
        return ChatIntent.model_validate(payload)
    except ValidationError:
        return None


def schema_reward(text: str) -> float:
    """Reward JSON objects that validate as a ChatIntent."""
    return _SCHEMA_WEIGHT if parse_intent(text) is not None else 0.0


def action_reward(text: str, target: dict) -> float:
    """Reward a valid intent with the target action."""
    intent = parse_intent(text)
    return _ACTION_WEIGHT if intent is not None and intent.action == target["action"] else 0.0


def _score_fields(intent: ChatIntent, target: dict) -> float:
    matches = sum(getattr(intent, key) == target[key] for key in _STRUCTURED_FIELDS)
    matches += sum(
        (getattr(intent, key) is None) == (target[key] is None) for key in _FREE_TEXT_FIELDS
    )
    return _FIELDS_WEIGHT * (matches / (len(_STRUCTURED_FIELDS) + len(_FREE_TEXT_FIELDS)))


def fields_reward(text: str, target: dict) -> float:
    """Reward matching structured values and matching free-text presence."""
    intent = parse_intent(text)
    return _score_fields(intent, target) if intent is not None else 0.0


def total_reward(text: str, target: dict) -> float:
    """Sum the format, schema, action, and field rewards."""
    intent = parse_intent(text)
    if intent is None:
        return format_reward(text)
    action_score = _ACTION_WEIGHT if intent.action == target["action"] else 0.0
    return _FORMAT_WEIGHT + _SCHEMA_WEIGHT + action_score + _score_fields(intent, target)
