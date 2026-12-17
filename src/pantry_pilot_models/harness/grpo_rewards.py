"""Deterministic intent rewards and adapters for TRL GRPOTrainer."""

import json
from datetime import date, datetime
from typing import Any

from pantry_pilot_models.harness.rewards import parse_intent, total_reward

Completion = str | list[dict[str, str]]


def catalog_ids(record: dict) -> list[str]:
    """Return recipe IDs visible in the catalog or current meal plan."""
    context = record["context"]
    ids = {recipe["id"] for recipe in context["catalog"]}
    ids.update(
        meal["recipe_id"] for meal in context["current_meals"] if meal["recipe_id"] is not None
    )
    return sorted(ids)


def grounding_reward(text: str, allowed_ids: list[str]) -> float:
    intent = parse_intent(text)
    if intent is not None and intent.recipe_id is not None and intent.recipe_id not in allowed_ids:
        return -0.5
    return 0.0


def _iso_date(value: str | date | None) -> str | None:
    if isinstance(value, datetime):
        value = value.date()
    return value.isoformat() if isinstance(value, date) else value


def date_reward(text: str, target: dict) -> float:
    intent = parse_intent(text)
    return 0.2 if intent is not None and _iso_date(intent.date) == _iso_date(target["date"]) else 0.0


def recipe_reward(text: str, target: dict) -> float:
    intent = parse_intent(text)
    return 0.2 if intent is not None and intent.recipe_id == target["recipe_id"] else 0.0


def _text(completion: Completion) -> str:
    return completion if isinstance(completion, str) else completion[0]["content"]


def trl_total_reward(completions: list[Completion], **kwargs: Any) -> list[float]:
    return [
        total_reward(_text(completion), json.loads(target))
        for completion, target in zip(completions, kwargs["target"], strict=True)
    ]


def trl_grounding_reward(completions: list[Completion], **kwargs: Any) -> list[float]:
    return [
        grounding_reward(_text(completion), allowed_ids)
        for completion, allowed_ids in zip(completions, kwargs["allowed_ids"], strict=True)
    ]


def trl_date_reward(completions: list[Completion], **kwargs: Any) -> list[float]:
    return [
        date_reward(_text(completion), json.loads(target))
        for completion, target in zip(completions, kwargs["target"], strict=True)
    ]


def trl_recipe_reward(completions: list[Completion], **kwargs: Any) -> list[float]:
    return [
        recipe_reward(_text(completion), json.loads(target))
        for completion, target in zip(completions, kwargs["target"], strict=True)
    ]


GRPO_REWARD_FUNCS = [trl_total_reward, trl_grounding_reward, trl_date_reward, trl_recipe_reward]
GRPO_REWARD_WEIGHTS = [1.0, 1.0, 1.0, 1.0]
