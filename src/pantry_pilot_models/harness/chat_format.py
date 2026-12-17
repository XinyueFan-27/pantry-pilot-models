"""Shared chat format for intent training and evaluation."""

import json
from pathlib import Path

from pantry_pilot_models.vendor.pantry_pilot import ChatIntent

SYSTEM_PROMPT: str = (
    Path(__file__).with_name("prompts") / "intent_system.txt"
).read_text(encoding="utf-8")

_CONTEXT_KEYS = (
    "today",
    "context_date",
    "timezone",
    "plan_version",
    "current_meals",
    "catalog",
    "history",
)


def build_user_content(record: dict) -> str:
    content = {key: record["context"][key] for key in _CONTEXT_KEYS}
    content["message"] = record["message"]
    return json.dumps(content, ensure_ascii=False, separators=(",", ":"))


def build_messages(record: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(record)},
    ]


def target_text(record: dict) -> str:
    target = {key: record["target"][key] for key in ChatIntent.model_fields}
    return json.dumps(target, ensure_ascii=False, separators=(", ", ": "))


def to_sft_example(record: dict) -> dict:
    return {
        "id": record["id"],
        "messages": build_messages(record)
        + [{"role": "assistant", "content": target_text(record)}],
    }
