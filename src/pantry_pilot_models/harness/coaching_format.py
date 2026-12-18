"""Shared chat format for coaching training and evaluation."""

import json
from pathlib import Path

from .coaching_schema import ESTIMATE_KEYS, REPLY_KEYS

SYSTEM_PROMPT: str = (
    Path(__file__).with_name("prompts") / "coaching_system.txt"
).read_text(encoding="utf-8")


def build_user_content(record: dict) -> str:
    content = {key: record[key] for key in ("message", "meal_log", "context")}
    return json.dumps(content, ensure_ascii=False, separators=(",", ":"))


def build_messages(record: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(record)},
    ]


def target_text(record: dict) -> str:
    target = {key: record["target"][key] for key in REPLY_KEYS}
    target["estimate"] = {key: target["estimate"][key] for key in ESTIMATE_KEYS}
    return json.dumps(target, ensure_ascii=False, separators=(", ", ": "))


def to_sft_example(record: dict) -> dict:
    return {
        "id": record["id"],
        "messages": build_messages(record)
        + [{"role": "assistant", "content": target_text(record)}],
    }
