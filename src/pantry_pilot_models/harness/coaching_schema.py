"""Strict schema and JSON parsing for coaching replies."""

import json
import re

from pydantic import BaseModel, ConfigDict, Field

REPLY_KEYS = ("estimate", "comment", "suggestion")
ESTIMATE_KEYS = ("kcal", "protein_g", "carbs_g", "fat_g")
REPLY_LIMITS = {"comment_words": 45, "suggestion_words": 30}


class Estimate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    kcal: int = Field(ge=0, le=5000)
    protein_g: int = Field(ge=0)
    carbs_g: int = Field(ge=0)
    fat_g: int = Field(ge=0)


class CoachingReply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    estimate: Estimate
    comment: str = Field(min_length=1)
    suggestion: str = Field(min_length=1)


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def load_reply_json(text: str) -> object:
    text = text.strip()
    fence = re.fullmatch(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    return json.loads(fence[1] if fence else text, parse_constant=_reject_constant)


def parse_reply(text: str) -> CoachingReply | None:
    try:
        return CoachingReply.model_validate(load_reply_json(text))
    except (ValueError, RecursionError):
        return None


def word_count(text: str) -> int:
    return len(text.split())
